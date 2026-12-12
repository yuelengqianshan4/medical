"""Reconstruct the fold's sliding-window forward count from a completed run."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window


def validation_workload(report_path):
    report = json.loads(report_path.read_text())
    config = report["configuration"]
    if not report["evaluation"]["complete"] or not report["training"]["complete"]:
        raise ValueError("Expected a completed final training and validation report")
    validation = Path(report["training"]["checkpoint"]).parent / "validation"
    if Path(report["evaluation"]["file"]) != validation / "dice.json":
        raise ValueError("Expected predictions from the trainer's final sliding-window validation")
    data = Path(config["preprocessed_dataset_dir"])
    cases = json.loads((data / "splits_final.json").read_text())[report["fold"]]["val"]
    patch = config["plan"]["patch_size"]
    axes = report["training"]["checkpoint_metadata"]["inference_allowed_mirroring_axes"]
    forwards_per_tile = 2 ** len(axes or [])
    timings = report["timings"]
    runs = timings["validate"]["invocations"] + timings["train"]["invocations"]
    run = max(runs, key=lambda r: r["id"])
    log = Path(run["console_log"]).read_text()
    if run["exit_status"] != 0 or "Prediction on device was unsuccessful" in log:
        raise ValueError("Validation failed or retried tiles whose count cannot be recovered")
    pattern = r"(case_\d+), shape torch\.Size\(\[1, (\d+), (\d+), (\d+)\]\), global rank (\d+)"
    rows = {}
    for case, z, y, x, rank in re.findall(pattern, log):
        if case in rows:
            raise ValueError(f"Duplicate validation pass for {case}")
        shape = tuple(map(int, (z, y, x)))
        padded = tuple(max(axis, size) for axis, size in zip(shape, patch))
        steps = compute_steps_for_sliding_window(padded, patch, 0.5)
        tiles = math.prod(len(positions) for positions in steps)
        rows[case] = dict(shape=shape, rank=int(rank), tiles=tiles, forwards=forwards_per_tile * tiles)
    if set(rows) != set(cases):
        raise ValueError("Validation log and fold split contain different case IDs")
    counts = [row["tiles"] for row in rows.values()]
    ranks = sorted({row["rank"] for row in rows.values()})
    per_rank = {}
    for rank in ranks:
        assigned = [case for case, row in rows.items() if row["rank"] == rank]
        last_export = max((validation / f"{case}.nii.gz").stat().st_mtime for case in assigned)
        per_rank[rank] = dict(cases=len(assigned), tiles=sum(rows[c]["tiles"] for c in assigned),
                              last_mask_mtime_unix=last_export)
    exports = [rank["last_mask_mtime_unix"] for rank in per_rank.values()]
    model_loads = [0] * len(ranks)
    for count in sorted(counts, reverse=True):
        model_loads[model_loads.index(min(model_loads))] += count
    times = re.findall(r"Final sliding-window validation wall seconds ([\d.]+)", log)
    return dict(report=str(report_path.resolve()), console_log=run["console_log"], cases=len(rows),
                patch=patch, step_size=0.5, mirroring_axes=axes, forwards_per_tile=forwards_per_tile,
                total_tiles=sum(counts), total_forwards=sum(counts) * forwards_per_tile,
                min_tiles=min(counts), median_tiles=median(counts), max_tiles=max(counts),
                validation_wall_seconds=float(times[-1]) if times else None, per_rank=per_rank,
                last_mask_mtime_spread_seconds=max(exports) - min(exports),
                simulated_largest_first_tile_loads=model_loads, per_case=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validation_workload(args.report)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "per_case"}, indent=2))
