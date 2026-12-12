"""Compare two completed fold-0 reports by paired case bootstrap, first minus second."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .baseline_summary import REGIONS, write_summary
    from .validation_subgroups import by_case
else:
    from baseline_summary import REGIONS, write_summary
    from validation_subgroups import by_case


HERE = Path(__file__).resolve().parent
KEYS = ("(1, 2, 3)", "(2, 3)", "2")
COUNTS = ("TP", "FP", "FN", "TN")
NAMES = (*REGIONS, "mean_foreground")
SPLIT = HERE / "fold0-data/Dataset220_KiTS2023/splits_final.json"
REF = HERE / "score-audit/summary_regions.json"


def read_scores(path, cases, reference):
    path = path.resolve()
    run = json.loads(path.read_text())
    train, evaluation = run["training"], run["evaluation"]
    if not train["complete"] or not evaluation["complete"]:
        raise ValueError(f"Training or final validation is incomplete: {path}")
    checkpoint = Path(train["checkpoint"]).resolve()
    dice_path = Path(evaluation["file"]).resolve()
    directory = dice_path.parent
    if (run["fold"] != 0 or run["dataset"] != "Dataset220_KiTS2023"
            or not checkpoint.is_file() or Path(run["results_dir"]).resolve() not in checkpoint.parents
            or checkpoint.parent / "validation/dice.json" != dice_path):
        raise ValueError(f"Expected a completed report from native KiTS23 fold-0 validation: {path}")
    dice = json.loads(dice_path.read_text())
    if dice != evaluation["dice"] or dice["cases"] != len(cases) or dice["fold"] != 0:
        raise ValueError(f"Report differs from the final Dice file: {path}")
    raw = by_case(directory / "summary_regions.json", directory)
    trainer = by_case(directory / "summary.json", directory)
    if set(cases) != raw.keys() or raw.keys() != trainer.keys():
        raise ValueError(f"Case IDs differ from the fold-0 split: {path}")
    scores = np.empty((len(cases), len(KEYS)))
    for i, case in enumerate(cases):
        for j, key in enumerate(KEYS):
            r, t, gt = raw[case][key], trainer[case][key], reference[case][key]
            counts = tuple(r[k] for k in COUNTS)
            tp, fp, fn, _ = counts
            if (counts != tuple(t[k] for k in COUNTS) or tp + fn != r["n_ref"]
                    or r["n_ref"] != gt["n_ref"] or tp + fp != r["n_pred"] or not r["n_ref"]
                    or sum(counts) != sum(gt[k] for k in COUNTS)):
                raise ValueError(f"Native reference or re-evaluated counts differ: {path}, {case}, {key}")
            scores[i, j] = 2 * tp / (2 * tp + fp + fn)
            if not np.allclose([r["Dice"], t["Dice"]], scores[i, j], atol=1e-12, rtol=0):
                raise ValueError(f"Saved per-case Dice differs from counts: {path}, {case}, {key}")
    scores = np.column_stack((scores, scores.mean(axis=1)))
    official = json.loads((directory / "summary.json").read_text())
    regional = dice["regions"]
    for expected in ([official["mean"][k]["Dice"] for k in KEYS] + [official["foreground_mean"]["Dice"]],
                     [regional["dice"][k] for k in REGIONS] + [regional["mean_foreground_dice"]]):
        if not np.allclose(scores.mean(axis=0), expected, atol=1e-12, rtol=0):
            raise ValueError(f"Case means differ from nnU-Net or the final report: {path}")
    return {"report": str(path), "checkpoint": str(checkpoint),
            "seed": run["configuration"]["trainer"]["training_seed"]}, scores


def compare(first, second):
    cases = sorted(json.loads(SPLIT.read_text())[0]["val"])
    reference = by_case(REF)
    if len(cases) != 98 or len(set(cases)) != 98 or set(cases) != reference.keys():
        raise ValueError("Expected the 98 fold-0 cases and their native reference counts")
    a, a_scores = read_scores(first, cases, reference)
    b, b_scores = read_scores(second, cases, reference)
    delta = 100 * (a_scores - b_scores)
    rng = np.random.default_rng(12345)
    draws = rng.integers(len(cases), size=(10_000, len(cases)))
    replicates = delta[draws].mean(axis=1)
    low, high = np.percentile(replicates, [2.5, 97.5], axis=0, method="linear")
    return {
        "first": a, "second": b, "direction": "first minus second", "cases": len(cases),
        "split": str(SPLIT), "reference_counts": str(REF),
        "resampling": {"unit": "paired case", "replicates": 10_000, "generator": "NumPy PCG64",
                       "seed": 12345, "percentiles": [2.5, 97.5], "method": "linear",
                       "shared_indices_for_all_regions": True},
        "dice": {key: {"first_percent": 100 * a_scores[:, i].mean(), "second_percent": 100 * b_scores[:, i].mean(),
                       "difference_pp": delta[:, i].mean(), "percentile_95_interval_pp": [low[i], high[i]]}
                 for i, key in enumerate(NAMES)},
        "case_differences_pp": {case: dict(zip(NAMES, row)) for case, row in zip(cases, delta)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="First fold0_report.json")
    parser.add_argument("second", type=Path, help="Reference fold0_report.json to subtract")
    parser.add_argument("--output", type=Path, help="Save JSON, otherwise print to stdout")
    args = parser.parse_args()
    write_summary(compare(args.first, args.second), args.output)


if __name__ == "__main__":
    main()
