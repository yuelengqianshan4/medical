"""Align first-wave fold-0 training and full-volume validation logs with their GPU samples."""
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import mean, median
from zoneinfo import ZoneInfo


HERE = Path(__file__).resolve().parent
STATS = HERE / "train-stats"


def sample_stats(samples, intervals):
    selected = [r for r in samples if any(a <= r[0] <= b for a, b in intervals)]
    return {"samples": len(selected), "mean_gpu_util_percent": mean(r[1] for r in selected),
            "sampled_peak_vram_mib": max(r[2] for r in selected)}


def profile(launch, workload):
    config_path = HERE.parent / launch["environment"]
    debug_path = HERE.parent / launch["trainer_debug"]
    fold = debug_path.parent
    debug = json.loads(debug_path.read_text())
    env = dict(line.split("=", 1) for line in config_path.read_text().splitlines())
    if (int(env["PRIMUS_SEED"]) != launch["seed"] or env["CUDA_VISIBLE_DEVICES"] != launch["gpu_uuid"]
            or int(debug["world_size"]) != 1):
        raise ValueError(f"Unexpected first-wave run at {fold}")
    started = datetime.fromisoformat(config_path.parent.name.split("Z-")[0] + "Z")
    started = started.astimezone(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None)
    log, = fold.glob("training_log_*.txt")
    gpu_csv, = (fold / "timing").glob("gpu-*.csv")
    text = log.read_text()
    rows = [(datetime.fromisoformat(t), s.strip()) for t, s in
            re.findall(r"^(\d{4}-\d{2}-\d{2} [\d:.]+): (.*)$", text, re.M)]
    starts = [(t, int(s.split()[1])) for t, s in rows if re.fullmatch(r"Epoch \d+", s)]
    ends = [(t, float(s.split()[2])) for t, s in rows if s.startswith("Epoch time:")]
    epochs = int(debug["num_epochs"])
    if [k for _, k in starts] != list(range(epochs)) or len(ends) != epochs:
        raise ValueError(f"Training epochs are incomplete at {fold}")
    intervals = [(a[0], b[0]) for a, b in zip(starts, ends, strict=True)]
    train_done, = [t for t, s in rows if s == "Training done."]
    gpu_rows = list(csv.DictReader(gpu_csv.read_text().rsplit("\n", 1)[0].splitlines(), skipinitialspace=True))
    indices = {int(r["index"]) for r in gpu_rows}
    if len(indices) != 1:
        raise ValueError(f"Expected one GPU in {gpu_csv}")
    samples = [(datetime.strptime(r["timestamp"], "%Y/%m/%d %H:%M:%S.%f"),
                int(r["utilization.gpu [%]"]), int(r["memory.used [MiB]"])) for r in gpu_rows]
    gaps = [(b[0] - a[0]).total_seconds() for a, b in zip(samples, samples[1:])]
    wall = (train_done - started).total_seconds()
    batch = int(debug["batch_size"])
    train_batches = epochs * int(debug["num_iterations_per_epoch"])
    train_patches = train_batches * batch
    online_patches = epochs * batch * int(debug["num_val_iterations_per_epoch"])
    training = {"status": "complete", "epochs": epochs, "start": started.isoformat(), "end": train_done.isoformat(),
                "wall_seconds": wall, "sum_logged_epoch_seconds": sum(duration for _, duration in ends),
                "train_batches": train_batches, "train_patches": train_patches, "online_validation_patches": online_patches,
                "wall_seconds_per_train_batch_including_online_validation": wall / train_batches,
                "train_patches_per_wall_second": train_patches / wall,
                "train_and_online_patches_per_wall_second": (train_patches + online_patches) / wall,
                "inside_epochs": sample_stats(samples, intervals),
                "whole_training_command_before_sliding_window": sample_stats(samples, [(started, train_done)])}
    predictions = [(t, s.split()[1]) for t, s in rows if s.startswith("predicting case_")]
    case_ids = [case for _, case in predictions]
    if len(set(case_ids)) != len(case_ids) or not set(case_ids) <= workload["per_case"].keys():
        raise ValueError(f"Repeated or unknown validation cases at {fold}")
    end_markers = [t for t, s in rows if s == "Validation complete"]
    reported_wall = [float(s.split()[-1]) for _, s in rows if s.startswith("Final sliding-window validation wall seconds")]
    complete = bool(end_markers and reported_wall)
    end = end_markers[0] if complete else samples[-1][0]
    val = {"status": "complete" if complete else "incomplete", "started_cases": len(case_ids),
           "mask_files_present": len(list((fold / "validation").glob("case_*.nii.gz"))),
           "first_prediction_start": predictions[0][0].isoformat(), "profile_until": end.isoformat(),
           **sample_stats(samples, [(predictions[0][0], end)])}
    if complete:
        shape_rows = re.findall(r"(case_\d+), shape torch\.Size\(\[1, (\d+), (\d+), (\d+)\]\), global rank 0", text)
        shapes = {case: list(map(int, xyz)) for case, *xyz in shape_rows}
        if (len(shape_rows) != len(workload["per_case"]) or set(case_ids) != workload["per_case"].keys()
                or any(shapes.get(c) != row["shape"] for c, row in workload["per_case"].items())
                or val["mask_files_present"] != len(case_ids)):
            raise ValueError(f"Validation predictions or sliding-window grids differ for {fold}")
        val["wall_seconds"] = reported_wall[0]
        if "Prediction on device was unsuccessful" not in (config_path.parent / "console.log").read_text():
            tiles, forwards = workload["total_tiles"], workload["total_forwards"]
            val.update(tile_step_size=workload["step_size"], tiles=tiles, mirror_forwards=forwards,
                       tiles_per_wall_second=tiles / reported_wall[0], mirror_forwards_per_wall_second=forwards / reported_wall[0])
    return {"seed": launch["seed"], "gpu_uuid": launch["gpu_uuid"], "gpu_index": indices.pop(),
            "training_log": str(log), "gpu_csv": str(gpu_csv),
            "sample_period_median_s": median(gaps), "sample_period_max_s": max(gaps),
            "training": training, "sliding_window_validation": val}


def main():
    launches = json.loads((STATS / "provenance/record.json").read_text())["captured_launches"]
    workload = json.loads((HERE / "score-audit/validation_workload.json").read_text())
    result = {"time_zone": "Asia/Shanghai",
              "gpu_utilization": "Arithmetic mean of nvidia-smi utilization.gpu sampled at 5-second intervals",
              "epoch_interval": "Logged Epoch N through Epoch time, including within-epoch patch validation",
              "training_rate_denominator": "Invocation timestamp through Training done, including setup, online validation and checkpointing",
              "sliding_window_interval": "First predicting case through Validation complete, including export and regional scoring; "
                                         "incomplete profiles end at the last GPU sample",
              "runs": [profile(launch, workload) for launch in launches]}
    output = STATS / "gpu_profile.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(output)


if __name__ == "__main__":
    main()
