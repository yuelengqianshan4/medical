import argparse
import json
import os
import re
from contextlib import ExitStack
from pathlib import Path
from statistics import median


DATASET = "Dataset220_KiTS2023"
CONFIGURATION = "3d_fullres"
MODEL = f"COLIPRIPrimusTrainer__COLIPRIPlans__{CONFIGURATION}"
TRAINING_EPOCHS = 150
VALIDATION_CASES = 98
REFERENCE_PERCENT = 85.77
ACCEPTANCE_PERCENT = 84.77


def read_json(path):
    return json.loads(path.read_text(), parse_constant=lambda _: None) if path.is_file() else {}


def prediction_times(directory, cases, checkpoint, validation):
    expected = {f"{case}.nii.gz" for case in cases}
    files = {p.name: p.stat().st_mtime_ns for p in directory.glob("*.nii.gz")}
    if not expected or files.keys() != expected or len(expected) != len(cases):
        raise ValueError(f"Incomplete or inconsistent fold 0 predictions in {directory}: "
                         f"missing {sorted(expected - files.keys())}, extra {sorted(files.keys() - expected)}")
    started = checkpoint.stat().st_mtime_ns
    if validation:
        finished = (directory / "summary.json").stat().st_mtime_ns
        if max(files.values()) > finished:
            raise ValueError("Validation predictions changed after the trainer finished scoring")
    else:
        started = max(started, (directory / "predict_from_raw_data_args.json").stat().st_mtime_ns)
    if min(files.values()) < started:
        raise ValueError("Some predictions predate the final checkpoint or the latest prediction invocation")
    return files


def read_number(path, convert):
    if path.is_file() and (lines := path.read_text().splitlines()):
        return convert(lines[-1])
    return None


def invocation(path):
    config = path / "config"
    log = path / "console.log"
    epoch_seconds = read_number(path / "epoch_seconds.txt", float)
    if path.parent.name == "train" and log.is_file():
        # Only rank zero writes timestamped epoch entries.
        epochs = re.findall(
            r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+: Epoch time: ([\d.]+) s",
            log.read_text(),
        )
        if epochs:
            epoch_seconds = round(sum(map(float, epochs)), 2)
    return {
        "id": path.name,
        "command": read_json(path / "command.json") or None,
        "console_log": str(log),
        "wall_seconds": read_number(path / "wall_seconds.txt", float),
        "epoch_seconds": epoch_seconds,
        "exit_status": read_number(path / "exit_status.txt", int),
        "resume": read_number(path / "resume.txt", int),
        "config": dict(line.split("=", 1) for line in config.read_text().splitlines()) if config.is_file() else {},
    }


def inline_validation_seconds(runs):
    prefix = "Final sliding-window validation wall seconds "
    for run in reversed(runs):
        log = Path(run["console_log"])
        if log.is_file():
            for line in reversed(log.read_text().splitlines()):
                if prefix in line:
                    return float(line.split(prefix, 1)[1])
    return None


def device_budget(all_runs):
    jobs = []
    for phase in ("train", "validate"):
        for run in all_runs[phase]:
            count = run.get("config", {}).get("PRIMUS_NUM_GPUS")
            gpus = int(count) if count else None
            wall_seconds = run["wall_seconds"]
            hours = gpus * wall_seconds / 3600 if gpus is not None and wall_seconds is not None else None
            exit_status = run["exit_status"]
            if exit_status is None:
                state = "unfinished_or_unrecorded"
            else:
                state = "succeeded" if exit_status == 0 else "failed"
            jobs.append({
                "id": run["id"], "phase": phase, "state": state, "exit_status": exit_status,
                "num_gpus": gpus, "wall_seconds": wall_seconds, "gpu_hours": hours,
                "console_log": run["console_log"], "command": run.get("command"),
            })
    known = sum(j["gpu_hours"] for j in jobs if j["gpu_hours"] is not None)
    unknown = sum(j["gpu_hours"] is None for j in jobs)
    return {"known_gpu_hours": known, "total_gpu_hours": None if unknown else known,
            "jobs_with_unknown_cost": unknown, "jobs": jobs}


def phase_timings(fold_dir):
    timing_dir = fold_dir / "timing"
    all_runs = {phase: [invocation(path) for path in sorted((timing_dir / phase).glob("*")) if path.is_dir()]
                for phase in ("train", "validate", "evaluate")}
    if not all_runs["train"]:
        for path in sorted(fold_dir.glob("wall_seconds_*.txt")):
            stamp = path.stem.removeprefix("wall_seconds_")
            all_runs["train"].append({
                "id": stamp,
                "console_log": str(fold_dir / f"console_{stamp}.log"),
                "wall_seconds": read_number(path, float),
                "epoch_seconds": read_number(fold_dir / f"epoch_seconds_{stamp}.txt", float),
                "exit_status": None,
            })
    starts = [run["id"] for run in all_runs["train"] if run.get("resume") == 0]
    current_start = starts[-1] if starts else ""
    phases = {phase: [run for run in runs if run["id"] >= current_start] for phase, runs in all_runs.items()}

    summaries = {}
    for phase, runs in phases.items():
        if phase == "train":
            durations = [run["wall_seconds"] for run in runs if run["wall_seconds"] is not None]
            duration = sum(durations) if durations else None
        else:
            duration = runs[-1]["wall_seconds"] if runs else None
        summaries[phase] = {"wall_seconds": duration, "invocations": runs}
    inline = inline_validation_seconds(phases["train"])
    train_wall = summaries["train"]["wall_seconds"]
    summaries["train"]["fit_wall_seconds"] = None if train_wall is None else train_wall - (inline or 0)
    if summaries["validate"]["wall_seconds"] is None:
        summaries["validate"]["wall_seconds"] = inline
    summaries["device_budget"] = device_budget(all_runs)
    fresh_marker = timing_dir / "train" / current_start / "resume.txt" if starts else None
    return summaries, fresh_marker


def decode_history(value):
    if isinstance(value, list):
        return [decode_history(item) for item in value]
    if isinstance(value, dict):
        if value.get("$type") == "numpy_list":
            return value["values"]
        if value.get("$type") == "numpy":
            return value["value"]
        return {key: decode_history(item) for key, item in value.items()}
    return value


def optimizer_counts(handle, optimizer, epoch, iterations):
    states = optimizer.get("state", {})
    # nnU-Net serializes PyTorch's integer parameter IDs as a tagged list of key/value pairs.
    entries = states["items"] if states.get("$type") == "dict" else states.items()
    steps, participants = [], 0
    for _, entry in entries:
        participants += 1
        step = entry.get("step")
        if isinstance(step, dict) and step.get("$type") == "tensor":
            step = handle.get_tensor(step["name"]).item()
        if isinstance(step, (float, int)) and step >= 0 and float(step).is_integer():
            steps.append(int(step))
    low, high = min(steps, default=None), max(steps, default=None)
    common = low if steps and len(steps) == participants and low == high else None
    seen = epoch * iterations if iterations is not None else None
    skips = seen - common if common is not None and seen is not None and common <= seen else None
    return {"completed_epochs": epoch, "training_iterations": seen,
            "optimizer_parameters": sum(len(group["params"]) for group in optimizer.get("param_groups", [])),
            "parameters_with_state": participants, "parameters_with_step": len(steps), "step_min": low, "step_max": high,
            "successful_updates_through_checkpoint": common, "skipped_iterations_through_checkpoint": skips}


def training_snapshot(paths, fresh_marker, iterations):
    from safetensors import safe_open

    cutoff = fresh_marker.stat().st_mtime_ns if fresh_marker else 0
    with ExitStack() as stack:
        handles, metadata = {}, {}
        for p in paths:
            try:
                if p.stat().st_mtime_ns < cutoff:
                    continue
                handle = stack.enter_context(safe_open(p, framework="np", device="cpu"))
            except FileNotFoundError:
                continue
            handles[p] = handle
            metadata[p] = {key: json.loads(value) for key, value in handle.metadata().items()}
        # Latest and best can be saved at different epochs. Prefer final when the run has finished.
        by_epoch = sorted(handles, key=lambda p: metadata[p].get("current_epoch", 0), reverse=True)
        if not by_epoch:
            return None, {}, {}, None
        path = paths[0] if paths[0] in handles else by_epoch[0]

        def read_state(p):
            return json.loads(handles[p].get_tensor("__nnunet_checkpoint_state__").tobytes(), parse_constant=lambda _: None)

        state = read_state(path)
        observation = None
        for p in by_epoch:
            if metadata[p].get("contains_training_state") is False:
                continue
            source_state = state if p == path else read_state(p)
            optimizer = source_state.get("optimizer_state")
            if optimizer:
                counts = optimizer_counts(handles[p], optimizer, metadata[p]["current_epoch"], iterations)
                observation = {"checkpoint": str(p), **counts}
                break
    history = decode_history(state["logging"])
    history["epoch_seconds"] = [
        end - start for start, end in zip(history["epoch_start_timestamps"], history["epoch_end_timestamps"])
    ]
    return path, metadata[path], history, observation


def benchmark_directory(results_dir, seed=None):
    scope = results_dir.parent if results_dir.name == "nnUNet_results" else results_dir
    if seed is not None and scope.name != f"baseline-s{seed}":
        if re.fullmatch(r"baseline-s[0-9]+", scope.name):
            scope = scope.parent
        scope = scope / f"baseline-s{seed}"
    return scope / "benchmarks"


def benchmark_summary(path):
    data = read_json(path)
    medians = {}
    for phase in ("train", "validation"):
        runs = data.get(phase) or []
        if isinstance(runs, dict):
            runs = [runs]
        rates = [replicate["patches_per_second"] for replicate in runs]
        medians[phase] = median(rates) if rates else None
    ranks = data.pop("ranks", [])
    return {
        "file": str(path),
        "median_patches_per_second": medians,
        **data,
        "ranks": [
            {key: value for key, value in rank.items() if key not in ("train", "validation")}
            for rank in ranks
        ],
    }


def build_report(data_root, results_dir, benchmark_paths):
    model_dir = results_dir / DATASET / MODEL
    fold_dir = model_dir / "fold_0"
    timings, fresh_marker = phase_timings(fold_dir)
    train_runs = timings["train"]["invocations"]
    run_preprocessed = train_runs[-1].get("config", {}).get("nnUNet_preprocessed") if train_runs else None
    preprocessed_root = run_preprocessed or os.environ.get("nnUNet_preprocessed") or data_root / "nnUNet_preprocessed"
    preprocessed = Path(preprocessed_root) / DATASET
    plans = read_json(model_dir / "plans.json") or read_json(preprocessed / "COLIPRIPlans.json")
    split = read_json(preprocessed / "splits_final.json")
    debug = read_json(fold_dir / "debug.json")

    checkpoints = [fold_dir / f"checkpoint_{kind}.safetensors" for kind in ("final", "latest", "best")]
    iterations = int(debug["num_iterations_per_epoch"]) if debug.get("num_iterations_per_epoch") is not None else None
    checkpoint, metadata, history, observation = training_snapshot(checkpoints, fresh_marker, iterations)
    epoch_times = history.get("epoch_seconds", [])
    total_iterations = len(epoch_times) * iterations if iterations is not None else None
    observed_iterations = observation["training_iterations"] if observation else 0

    dice_path = fold_dir / "validation" / "dice.json"
    if not dice_path.is_file():
        dice_path = results_dir / "predictions" / "dice.json"
    dice = read_json(dice_path)
    validation_cases = len(split[0]["val"]) if split else VALIDATION_CASES
    training_complete = (checkpoint == checkpoints[0] and
                         metadata.get("current_epoch") == len(epoch_times) == TRAINING_EPOCHS)
    evaluation_complete = bool(training_complete and split and dice.get("fold") == 0 and
                               dice.get("cases") == validation_cases == VALIDATION_CASES)
    if evaluation_complete:
        try:
            validation = dice_path.parent == fold_dir / "validation"
            times = prediction_times(dice_path.parent, split[0]["val"], checkpoint, validation)
            last_input = max(times.values())
            if validation:
                last_input = max(last_input, (dice_path.parent / "summary.json").stat().st_mtime_ns)
            evaluation_complete = last_input <= dice_path.stat().st_mtime_ns
        except (OSError, ValueError):
            evaluation_complete = False
    score = dice.get("regions", {}).get("mean_foreground_dice") if evaluation_complete else None
    percent = None if score is None else 100 * score

    return {
        "dataset": DATASET,
        "fold": 0,
        "results_dir": str(results_dir),
        "configuration": {
            "name": CONFIGURATION,
            "preprocessed_dataset_dir": str(preprocessed),
            "training_cases": len(split[0]["train"]) if split else None,
            "validation_cases": validation_cases,
            "plan": plans.get("configurations", {}).get(CONFIGURATION),
            "pretrain_info": plans.get("pretrain_info"),
            "trainer": {key: debug[key] for key in (
                "training_seed", "num_epochs", "num_iterations_per_epoch", "num_val_iterations_per_epoch",
                "initial_lr", "weight_decay", "warmup_duration_whole_net", "enable_deep_supervision",
                "torch_version", "cuda_version", "cudnn_version", "gpu_name", "device", "is_ddp",
                "dataloader_train.num_processes", "dataloader_val.num_processes",
            ) if key in debug},
        },
        "timings": {**timings, "epoch_seconds": sum(epoch_times) if epoch_times else None},
        "training": {
            "complete": training_complete,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "checkpoint_metadata": metadata,
            "completed_epochs": len(epoch_times),
            "training_iterations": total_iterations,
            "optimizer_step_observation": observation,
            "iterations_after_optimizer_checkpoint": total_iterations - observed_iterations
            if total_iterations is not None and observed_iterations is not None else None,
            "final_successful_updates": observation["successful_updates_through_checkpoint"]
            if training_complete and observation and observation["completed_epochs"] == TRAINING_EPOCHS else None,
            "history": history,
            "logs": [str(path) for path in sorted(fold_dir.glob("training_log_*.txt"))],
        },
        "evaluation": {
            "complete": evaluation_complete,
            "file": str(dice_path) if dice else None,
            "dice": dice or None,
            "region_dice_percent": percent,
            "paper_reference_percent": REFERENCE_PERCENT,
            "acceptance_floor_percent": ACCEPTANCE_PERCENT,
            "difference_from_paper_percentage_points": None if percent is None else percent - REFERENCE_PERCENT,
            "difference_from_floor_percentage_points": None if percent is None else percent - ACCEPTANCE_PERCENT,
            "meets_acceptance_floor": None if percent is None else score >= ACCEPTANCE_PERCENT / 100,
        },
        "benchmarks": [benchmark_summary(path) for path in benchmark_paths],
    }


def main():
    parser = argparse.ArgumentParser(description="Print a read-only JSON report for the official KiTS23 fold-0 run.")
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("PRIMUS_DATA_ROOT") or "/data2/primus-baseline"),
                        help="KiTS23 data root (default: PRIMUS_DATA_ROOT or /data2/primus-baseline)")
    parser.add_argument("--results-dir", type=Path,
                        help="Override the nnUNet_results directory for this run")
    parser.add_argument("--benchmark", type=Path, action="append", metavar="JSON",
                        help="Include this benchmark JSON. Repeat for multiple files (default: discover in the run's benchmarks directory)")
    args = parser.parse_args()
    results_dir = args.results_dir or Path(os.environ.get("nnUNet_results") or args.data_root / "nnUNet_results")
    benchmarks = args.benchmark if args.benchmark is not None else sorted(benchmark_directory(results_dir).glob("*/benchmark.json"))
    for path in benchmarks:
        if not path.is_file():
            parser.error(f"benchmark file not found: {path}")
    report = build_report(args.data_root, results_dir, benchmarks)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
