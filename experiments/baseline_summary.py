"""Summarize the three controlled fold-0 replications, their normalization control and recorded throughput."""
import argparse
import json
import math
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .schedule_baseline import CONTROL, FOLD, ROOT, SEEDS, attempt_records, gpu_hours
else:
    from schedule_baseline import CONTROL, FOLD, ROOT, SEEDS, attempt_records, gpu_hours


REGIONS = ("kidney_and_masses", "masses", "tumor")
FLOOR = 84.77
MAX_RANGE = 2.0


def read_seed(results, data, seed):
    directory = (results / f"baseline-s{seed}" / "nnUNet_results").resolve()
    report = directory / "fold0_report.json"
    row = {"seed": seed, "report": str(report), "status": "missing", "dice_percent": None}
    if not report.is_file():
        return row
    try:
        run = json.loads(report.read_text())
        config, train, evaluation = run["configuration"], run["training"], run["evaluation"]
        trainer = config["trainer"]
        if (run["dataset"] != FOLD.parts[0] or run["fold"] != 0 or
                Path(run["results_dir"]).resolve() != directory or
                Path(config["preprocessed_dataset_dir"]).resolve() != data.resolve() / FOLD.parts[0]):
            raise ValueError("dataset, fold or result/preprocessing directory differs from the protocol")
        if (str(trainer["training_seed"]) != str(seed) or str(trainer["is_ddp"]).lower() != "false" or
                config["plan"]["batch_size"] != 2 or config["training_cases"] != 391):
            raise ValueError("expected the assigned training seed, one GPU, batch 2 and 391 training cases")
        if (train["complete"] is not True or train["training_iterations"] != 37500 or
                train["completed_epochs"] != 150 or
                Path(train["checkpoint"]).resolve() != directory / FOLD / "checkpoint_final.safetensors"):
            raise ValueError("final checkpoint has not completed 150 epochs / 37,500 training iterations")
        if (evaluation["complete"] is not True or config["validation_cases"] != 98 or
                Path(evaluation["file"]).resolve() != directory / FOLD / "validation/dice.json" or
                evaluation["dice"]["fold"] != 0 or evaluation["dice"]["cases"] != 98):
            raise ValueError("expected final validation of all 98 fold-0 cases")
        regions = evaluation["dice"]["regions"]
        scores = {key: 100 * float(regions["dice"][key]) for key in REGIONS}
        primary = 100 * float(regions["mean_foreground_dice"])
        if (not all(0 <= value <= 100 for value in scores.values()) or
                not math.isclose(primary, statistics.mean(scores.values()), rel_tol=0, abs_tol=1e-8) or
                not math.isclose(primary, evaluation["region_dice_percent"], rel_tol=0, abs_tol=1e-8)):
            raise ValueError("regional scores or the equally weighted mean Dice are inconsistent")
        timings = run["timings"]
        for attempt in timings["train"]["invocations"]:
            env = attempt["config"]
            if (env["PRIMUS_NUM_GPUS"] != "1" or env["PRIMUS_SEED"] != str(seed) or
                    Path(env["nnUNet_preprocessed"]).resolve() != data.resolve()):
                raise ValueError("training invocation records contain a different setup")
        if not timings["train"]["invocations"]:
            raise ValueError("missing training invocation records")
        scored = timings["evaluate"]["invocations"]
        last = scored[-1] if scored else timings["train"]["invocations"][-1]
        row.update(status="complete", dice_percent={"mean_foreground": primary, **scores},
                   report_device_hours=timings["device_budget"]["total_gpu_hours"],
                   scheduler_attempt=last["config"].get("PRIMUS_SCHEDULER_ATTEMPT") or None)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        row.update(status="invalid", reason=str(exc))
    return row


def scheduler_measurements(directory, jobs):
    records = attempt_records(directory)
    measurements = {
        "scope": "scheduled reproduce attempts including retries, excluding calibration and external jobs",
        "status": "unavailable", "attempts": len(records), "failed_attempts": 0,
        "completed_jobs": 0, "first_start_utc": None, "last_end_utc": None,
        "wall_seconds": None, "jobs_per_hour": None, "physical_gpu_hours": None,
        "charged_attempt_gpu_hours": None,
    }
    if not records:
        return measurements
    completed = {r["task"] for r in records if r["exit"] == 0 and r["task"] in jobs and
                 jobs[r["task"]].get("scheduler_attempt") == r["id"]}
    start = min(r["start"] for r in records)
    measurements.update(completed_jobs=len(completed),
                        failed_attempts=sum(r["exit"] not in (None, 0) for r in records),
                        first_start_utc=datetime.fromtimestamp(start, timezone.utc).isoformat(),
                        charged_attempt_gpu_hours=gpu_hours(records))
    if any(r["live"] or r["exit"] is None for r in records):
        measurements["status"] = "running_or_missing_exit_record"
        return measurements
    end = max(r["start"] + r["wall_seconds"] for r in records)
    wall = end - start
    measurements.update(status="measured", last_end_utc=datetime.fromtimestamp(end, timezone.utc).isoformat(),
                        wall_seconds=wall, jobs_per_hour=3600 * len(completed) / wall if wall else None,
                        physical_gpu_hours=gpu_hours(records))
    return measurements


def summarize(results, fold_data, development_results, development_data, *, simulated=False):
    seeds = [read_seed(results, fold_data, seed) for seed in SEEDS]
    control = read_seed(development_results, development_data, 17)
    complete = [r for r in seeds if r["status"] == "complete"]
    gate = {"status": "incomplete", "completed_seeds": len(complete), "floor_percent": FLOOR,
            "max_range_percentage_points": MAX_RANGE, "below_floor_seeds": [], "metrics": None}
    gate["below_floor_seeds"] = [r["seed"] for r in complete if r["dice_percent"]["mean_foreground"] < FLOOR - 1e-10]
    if len(complete) == len(SEEDS):
        metrics = {}
        for key in ("mean_foreground", *REGIONS):
            values = [r["dice_percent"][key] for r in complete]
            metrics[key] = {"mean_percent": statistics.mean(values),
                            "sample_std_percentage_points": statistics.stdev(values),
                            "range_percentage_points": max(values) - min(values)}
        passed = not gate["below_floor_seeds"] and metrics["mean_foreground"]["range_percentage_points"] <= MAX_RANGE + 1e-10
        gate.update(status="passed" if passed else "failed", metrics=metrics)
    delta = None
    if seeds[0]["status"] == control["status"] == "complete":
        delta = {key: value - control["dice_percent"][key] for key, value in seeds[0]["dice_percent"].items()}
    jobs = {f"fold-{r['seed']}": r for r in seeds}
    counts = scheduler_measurements(results / "scheduler", {**jobs, CONTROL: control})
    if simulated and counts["status"] == "measured":
        counts["status"] = "simulated"
    return {"evidence": "simulation" if simulated else "recorded_reports_and_attempts",
            "train_only_seeds": seeds, "stability": gate, "eligible_to_freeze": gate["status"] == "passed" and not simulated,
            "development_seed_17": control, "train_only_minus_development_percentage_points": delta,
            "scheduled_throughput": counts}


def write_summary(summary, path):
    output = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if path is None:
        print(output, end="")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(output)
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "experiments/train-stats")
    parser.add_argument("--fold-data", type=Path, default=ROOT / "experiments/fold0-data")
    parser.add_argument("--development-results", type=Path, default=ROOT / "experiments/development-stats")
    default_data = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")) / "nnUNet_preprocessed"
    parser.add_argument("--development-data", type=Path, default=default_data)
    parser.add_argument("--output", type=Path, help="Write JSON to this file (default: stdout)")
    parser.add_argument("--simulated", action="store_true", help="Label fixture output as simulated; disables eligibility to freeze the baseline")
    args = parser.parse_args()
    write_summary(summarize(args.results, args.fold_data, args.development_results, args.development_data,
                            simulated=args.simulated), args.output)


if __name__ == "__main__":
    main()
