"""Count fit and validation work for a completed KiTS23 model using its recorded run."""
import argparse
import csv
from datetime import datetime
import json
from math import prod
import os
from pathlib import Path
import re
from statistics import mean, median
from zoneinfo import ZoneInfo

from experiments.baseline_summary import SEEDS, write_summary
from experiments.loop_budget import stage_budget
from experiments.score_loop import final_adamw_observation
from experiments.summarize_loop import TRAINERS, summarize as summarize_scores
from experiments.validation_workload import validation_workload


HERE = Path(__file__).resolve().parent


def load_samples(path):
    with path.open() as file:
        rows = list(csv.DictReader(file, skipinitialspace=True))
    return [(datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
             .replace(tzinfo=ZoneInfo("Asia/Shanghai")).timestamp(),
             int(row["utilization.gpu [%]"]), int(row["memory.used [MiB]"])) for row in rows]


def sampled_device(rows, start, end):
    samples = [(busy, memory) for timestamp, busy, memory in rows if start <= timestamp <= end]
    if not samples:
        raise ValueError("No device samples cover the recorded interval")
    return {"samples": len(samples), "sampled_peak_mib": max(memory for _, memory in samples),
            "median_gpu_active_percent": median(busy for busy, _ in samples)}


def summarize(report_path, gpu_csv, *, lineage=None):
    report = json.loads(report_path.read_text())
    windows = validation_workload(report_path)
    train, config, timings = report["training"], report["configuration"], report["timings"]
    trainer = train["checkpoint_metadata"]["trainer_name"]
    shapes = json.loads((HERE / "loop-audit/training_cost.json").read_text())
    name = {"COLIPRIPrimusTrainer": "COLIPRIPilotBaseline", "COLIPRILoopTrainer": "COLIPRILoopPilotTrainer",
            "COLIPRIUntiedTrainer": "COLIPRIUntiedPilotTrainer",
            "COLIPRIShallowTrainer": "COLIPRIShallowPilotTrainer",
            "COLIPRIGatedTrainer": "COLIPRIGatedPilotTrainer",
            "COLIPRIGatedUntiedTrainer": "COLIPRIGatedUntiedPilotTrainer",
            "COLIPRIMiddleTrainer": "COLIPRIMiddlePilotTrainer",
            "COLIPRIMiddleUntiedTrainer": "COLIPRIMiddleUntiedPilotTrainer",
            "COLIPRIMiddleShallowTrainer": "COLIPRIMiddleShallowPilotTrainer",
            "COLIPRIHalfTrainer": "COLIPRIHalfPilotTrainer",
            "COLIPRIHalfUntiedTrainer": "COLIPRIHalfUntiedPilotTrainer",
            "COLIPRIHalfShallowTrainer": "COLIPRIHalfShallowPilotTrainer"}.get(trainer, trainer)
    cost = shapes["models"][name]
    plan = config["plan"]
    if plan["batch_size"] != shapes["batch"] or plan["patch_size"] != shapes["crop_shape"]:
        raise ValueError("Measured training shape differs from the compute audit")
    jobs = timings["train"]["invocations"]
    if (not jobs or timings["validate"]["invocations"] or
            (len(jobs) != 1 and (not lineage or len(lineage) != len(jobs)))):
        raise ValueError("Expected inline validation and samples for all contributing training invocations")
    run = jobs[-1]
    directory = Path(train["checkpoint"]).parent
    gpu_csv = gpu_csv.resolve()
    if (gpu_csv.parent / "gpu").is_file():
        sampler_uuid = (gpu_csv.parent / "gpu").read_text().strip()
        seed = int(config["trainer"]["training_seed"])
        if (sampler_uuid != run["config"]["CUDA_VISIBLE_DEVICES"] or
                not gpu_csv.parent.name.startswith(f"{trainer}-s{seed}-")):
            raise ValueError("Device samples belong to a different trial")
    elif gpu_csv.parent != directory / "timing":
        raise ValueError("Unknown device sample source")
    samples = (load_samples(gpu_csv) if not lineage else
               [s for attempt in lineage for s in load_samples(Path(attempt["log"]).with_name("gpu.csv"))])
    history = train["history"]
    starts, ends = history["epoch_start_timestamps"], history["epoch_end_timestamps"]
    log = Path(windows["console_log"]).read_text()
    case_times = re.findall(r"([\d-]+ [\d:.]+): predicting case_\d+", log)
    done = re.findall(r"([\d-]+ [\d:.]+): Final sliding-window validation wall seconds", log)
    if len(case_times) != windows["cases"] or len(done) != 1:
        raise ValueError("Missing or repeated validation phase in training log")
    zone = ZoneInfo("Asia/Shanghai")
    validation_start = datetime.fromisoformat(case_times[0]).replace(tzinfo=zone).timestamp()
    validation_end = datetime.fromisoformat(done[0]).replace(tzinfo=zone).timestamp()
    batch, epochs, iterations = plan["batch_size"], train["completed_epochs"], train["training_iterations"]
    online = int(config["trainer"]["num_val_iterations_per_epoch"]) * epochs * batch
    fit_seconds = timings["train"]["fit_wall_seconds"]
    validation_seconds = windows["validation_wall_seconds"]
    fit_source = "trainer invocation wall minus inline validation"
    if lineage and any(job["wall_seconds"] is None for job in jobs):
        fit_seconds = sum(attempt["wall_seconds"] for attempt in lineage) - validation_seconds
        fit_source = "outer GNU-time receipts for the contributing invocations minus inline validation"
    final_updates = train.get("final_successful_updates")
    final_source = "optimizer_checkpoint" if final_updates is not None else None
    logged = train.get("final_adamw_log_observation")
    if logged is not None:
        if logged != final_adamw_observation(report):
            raise ValueError("Saved final AdamW observation differs from the successful training console")
        final_updates, final_source = logged["successful_updates"], logged["source"]
    return {
        "report": str(report_path.resolve()), "gpu_csv": str(gpu_csv), "trainer": trainer,
        "parameters": cost["parameters"], "batch_size": batch, "patch_size": plan["patch_size"],
        "training_iterations": iterations, "training_crops": batch * iterations,
        "optimizer_step_observation": train.get("optimizer_step_observation"),
        "iterations_after_optimizer_checkpoint": train.get("iterations_after_optimizer_checkpoint"),
        "final_adamw_log_observation": logged, "final_successful_updates": final_updates,
        "final_successful_updates_source": final_source,
        "final_skipped_iterations": iterations - final_updates if final_updates is not None else None,
        "training_input_voxels": prod(plan["patch_size"]) * batch * iterations,
        "training_math_forward_and_backward_flops": cost["math_forward_and_backward_flops_per_training_batch"] * iterations,
        "online_validation_crops": online,
        "online_validation_forward_flops": online * cost["forward_flops_per_inference_crop"],
        "fit_wall_seconds_including_online_validation_and_setup": fit_seconds,
        "fit_wall_time_source": fit_source,
        "train_crops_per_second_of_fit_wall": iterations * batch / fit_seconds,
        "median_epoch_seconds": median(history["epoch_seconds"]),
        "between_epoch_wall_seconds": sum(b - a for a, b in zip(ends[:-1], starts[1:])),
        "device_first_epoch_start_through_last_epoch_end": sampled_device(samples, starts[0], ends[-1]),
        "validation_cases": windows["cases"], "validation_windows": windows["total_tiles"],
        "validation_forwards_per_window": windows["forwards_per_tile"], "validation_forwards": windows["total_forwards"],
        "validation_forward_flops": windows["total_forwards"] * cost["forward_flops_per_inference_crop"],
        "validation_wall_seconds_including_export_and_scoring": validation_seconds,
        "validation_windows_per_wall_second": windows["total_tiles"] / validation_seconds,
        "device_first_validation_case_through_trainer_scoring": sampled_device(samples, validation_start, validation_end),
        "whole_attempt_sampled_peak_mib": max(memory for _, _, memory in samples),
        "cpu_rescoring_wall_seconds": report.get("cpu_scoring", {}).get("wall_seconds"),
        "compute_method": shapes["method"],
    }


def contributing_attempts(report_path, attempts):
    jobs = json.loads(report_path.read_text())["timings"]["train"]["invocations"]
    matched = []
    for job in jobs:
        # run.sh tees this exact training invocation to both console.log and the outer ledger log.
        log = Path(job["console_log"]).read_bytes()
        options = [a for a in attempts if a["gpu"] == job["config"]["CUDA_VISIBLE_DEVICES"] and
                   a["exit_status"] is not None and (job["exit_status"] is None or job["exit_status"] == a["exit_status"])
                   and log and log in Path(a["log"]).read_bytes()]
        if len(options) != 1 or options[0] in matched:
            raise ValueError(f"Cannot uniquely associate an attempt with {job['console_log']}")
        matched.append(options[0])
    if not matched or matched[-1]["exit_status"] != 0 or jobs[-1]["exit_status"] != 0:
        raise ValueError(f"Expected a successful final training attempt: {report_path}")
    return matched


def h1_resources(root, hypothesis="H1"):
    scores = summarize_scores(hypothesis, root)
    ledger = stage_budget(root, "full")
    completed = 0
    arms = {}
    all_attempts = []
    for arm, trainer in TRAINERS[hypothesis].items():
        rows = {}
        for seed in SEEDS:
            attempts = [a for a in ledger["attempts"] if a["attempt"].startswith(f"{trainer}-s{seed}-")]
            all_attempts.extend(attempts)
            accepted = scores["arms"][arm]["by_seed"].get(seed)
            if accepted:
                report = Path(accepted["report"])
                lineage = contributing_attempts(report, attempts)
                final = lineage[-1]
                result = summarize(report, Path(final["log"]).with_name("gpu.csv"), lineage=lineage)
                if result["training_iterations"] != 37500 or result["validation_cases"] != 98:
                    raise ValueError(f"Expected 150 epochs and 98 final validations: {report}")
                result.update(status="scored", scored_attempt=final["attempt"], gpu=final["gpu"],
                              contributing_attempts=[a["attempt"] for a in lineage],
                              contributing_gpu_hours=sum(a["wall_seconds"] for a in lineage) / 3600)
                completed += 1
            else:
                latest = attempts[-1] if attempts else None
                if scores["status"] == "stopped":
                    status = "stopped_during_training" if latest else "cancelled_before_start"
                elif latest is None:
                    status = "not_started"
                elif latest["exit_status"] is None:
                    status = "running_or_unsettled"
                elif latest["exit_status"] == 0:
                    status = "awaiting_cpu_score"
                else:
                    status = "attempt_failed"
                result = {"status": status, "report": scores["arms"][arm]["missing_reports"][seed]}
            rows[seed] = {**result, "attempts": attempts}
        summary = None
        if all(r["status"] == "scored" for r in rows.values()):
            summary = {key: mean(r[key] for r in rows.values()) for key in
                       ("fit_wall_seconds_including_online_validation_and_setup",
                        "validation_wall_seconds_including_export_and_scoring", "cpu_rescoring_wall_seconds",
                        "contributing_gpu_hours")}
            summary["max_whole_attempt_sampled_peak_mib"] = max(r["whole_attempt_sampled_peak_mib"] for r in rows.values())
        arms[arm] = {"trainer": trainer, "seeds": rows, "three_seed_resource_summary": summary}
    key = hypothesis.lower()
    return {"status": scores["status"], "scored": completed, "planned": 9,
            "scope": f"{hypothesis} full-training arms, 17/29/43. All attempts below are charged for one physical GPU. "
                     "CPU rescoring follows device release. Peaks use five-second nvidia-smi board samples.",
            "arms": arms, f"settled_{key}_attempt_gpu_hours": sum(a["wall_seconds"] for a in all_attempts
                                                              if a["wall_seconds"] is not None) / 3600,
            f"failed_{key}_attempt_gpu_hours": sum(a["wall_seconds"] for a in all_attempts
                                               if a["exit_status"] not in (None, 0)) / 3600,
            f"unsettled_reserved_{key}_gpu_hours": sum(a["limit_seconds"] for a in all_attempts if a["exit_status"] is None) / 3600}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?")
    parser.add_argument("gpu_csv", type=Path, nargs="?")
    parser.add_argument("--h1", action="store_true", help="Summarize only the nine registered H1 full-training runs")
    parser.add_argument("--loop-root", type=Path,
                        default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")) / "loop")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.h1:
        if args.report or args.gpu_csv:
            parser.error("--h1 discovers the nine registered reports and their matching attempts")
        write_summary(h1_resources(args.loop_root.resolve()), args.output)
    elif args.report and args.gpu_csv:
        write_summary(summarize(args.report, args.gpu_csv), args.output)
    else:
        parser.error("provide report and gpu_csv together, or --h1")
