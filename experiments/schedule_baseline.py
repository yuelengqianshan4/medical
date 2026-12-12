"""Schedule three fold-0 seed replications and the budgeted normalization control on idle GPUs."""
import argparse
import csv
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLD = Path("Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres/fold_0")
SEEDS = (17, 29, 43)
CONTROL = "all-17"
MIN_FREE_MIB = 16384


@dataclass(frozen=True)
class GPU:
    index: int
    uuid: str
    name: str
    free_mib: int
    utilization: int
    compute_busy: bool

    def idle(self, min_free_mib=MIN_FREE_MIB):
        return not self.compute_busy and self.utilization <= 5 and self.free_mib >= min_free_mib


def gpu_inventory():
    def query(kind, fields):
        cmd = ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"]
        output = subprocess.check_output(cmd, text=True, timeout=20)
        return list(csv.reader(output.splitlines(), skipinitialspace=True))

    devices = query("gpu", "index,uuid,name,memory.free,utilization.gpu")
    apps = query("compute-apps", "gpu_uuid,pid")
    busy = {uuid for uuid, pid in apps if pid.strip()}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = None if visible is None else [item.strip() for item in visible.split(",") if item.strip()]
    result = []
    for index, uuid, name, free, util in devices:
        if allowed is not None and not any(item == index or uuid.startswith(item) for item in allowed):
            continue
        result.append(GPU(int(index), uuid, name, int(free), int(util), uuid in busy))
    return result


def read(path):
    return json.loads(path.read_text())


def number(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {name}: {value}")
    return value


def locked(path):
    if not path.exists():
        return False
    with path.open() as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def attempt_records(directory):
    records = []
    for path in sorted(directory.glob("*/attempt.json")):
        job = read(path)
        job["id"] = path.parent.name
        job["live"] = locked(path)
        job["exit"] = None
        timing = path.with_name("elapsed.txt")
        if job["live"]:
            job["seconds"] = max(0., time.time() - job["start"])
        elif timing.is_file() and timing.read_text().strip():
            seconds, status = timing.read_text().splitlines()[-1].split()
            job.update(seconds=number(seconds, timing), exit=int(status))
        else:
            # A host reset can lose GNU time's exit record. Charge the entire allocation.
            job["seconds"] = job["limit_seconds"]
        job["wall_seconds"] = job["seconds"]
        gpu_end = path.with_name("gpu-end.txt")
        job["on_gpu"] = job["live"] and not gpu_end.is_file()
        if gpu_end.is_file():
            job["seconds"] = max(0., number(gpu_end.read_text(), gpu_end) - job["start"])
        records.append(job)
    return records


def gpu_hours(records, reserve=False):
    intervals = defaultdict(list)
    for r in records:
        seconds = max(r["seconds"], r["limit_seconds"]) if reserve and r["on_gpu"] else r["seconds"]
        intervals[r["gpu"]].append((r["start"], r["start"] + seconds))
    total = 0.
    for spans in intervals.values():
        previous_end = 0.
        for start, end in sorted(spans):
            total += max(0., end - max(previous_end, start))
            previous_end = max(previous_end, end)
    return total / 3600


def external_hours(roots, known_attempts):
    """Count pre-scheduler seeded training and validation, including failed invocations."""
    total = 0.
    seen = set()
    for root in roots:
        for cfg in root.glob(f"baseline-s*/nnUNet_results/{FOLD}/timing/*/*/config"):
            if cfg.resolve() in seen or cfg.parent.parent.name not in {"train", "validate"}:
                continue
            seen.add(cfg.resolve())
            env = dict(line.split("=", 1) for line in cfg.read_text().splitlines())
            if env.get("PRIMUS_SCHEDULER_ATTEMPT") in known_attempts:
                continue
            wall = cfg.parent / "wall_seconds.txt"
            if not wall.is_file() or not wall.read_text().strip():
                raise ValueError(f"Unaccounted external invocation: {cfg.parent}")
            total += number(wall.read_text().splitlines()[-1], wall) * int(env["PRIMUS_NUM_GPUS"]) / 3600
    return total


def completed(results, seed, preprocess):
    report = results / "fold0_report.json"
    if not report.is_file():
        return False
    run = read(report)
    config = run["configuration"]
    return (run["training"]["complete"] and run["training"]["training_iterations"] == 37500
            and run["evaluation"]["complete"] and run["evaluation"]["dice"]["cases"] == 98
            and str(config["trainer"]["training_seed"]) == str(seed)
            and str(config["trainer"]["is_ddp"]).lower() == "false"
            and Path(config["preprocessed_dataset_dir"]).resolve() == preprocess / FOLD.parts[0])


def compatible_fold(fold, preprocess, seed):
    for cfg in (fold / "timing/train").glob("*/config"):
        env = dict(line.split("=", 1) for line in cfg.read_text().splitlines())
        if (env.get("PRIMUS_NUM_GPUS") != "1" or env.get("PRIMUS_SEED") != str(seed)
                or Path(env["nnUNet_preprocessed"]).resolve() != preprocess):
            raise ValueError(f"Previous run at {fold} uses different data, seed or GPU topology")


def work_remaining(fold):
    if not any(fold.glob("checkpoint_*")):
        return 1.
    from nnunetv2.run.run_training import _checkpoint_to_continue_from, _stored_epoch

    checkpoint = _checkpoint_to_continue_from(str(fold))
    epoch = _stored_epoch(checkpoint) if checkpoint else None
    # The single-card forecast assigns 25% to sliding-window validation. Reserve that even at epoch 150.
    return 1. - .75 * min(150, max(0, epoch or 0)) / 150


def group_size(gpu, calibration):
    if calibration.get("gpu_name") != gpu.name or calibration.get("jobs_per_gpu", 1) <= 1:
        return 1
    single = number(calibration["single_patches_per_second"], "single throughput")
    aggregate = number(calibration["concurrent_patches_per_second"], "concurrent throughput")
    if (single <= 0 or aggregate < 1.05 * single or not gpu.idle(calibration["min_free_mib"])):
        return 1
    return min(len(SEEDS) + 1, int(calibration["jobs_per_gpu"]))


def calibration_hours(path, latest):
    accounts = [read(p) for p in path.parent.glob("*/account.json")]
    total = sum(number(r["run_gpu_hours"] if r["finished"] else r["allowance_gpu_hours"], "probe cost")
                for r in accounts)
    return max(total, number(latest.get("calibration_gpu_hours", 0), "calibration_gpu_hours"))


def assign(available, jobs, calibration):
    groups = [[] for _ in available]
    for slot in range(len(jobs)):
        for gpu, group in zip(available, groups):
            if slot < group_size(gpu, calibration) and jobs:
                group.append(jobs.pop(0))
    return [(gpu, seeds) for gpu, seeds in zip(available, groups) if seeds]


def launch(root, directory, results, preprocess, gpu, task, seed, limit, group, calibration_id=None):
    # An inherited open-file lock identifies the running command across scheduler restarts.
    name = f"{task}-{time.time_ns()}"
    folder = directory / name
    folder.mkdir()
    fold = results / f"baseline-s{seed}/nnUNet_results" / FOLD
    compatible_fold(fold, preprocess, seed)
    command = ["bash", str(root / "run.sh"), "reproduce"]
    if any((fold / f"checkpoint_{name}.{suffix}").is_file()
           for name in ("latest", "best", "final") for suffix in ("safetensors", "pth")):
        command.append("--c")
    env = dict(os.environ, PRIMUS_NUM_GPUS="1", PRIMUS_SEED=str(seed),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES=gpu.uuid, nnUNet_results=str(results),
               nnUNet_preprocessed=str(preprocess), PRIMUS_SCHEDULER_ATTEMPT=name, PRIMUS_SCHEDULER_DIR=str(folder))
    env.setdefault("nnUNet_n_proc_DA", "12")
    timing = ["/usr/bin/time", "-q", "-f", "%e %x", "-o", str(folder / "elapsed.txt")]
    grace = min(5., limit / 4)
    deadline = ["timeout", f"--kill-after={grace}", str(limit - grace)]
    with (folder / "attempt.json").open("x+") as guard, (folder / "console.log").open("w") as log:
        fcntl.flock(guard, fcntl.LOCK_EX)
        job = dict(task=task, seed=seed, gpu=gpu.uuid, name=gpu.name, group=group, start=time.time(),
                   limit_seconds=limit, command=command, calibration=calibration_id)
        json.dump(job, guard)
        guard.flush()
        try:
            process = subprocess.Popen(timing + deadline + command, cwd=root, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, pass_fds=(guard.fileno(),), start_new_session=True)
        except OSError:
            (folder / "elapsed.txt").write_text("0 127\n")
            raise
    print(f"Started {name} on {gpu.uuid}, allowance {limit / 3600:.2f} GPUh", flush=True)
    return process


def write_adjudication(results, fold_data, development_results, development_data, budget):
    if __package__:
        from .baseline_summary import summarize, write_summary
    else:
        from baseline_summary import summarize, write_summary
    summary = summarize(results, fold_data, development_results, development_data)
    summary["budget"] = budget
    write_summary(summary, results / "baseline_summary.json")
    return summary["stability"]["status"]


def schedule(args, root=ROOT, adjudicate=write_adjudication):
    root = root.resolve()
    results = (args.results or root / "experiments/train-stats").resolve()
    preprocess = (root / "experiments/fold0-data").resolve()
    if not (preprocess / FOLD.parts[0] / "COLIPRIPlans.json").is_file():
        raise ValueError(f"Run experiments/prepare_fold0.py first: {preprocess}")
    directory = results / "scheduler"
    directory.mkdir(parents=True, exist_ok=True)
    calibration_path = args.calibration or results / "calibration/latest.json"
    budget = number(args.budget, "GPU-hour budget")
    estimate = number(args.estimate, "one-seed GPU hours")
    if estimate <= 0 or args.poll <= 0 or not 0 < budget <= 20:
        raise ValueError("Expected positive estimate, polling interval and budget of at most 20 GPUh")
    if args.calibration and not calibration_path.is_file():
        raise ValueError(f"Missing calibration file: {calibration_path}")
    data_root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve()
    legacy = root / "experiments"
    control = legacy / "development-stats"
    control_data = data_root / "nnUNet_preprocessed"
    old_control_fold = legacy / "baseline-s17/nnUNet_results" / FOLD
    if not (control / "baseline-s17").exists() and any((old_control_fold / "timing/train").glob("*/config")):
        try:
            compatible_fold(old_control_fold, control_data, 17)
        except ValueError:
            pass
        else:
            control = legacy
    roots = {results, legacy, data_root, legacy / "development-stats", legacy / "train-stats"}
    tasks = {f"fold-{seed}": (seed, results, preprocess) for seed in SEEDS}
    tasks[CONTROL] = (17, control, control_data)
    with (directory / "scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = attempt_records(directory)
        if (args.calibrate and not calibration_path.exists() and not records
                and not any(calibration_path.parent.glob("*/account.json"))
                and not (directory / "calibration-attempted").exists()):
            remaining = budget - number(args.spent_gpu_hours, "spent_gpu_hours") - external_hours(roots, set())
            allowance = min(.5, remaining - len(SEEDS) * estimate)
            if allowance > 0 and any(g.idle(2 * MIN_FREE_MIB) for g in gpu_inventory()):
                (directory / "calibration-attempted").touch()
                subprocess.run([sys.executable, str(root / "experiments/calibrate_gpu.py"),
                                "--data", str(preprocess), "--output", str(calibration_path.parent),
                                "--max-gpu-hours", str(allowance), "--single-job-hours", str(estimate)], cwd=root)
        # A failure gets one new attempt on a later invocation so persistent errors do not consume all seeds' budget.
        attempted = set()
        children = []
        previous = None
        while True:
            children = [child for child in children if child.poll() is None]
            if locked(calibration_path.parent / "calibration.lock"):
                time.sleep(args.poll)
                continue
            calibration = read(calibration_path) if calibration_path.is_file() else {}
            extra = number(args.spent_gpu_hours, "spent_gpu_hours") + calibration_hours(calibration_path, calibration)
            if (calibration.get("data", str(preprocess)) != str(preprocess) or
                    calibration.get("workers_per_job", 12) != int(os.environ.get("nnUNet_n_proc_DA", "12"))):
                calibration = {}
            records = attempt_records(directory)
            calibration_id = calibration.get("directory", str(calibration_path))
            if any(r["group"] > 1 and r.get("calibration") == calibration_id
                   and not r["live"] and r["exit"] != 0 for r in records):
                calibration = {}
            live = [r for r in records if r["live"]]
            running = {r["task"] for r in live}
            attempted.update(running)
            done = {key for key, (seed, parent, data) in tasks.items()
                    if completed(parent / f"baseline-s{seed}/nnUNet_results", seed, data)}
            failed = attempted - done - running
            external = external_hours(roots, {r["id"] for r in records})
            accounting = {
                "budget_gpu_hours": budget, "external_invocation_gpu_hours": external,
                "additional_reported_gpu_hours": args.spent_gpu_hours, "calibration_gpu_hours": extra - args.spent_gpu_hours,
                "total_charged_gpu_hours": extra + external + gpu_hours(records),
            }
            available_hours = budget - extra - external - gpu_hours(records, reserve=True)
            status = (tuple(sorted(done)), tuple(sorted(running)), tuple(sorted(failed)))
            if status != previous:
                print(f"Completed {status[0]}, live {status[1]}, failed {status[2]}; "
                      f"spent {extra + external + gpu_hours(records):.3f} GPUh", flush=True)
                previous = status
            pending = [s for s in tasks if s not in done | running | attempted]
            if not pending and not live:
                verdict = adjudicate(results, preprocess, control, control_data, accounting)
                return 0 if len(done) == len(tasks) and verdict == "passed" else 1
            if pending:
                for key in pending:
                    seed, parent, data = tasks[key]
                    compatible_fold(parent / f"baseline-s{seed}/nnUNet_results" / FOLD, data, seed)
                if CONTROL in pending and failed:
                    pending.remove(CONTROL)
                    if not pending and not live:
                        adjudicate(results, preprocess, control, control_data, accounting)
                        return 1
                observed = [r["seconds"] / 3600 for r in records
                            if r["exit"] == 0 and r["group"] == 1 and "--c" not in r["command"] and r["task"] in done]
                single_hours = max(observed, default=estimate)
                estimates = {}
                for key in pending:
                    seed, parent, _ = tasks[key]
                    fold = parent / f"baseline-s{seed}/nnUNet_results" / FOLD
                    estimates[key] = single_hours * work_remaining(fold)
                affordable = [key for key in pending if available_hours >= estimates[key]]
                if set(pending) - {CONTROL} - set(affordable) and CONTROL in affordable:
                    affordable.remove(CONTROL)
                if pending and not live and not affordable:
                    print(f"Budget stop: {available_hours:.3f} GPUh left, estimated costs {estimates}")
                    verdict = adjudicate(results, preprocess, control, control_data, accounting)
                    return 0 if set(tasks) - {CONTROL} <= done and verdict == "passed" else 2
                inventory = gpu_inventory()
                if not inventory:
                    raise ValueError("No GPUs visible to the scheduler")
                occupied = {r["gpu"] for r in live if r["on_gpu"]}
                idle = [g for g in inventory if g.idle() and g.uuid not in occupied]
                remaining_weight = sum(estimates[key] for key in affordable)
                launches = []
                for gpu, seeds in assign(idle, affordable.copy(), calibration):
                    group_estimate = estimates[seeds[0]]
                    if len(seeds) > 1:
                        group_estimate = number(calibration["per_job_estimate_gpu_hours"], "concurrent job hours")
                        if group_estimate <= 0:
                            raise ValueError("Concurrent job hours must be positive")
                        group_estimate *= max(estimates[key] for key in seeds) / single_hours
                        if group_estimate > available_hours:
                            seeds = seeds[:1]
                            group_estimate = estimates[seeds[0]]
                    if available_hours < group_estimate:
                        continue
                    weight = sum(estimates[key] for key in seeds)
                    allocated = min(available_hours, max(group_estimate, available_hours * weight / remaining_weight))
                    for key in seeds:
                        launches.append((key, gpu, allocated, len(seeds)))
                    available_hours -= allocated
                    remaining_weight -= weight
                for key, gpu, allocation, group in sorted(launches, key=lambda item: item[0] == CONTROL):
                    if key == CONTROL and set(tasks) - {CONTROL} - done - attempted:
                        continue
                    seed, parent, data = tasks[key]
                    children.append(launch(root, directory, parent, data, gpu, key,
                                           seed, allocation * 3600, group, calibration_id))
                    attempted.add(key)
            time.sleep(args.poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibrate", action="store_true",
                        help="First measure two independent training jobs per idle GPU (up to 0.5 GPUh)")
    parser.add_argument("--budget", type=float, default=20.)
    parser.add_argument("--spent-gpu-hours", type=float, default=0.,
                        help="Additional baseline costs outside the seeded timing records and calibration")
    parser.add_argument("--estimate", type=float, default=4.5, help="Initial single-GPU hours per complete seed")
    parser.add_argument("--poll", type=float, default=15.)
    args = parser.parse_args()
    try:
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            raise ValueError(f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) cannot access CUDA. "
                             f"Check NVIDIA device access in this process; CUDA_VISIBLE_DEVICES="
                             f"{os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}. No training was launched.")
        return schedule(args)
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
