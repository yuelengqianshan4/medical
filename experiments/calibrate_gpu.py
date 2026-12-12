"""Measure whether two independent KiTS23 training jobs increase throughput on one GPU."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import time
from datetime import datetime, timezone

from schedule_baseline import ROOT, MIN_FREE_MIB, gpu_inventory


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def group_rate(reports):
    # Count actual AdamW updates across independent jobs over their joint wall time.
    # No rank sums and no summing patch rates for intervals that do not coincide.
    begin, end, patches = [], [], 0
    for report in reports:
        if report["global_batch_size"] != 2 or report["world_size"] != 1:
            raise ValueError("Calibration requires independent single-GPU batch-2 jobs")
        runs = report["train"]
        begin.append(datetime.fromisoformat(runs[0]["started_utc"]).timestamp())
        end.append(datetime.fromisoformat(runs[-1]["completed_utc"]).timestamp())
        for run in runs:
            if run["optimizer_updates"] != run["steps"] or not math.isfinite(run["mean_loss"]):
                raise ValueError("Incomplete optimizer updates in the throughput measurement")
            patches += 2 * run["steps"]
    span = max(end) - min(begin)
    if span <= 0 or min(end) - max(begin) < 0.85 * span:
        raise ValueError("Timed training intervals have insufficient overlap")
    return patches / span


def stop_workers(workers):
    for process, _, _ in workers:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for process, _, _ in workers:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_wave(folder, layout, data, workers_per_job, allowance, record):
    if allowance <= 0:
        raise TimeoutError("The calibration device-hour allowance is exhausted")
    folder.mkdir()
    gate = folder / "start"
    workers, launch_times, finish_times = [], {}, {}
    free_before = {gpu.uuid: gpu.free_mib for gpu, _ in layout}
    minimum_free = free_before.copy()
    deadline = time.monotonic() + allowance * 3600 / len(layout)
    with (folder / "memory.csv").open("w", buffering=1) as telemetry:
        telemetry.write("time_s,gpu_uuid,free_mib,utilization_percent\n")
        try:
            for gpu, width in layout:
                launch_times[gpu.uuid] = time.monotonic()
                for i in range(width):
                    seed = (17, 29)[i]
                    job = folder / f"gpu{gpu.index}-s{seed}"
                    job.mkdir()
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu.uuid, PRIMUS_NUM_GPUS="1",
                               PRIMUS_SEED=str(seed), nnUNet_n_proc_DA=str(workers_per_job),
                               nnUNet_preprocessed=str(data), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1")
                    # A lost coordinator must not leave workers training indefinitely.
                    remaining = max(1, int(deadline - time.monotonic()) - 5)
                    cmd = ["timeout", "--kill-after=5", str(remaining), "bash", str(ROOT / "run.sh"), "bench",
                           "--output-dir", str(job), "--start-gate", str(gate),
                           "--warmup", "20", "--steps", "100", "--repeats", "2", "--val-steps", "0"]
                    with (job / "console.log").open("w") as log:
                        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True, cwd=ROOT)
                    workers.append((p, gpu.uuid, job))
            while True:
                for p, _, job in workers:
                    if p.poll() not in (None, 0):
                        raise RuntimeError(f"Benchmark exited {p.returncode}, see {job / 'console.log'}")
                for uuid in launch_times:
                    if all(p.poll() is not None for p, u, _ in workers if u == uuid):
                        finish_times.setdefault(uuid, time.monotonic())
                if len(finish_times) == len(layout):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("GPU calibration reached its device-hour allowance")
                if not gate.exists() and all((job / "ready").is_file() for _, _, job in workers):
                    gate.touch()
                for gpu in gpu_inventory():
                    if gpu.uuid in free_before and gpu.uuid not in finish_times:
                        minimum_free[gpu.uuid] = min(minimum_free[gpu.uuid], gpu.free_mib)
                        telemetry.write(f"{time.time():.3f},{gpu.uuid},{gpu.free_mib},{gpu.utilization}\n")
                        if gpu.free_mib < 2048:
                            raise RuntimeError(f"Less than 2048 MiB remain free on GPU {gpu.index}")
                time.sleep(1)
        finally:
            if len(finish_times) != len(layout):
                stop_workers(workers)
            stopped = time.monotonic()
            record["run_gpu_hours"] += sum(finish_times.get(u, stopped) - t
                                           for u, t in launch_times.items()) / 3600
    results = []
    combined = []
    for gpu, width in layout:
        reports = [json.loads((job / "benchmark.json").read_text()) for _, u, job in workers if u == gpu.uuid]
        rate = group_rate(reports)
        reserved = sum(max(t["peak_reserved_mib"] for t in r["train"]) for r in reports)
        peak = max(reserved, free_before[gpu.uuid] - minimum_free[gpu.uuid])
        results.append({"patches_per_second": rate, "peak_group_mib": peak, "gpu_uuid": gpu.uuid})
        combined.extend(reports)
    return results, group_rate(combined)


def calibrate(output, data, allowance, workers_per_job, single_job_hours):
    if not (0 < allowance <= 20 and single_job_hours > 0 and workers_per_job > 0):
        raise ValueError("Expected a positive device-hour allowance, worker count and job estimate")
    if not (data / "Dataset220_KiTS2023" / "COLIPRIPlans_3d_fullres").is_dir():
        raise ValueError(f"Preprocessing is incomplete at {data}")
    cards = gpu_inventory()
    pair = next((g for g in cards if g.idle(2 * MIN_FREE_MIB)), None)
    if pair is None:
        raise ValueError("No idle GPU with sufficient free memory for a two-job probe")
    solo = next((g for g in cards if g.uuid != pair.uuid and g.name == pair.name and g.idle()), None)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "calibration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = [json.loads(p.read_text()) for p in output.glob("*/account.json")]
        spent = sum(r["run_gpu_hours"] if r["finished"] else r["allowance_gpu_hours"] for r in old)
        run = output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        run.mkdir()
        record = {"finished": False, "run_gpu_hours": 0., "allowance_gpu_hours": allowance,
                  "data": str(data), "workers_per_job": workers_per_job, "gpu_name": pair.name,
                  "jobs_per_gpu": 1, "directory": str(run)}
        write_json(run / "account.json", record)
        try:
            if solo and solo.idle(2 * MIN_FREE_MIB):
                cards_to_measure = [solo, pair]
            else:
                cards_to_measure = [pair]
            measurements, machine_rates = {}, {}
            for width in (1, 2):
                now = {g.uuid: g for g in gpu_inventory()}
                layout = [(now[g.uuid], width) for g in cards_to_measure]
                if not all(g.idle(width * MIN_FREE_MIB) for g, width in layout):
                    raise RuntimeError("An allocated probe GPU is no longer idle")
                measurements[width], machine_rates[width] = run_wave(
                    run / f"wave-{width}", layout, data, workers_per_job, allowance - record["run_gpu_hours"], record)
            single = median(r["patches_per_second"] for r in measurements[1])
            shared = median(r["patches_per_second"] for r in measurements[2])
            solo_rates = {r["gpu_uuid"]: r["patches_per_second"] for r in measurements[1]}
            gains = [r["patches_per_second"] / solo_rates[r["gpu_uuid"]] for r in measurements[2]]
            peak = max(r["peak_group_mib"] for r in measurements[2])
            record.update(single_patches_per_second=single, concurrent_patches_per_second=shared,
                          jobs_per_gpu=2 if min(gains) >= 1.05 and machine_rates[2] >= 1.05 * machine_rates[1] else 1,
                          min_free_mib=max(2 * MIN_FREE_MIB, math.ceil(1.25 * peak)),
                          per_job_estimate_gpu_hours=max(single_job_hours, 2 * single_job_hours * single / shared),
                          measurements=measurements, machine_patches_per_second=machine_rates)
        except BaseException as exc:
            record["error"] = str(exc) or type(exc).__name__
            raise
        finally:
            record.update(finished=True, calibration_gpu_hours=spent + record["run_gpu_hours"])
            write_json(run / "account.json", record)
            write_json(output / "latest.json", record)
        print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/train-stats/calibration")
    parser.add_argument("--data", type=Path, default=ROOT / "experiments/fold0-data")
    parser.add_argument("--max-gpu-hours", type=float, default=0.5,
                        help="Hard physical device-hour allowance for this probe, including compilation")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("nnUNet_n_proc_DA", "12")))
    parser.add_argument("--single-job-hours", type=float, default=4.5)
    args = parser.parse_args()
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    try:
        calibrate(args.output.resolve(), args.data.resolve(), args.max_gpu_hours, args.workers, args.single_job_hours)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
