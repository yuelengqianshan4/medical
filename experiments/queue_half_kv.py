"""Schedule the single Half KV comparison on an idle GPU, with priority for Half pilot training."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
from time import sleep

from experiments.baseline_summary import write_summary
from experiments.loop_budget import stage_budget
from experiments.queue_half import HERE, PILOT_SECONDS, SHARED
from experiments.queue_loop_full import held
from experiments.schedule_baseline import gpu_inventory


SECONDS = 240
SELECTION = HERE / "loop-audit/half-init.json"
RESULT = HERE / "loop-audit/half-kv-gpu.json"


def choose_gpu(idle, available, pilot_booked):
    if not idle or available < SECONDS:
        return None
    if not pilot_booked and available >= PILOT_SECONDS:
        if len(idle) < 2 or available < PILOT_SECONDS + SECONDS:
            return None
        return idle[-1]
    return idle[0]


def record_failure(code, attempt):
    row = json.loads(RESULT.read_bytes()) if RESULT.exists() else {}
    elapsed = (attempt / "elapsed").read_text().split()
    timed_out = code == 124 or (code == 137 and elapsed and float(elapsed[0]) >= SECONDS - 5)
    row.update(status="time_limit" if timed_out else "failed", exit_status=code,
               allocation=str(attempt), max_wall_seconds=SECONDS)
    if elapsed:
        row["allocated_wall_s"] = float(elapsed[0])
    write_summary(row, RESULT)


def dispatch(root):
    while True:
        budget = stage_budget(root, "pilot")
        attempts = budget["attempts"]
        prior = [r for r in attempts if r["attempt"].startswith("HalfKV-s17-")]
        if prior:
            print(prior[-1]["log"], flush=True)
            return
        available = budget["available_to_allocate_seconds"]
        if available + budget["unsettled_reservation_seconds"] < SECONDS:
            write_summary({"status": "insufficient_pilot_budget", "available_seconds": available}, RESULT)
            return
        if SELECTION.is_file() and available >= SECONDS:
            occupied = {r["gpu"] for r in attempts if r["exit_status"] is None}
            idle = sorted((g for g in gpu_inventory() if g.uuid not in occupied and g.idle()
                           and not held(root / "attempts" / f"{g.uuid}.lock")), key=lambda g: g.index)
            booked = any(r["attempt"].startswith(f"{SHARED}-s17-") for r in attempts)
            gpu = choose_gpu(idle, available, booked)
            if gpu:
                run = subprocess.run(["bash", "experiments/run_loop.sh", "HalfKV", "17", gpu.uuid, str(SECONDS)],
                                     cwd=HERE.parent, capture_output=True, text=True)
                if run.returncode == 0:
                    print(RESULT, flush=True)
                    return
                if not any(s in run.stderr for s in ("GPU is reserved:", "has active compute processes:",
                                                     "MiB free", "budget exhausted:")):
                    raise RuntimeError(f"Half KV comparison exited {run.returncode}: {run.stdout} {run.stderr}")
        sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-failure", type=int)
    parser.add_argument("--attempt", type=Path)
    args = parser.parse_args()
    if args.record_failure is not None:
        record_failure(args.record_failure, args.attempt)
    else:
        root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve() / "loop"
        with (root / "attempts/half-kv.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            dispatch(root)
