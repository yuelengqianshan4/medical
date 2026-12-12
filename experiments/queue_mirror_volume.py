"""Dispatch fold-0 inference checks on idle GPUs at the end of the nine H1 trials."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
from time import sleep

from experiments.loop_budget import require_h1_active, stage_budget
from experiments.queue_loop_full import JOBS, held, label
from experiments.schedule_baseline import ROOT, gpu_inventory


LIMIT_SECONDS = 10800


def idle_gpu(root, busy):
    for gpu in sorted(gpu_inventory(), key=lambda g: g.index):
        if gpu.uuid not in busy and gpu.idle() and not held(root / "attempts" / f"{gpu.uuid}.lock"):
            return gpu
    return None


def queue(root):
    names = [label(job) for job in JOBS]
    previous = None
    while True:
        require_h1_active(root)
        full = stage_budget(root, "full")["attempts"]
        latest = {}
        for name in names:
            matches = [r for r in full if r["attempt"].startswith(name + "-")]
            if matches:
                latest[name] = matches[-1]
        success = sum(r["exit_status"] == 0 for r in latest.values())
        state = len(latest), success
        if state != previous:
            print(f"H1 full trials allocated {state[0]}/9, with {success}/9 GPU exit receipts", flush=True)
            previous = state
        failed = [r["log"] for r in latest.values() if r["exit_status"] not in (0, None)]
        if failed:
            raise RuntimeError(f"Full training requires attention: {failed}")
        if len(latest) == len(names) and success >= len(names) - 1:
            pilot = stage_budget(root, "pilot")
            prior = [r for r in pilot["attempts"] if r["attempt"].startswith("MirrorVolumeFull-s17-")]
            if prior:
                print(f"Existing frozen fold measurement: {prior[-1]}", flush=True)
                return
            if pilot["available_to_allocate_seconds"] < LIMIT_SECONDS:
                raise RuntimeError("Insufficient remaining pilot budget for the frozen fold measurement")
            busy = {r["gpu"] for r in full if r["exit_status"] is None}
            gpu = idle_gpu(root, busy)
            if gpu:
                print(f"Starting serial/four-stream comparison on idle GPU {gpu.index}", flush=True)
                subprocess.run(["nice", "-n", "5", "bash", "experiments/run_loop.sh", "MirrorVolumeFull",
                                "17", gpu.uuid, str(LIMIT_SECONDS)], cwd=ROOT, check=True)
                return
        elif not held(root / "attempts/full-queue/queue.lock"):
            raise RuntimeError("H1 queue ended before the eight successful GPU receipts")
        sleep(30)


def selected_raw(root):
    selection = ROOT / "experiments/loop-full-h1.json"
    result = root / "raw-selected-s17-cuda/result.json"
    seconds = 900
    print("Waiting for the complete H1 selection to verify its raw-CT GPU inference", flush=True)
    while not selection.is_file():
        require_h1_active(root)
        sleep(30)
    full = json.loads(selection.read_bytes())
    if full["status"] != "complete" or not full.get("selected_model"):
        raise ValueError(f"No final H1 model in {selection}")
    while True:
        require_h1_active(root)
        budget = stage_budget(root, "full")
        prior = [row for row in budget["attempts"] if row["attempt"].startswith("RawVolumeFinal-s17-")]
        if prior and prior[-1]["exit_status"] is not None:
            if prior[-1]["exit_status"] != 0 or not result.is_file():
                raise RuntimeError(f"Raw-CT GPU check needs attention: {prior[-1]['log']}")
            measured = json.loads(result.read_bytes())
            if (measured["status"] != "complete" or measured["device"] != "cuda"
                    or measured["selected_checkpoint"] != full["selected_model"]["checkpoint"]):
                raise ValueError(f"Raw-CT report differs from the selected final checkpoint: {result}")
            print(result, flush=True)
            return
        if not prior:
            if budget["available_to_allocate_seconds"] < seconds:
                raise RuntimeError("Insufficient full-stage budget for the 15-minute raw-CT allocation")
            busy = {row["gpu"] for row in budget["attempts"] if row["exit_status"] is None}
            gpu = idle_gpu(root, busy)
            if gpu:
                print(f"Verifying the selected final checkpoint on GPU {gpu.index}", flush=True)
                subprocess.run(["bash", "experiments/run_loop.sh", "RawVolumeFinal", "17", gpu.uuid, str(seconds)],
                               cwd=ROOT, check=True)
                continue
        sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-raw", action="store_true", help="Verify raw-CT inference of the selected seed-17 final")
    args = parser.parse_args()
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve() / "loop"
    require_h1_active(root)
    name = "selected-raw.lock" if args.selected_raw else "frozen-fold-timing.lock"
    with (root / "attempts" / name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.selected_raw:
            selected_raw(root)
        else:
            queue(root)
