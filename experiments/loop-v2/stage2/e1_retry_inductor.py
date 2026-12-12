"""Replay one of the two recorded Inductor failures into a separate attempt directory."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import e1_train as train

FAILURES = {
    "S1": ("train", "cee8ea2b4567430482e758cc1f420873"),
    "S1c": ("align", "bf7b38a1c4164f1bab3c5f033d69994f"),
}


def remaining(ledger, arm):
    phase, prior_id = FAILURES[arm]
    events = ledger["events"]
    if (ledger["arm"] != arm or ledger["arm_limit_seconds"] != train.MAX_WALL
            or len(events) != 1):
        raise ValueError(f"{arm} original ledger changed")
    event = events[0]
    if (event["id"], event["phase"], event["status"], event["error_type"]) != (
            prior_id, phase, "failed", "InductorError"):
        raise ValueError(f"{arm} original failure changed")
    elapsed = event["wall_seconds"]
    if not 0 < elapsed < train.MAX_WALL or elapsed != ledger["charged_seconds"]:
        raise ValueError(f"{arm} cannot establish remaining allowance")
    return train.MAX_WALL - elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=FAILURES)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    args = parser.parse_args()
    arm = args.arm
    phase, prior_id = FAILURES[arm]
    gpu = train._physical_gpu()
    active = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], text=True).strip()
    free_mib = int(subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
         "--format=csv,noheader,nounits"], text=True).strip())
    if active and not args.allow_shared_gpu:
        raise RuntimeError(f"GPU {gpu} has active compute processes: {active}")
    if free_mib < 35000:
        raise RuntimeError(f"GPU {gpu} free VRAM {free_mib} MiB < 35000 MiB safety floor")
    original = train.STAGE2_ROOT
    attempt = original.with_name("stage2-inductor-retry")
    # Share the production GPU locks and immutable sample stream across attempts.
    attempt.mkdir(exist_ok=True)
    for name in ("locks", "e1_sample_stream.json"):
        link, target = attempt / name, original / name
        if not target.exists():
            raise FileNotFoundError(target)
        try:
            link.symlink_to(target, target_is_directory=target.is_dir())
        except FileExistsError:
            if not link.is_symlink() or link.resolve(strict=True) != target.resolve():
                raise
    with (original / arm / "process.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = json.loads((original / arm / "budget.json").read_text())
        allowance = remaining(ledger, arm)
        log_dir = attempt / arm
        log_dir.mkdir(exist_ok=True)
        # Exclusive creation also protects the retry traceback on duplicate dispatch.
        with (log_dir / (phase + ".log")).open("x", buffering=1) as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            print(f"prior_event={prior_id} prior_seconds={ledger['charged_seconds']} "
                  f"remaining_seconds={allowance} requested_mix_order_reduction=False", flush=True)
            train.STAGE2_ROOT = attempt
            train.MAX_WALL = allowance
            train.environment()
            # The existing arm entry still owns the GPU lock, watchdog and one-shot ledger.
            sys.argv = [sys.argv[0], "--arm", arm]
            if phase == "align":
                import e1_align
                e1_align.main()
            else:
                train.main()


if __name__ == "__main__":
    main()
