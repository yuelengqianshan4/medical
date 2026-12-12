"""Run one ≤120 s mirror diagnostic in the gap between pilot GPU release and CPU scoring."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep

from experiments.baseline_summary import write_summary
from experiments.dispatch_loop import fold_dir
from experiments.loop_budget import stage_budget
from experiments.queue_loop_full import held
from experiments.queue_middle import HERE, SHARED, UNTIED
from experiments.schedule_baseline import gpu_inventory


SECONDS = 120
RESULT = HERE / "loop-audit/middle-mirror.json"


def window_closed(root):
    return ((HERE / "loop-middle-pilot.json").is_file()
            or all((fold_dir(root, name) / "fold0_report.json").is_file() for name in (SHARED, UNTIED)))


def released_devices(attempts):
    rows = []
    for name in (SHARED, UNTIED):
        matches = [a for a in attempts if a["attempt"].startswith(f"{name}-s17-")]
        if not matches:
            return set()
        row = matches[-1]
        if row["exit_status"] not in (None, 0):
            raise RuntimeError(f"Middle pilot failed: {row['log']}")
        rows.append(row)
    return {r["gpu"] for r in rows if r["exit_status"] == 0}


def supervise(root, started):
    """Run inside the launcher's GPU lock and release even during a cold compilation."""
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES")
    attempts = stage_budget(root, "pilot")["attempts"]
    diagnostic = [a for a in attempts if a["attempt"].startswith("MiddleMirror-s17-")]
    if (len(diagnostic) != 1 or diagnostic[0]["gpu"] != uuid or diagnostic[0]["exit_status"] is not None
            or diagnostic[0]["limit_seconds"] != SECONDS or uuid not in released_devices(attempts)):
        raise RuntimeError("Expected one charged 120 s attempt on a released middle pilot GPU")
    info = {"status": "starting", "gpu_uuid": uuid, "allocation": diagnostic[0]["attempt"],
            "max_wall_seconds": SECONDS, "runs": [], "eligible_stream_counts_on_fixed_patches": []}
    write_summary(info, RESULT)
    if window_closed(root):
        write_summary(dict(info, status="window_closed"), RESULT)
        return
    # Reserve time for child termination and the outer launcher's 115 s timeout.
    deadline = started + SECONDS - 11
    command = [sys.executable, "-u", "-B", HERE / "middle_mirror.py", "--measure"]
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, terminate)
    proc = subprocess.Popen(command, start_new_session=True,
                            env={**os.environ, "PRIMUS_MIRROR_DEADLINE": str(deadline)})
    reason = None
    try:
        while proc.poll() is None:
            if window_closed(root):
                reason = "window_closed"
                break
            if monotonic() >= deadline:
                reason = "time_limit"
                break
            sleep(.25)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        signal.signal(signal.SIGTERM, previous_handler)
    data = json.loads(RESULT.read_bytes())
    data["supervised_wall_s"] = monotonic() - started
    if reason or proc.returncode:
        data.update(status=reason or "failed", eligible_stream_counts_on_fixed_patches=[], child_exit=proc.returncode)
    write_summary(data, RESULT)
    if not reason and proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)


def wait_for_gap(root):
    while True:
        budget = stage_budget(root, "pilot")
        if any(a["attempt"].startswith("MiddleMirror-s17-") for a in budget["attempts"]):
            return
        if window_closed(root):
            if not RESULT.is_file():
                write_summary({"status": "no_window", "runs": [], "eligible_stream_counts_on_fixed_patches": []}, RESULT)
            return
        released = released_devices(budget["attempts"])
        if (released and budget["available_to_allocate_seconds"] >= SECONDS
                and (fold_dir(root, SHARED) / "checkpoint_final.safetensors").is_file()):
            for gpu in gpu_inventory():
                if gpu.uuid not in released or not gpu.idle() or held(root / "attempts" / f"{gpu.uuid}.lock"):
                    continue
                run = subprocess.run(["bash", "experiments/run_loop.sh", "MiddleMirror", "17", gpu.uuid, str(SECONDS)],
                                     cwd=HERE.parent, capture_output=True, text=True)
                if run.returncode == 0:
                    return
                if not any(s in run.stderr for s in ("GPU is reserved:", "has active compute processes:",
                                                     "MiB free", "budget exhausted:")):
                    raise RuntimeError(f"Middle mirror launcher exited {run.returncode}: {run.stdout} {run.stderr}")
        sleep(2)


if __name__ == "__main__":
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve() / "loop"
    with (root / "attempts/middle-mirror.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        wait_for_gap(root)
