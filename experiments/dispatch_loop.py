"""Dispatch the first registered follow-up wave as soon as both seed-17 pilots are scored."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from experiments.baseline_summary import write_summary
from experiments.compare_loop import comparison
from experiments.loop_budget import require_h1_active, stage_budget
from experiments.schedule_baseline import ROOT, gpu_inventory


BASELINE = "COLIPRIPilotBaseline"
SHARED = "COLIPRILoopPilotTrainer"
WAVES = {
    "full_compute_and_parameter_matched_controls": ("COLIPRILoopTrainer", "COLIPRIUntiedTrainer"),
    "same_initialization_untied_pilot": ("COLIPRIUntiedPilotTrainer",),
    "parameter_matched_shallow_pilot": ("COLIPRIShallowPilotTrainer",),
    "stop_H1": ("COLIPRIGatedPilotTrainer", "COLIPRIGatedUntiedPilotTrainer"),
}


def fold_dir(root, trainer):
    models = root / "baseline-s17/nnUNet_results/Dataset220_KiTS2023"
    return models / f"{trainer}__COLIPRIPlans__3d_fullres" / "fold_0"


def wait_for_scored_pilot(root, trainer):
    attempts = sorted((root / "attempts/pilot").glob(f"{trainer}-s17-*"))
    if len(attempts) != 1:
        raise ValueError(f"Expected one initial seed-17 attempt for {trainer}, found {attempts}")
    limit = attempts[0] / "limit"
    deadline = limit.stat().st_mtime + int(limit.read_text()) + 1800
    elapsed = attempts[0] / "elapsed"
    report = fold_dir(root, trainer) / "fold0_report.json"
    while time() < deadline:
        require_h1_active(root)
        fields = elapsed.read_text().split() if elapsed.exists() else []
        if fields:
            if len(fields) != 2 or int(fields[1]) != 0:
                raise ValueError(f"Pilot exited unsuccessfully: {attempts[0]}")
            if report.exists():
                return report
        sleep(5)
    raise TimeoutError(f"CPU score still missing: {report}")


def run_and_score(root, trainer, gpu, seconds):
    require_h1_active(root)
    subprocess.run(["bash", "experiments/run_loop.sh", trainer, "17", gpu, str(seconds)],
                   cwd=ROOT, check=True)
    model = fold_dir(root, trainer).parent
    require_h1_active(root)
    subprocess.run([sys.executable, "-B", "-m", "experiments.score_loop", model], cwd=ROOT, check=True)


def dispatch(root):
    require_h1_active(root)
    baseline = wait_for_scored_pilot(root, BASELINE)
    shared = wait_for_scored_pilot(root, SHARED)
    paired = comparison(shared, baseline, shared.with_name("tumor_boundary_gap.json"),
                        baseline.with_name("tumor_boundary_gap.json"))
    write_summary(paired, ROOT / "experiments/loop-pilot-s17.json")
    action = paired["registered_pilot_decision"]["next_action"]
    trainers = WAVES[action]
    print(json.dumps({"action": action, "trainers": trainers}), flush=True)
    phase = "full" if action == "full_compute_and_parameter_matched_controls" else "pilot"
    ledger = root / "attempts" / phase
    # The training launcher enforces the stage budget again under its allocation lock.
    seconds = 16200 if phase == "full" else 6300
    pending = []
    for trainer in trainers:
        if (fold_dir(root, trainer) / "fold0_report.json").is_file():
            continue
        if list(ledger.glob(f"{trainer}-s17-*")):
            raise RuntimeError(f"Existing unscored attempt for {trainer}; inspect its log and elapsed status")
        pending.append(trainer)
    if pending:
        available = stage_budget(root, phase)["available_to_allocate_seconds"]
        if seconds * len(pending) > available:
            raise RuntimeError(f"Wave needs {seconds * len(pending)} s, available {available} s")

    with ThreadPoolExecutor(max_workers=2) as pool:
        running = {}
        while pending:
            require_h1_active(root)
            for task in list(running):
                if task.done():
                    task.result()
                    del running[task]
            for gpu in sorted(gpu_inventory(), key=lambda item: item.index):
                if not gpu.idle() or gpu.uuid in running.values():
                    continue
                trainer = pending.pop(0)
                running[pool.submit(run_and_score, root, trainer, gpu.uuid, seconds)] = gpu.uuid
                print(f"Dispatched {trainer} on GPU {gpu.index} ({gpu.uuid})", flush=True)
                if not pending:
                    break
            if pending:
                sleep(5)
        for task in running:
            task.result()


if __name__ == "__main__":
    data = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve()
    loop = data / "loop"
    require_h1_active(loop)
    with (loop / "attempts/first-followup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dispatch(loop)
