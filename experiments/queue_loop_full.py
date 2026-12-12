"""Finish the nine registered 150-epoch H1 trials, keeping CPU scoring off the GPU queue."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from experiments.baseline_summary import write_summary
from experiments.decide_loop import decide
from experiments.dispatch_loop import fold_dir
from experiments.loop_budget import h1_stop_record, require_h1_active, stage_budget
from experiments.schedule_baseline import ROOT, gpu_inventory
from experiments.score_loop import check_training


TRAINERS = ("COLIPRILoopTrainer", "COLIPRIUntiedTrainer", "COLIPRIShallowTrainer")
JOBS = [(seed, trainer) for seed in (17, 29, 43) for trainer in TRAINERS]
FIRST_WAVE = set(JOBS[:2])
CAP = 16200


def label(job):
    seed, trainer = job
    return f"{trainer}-s{seed}"


def trial_fold(root, job):
    seed, trainer = job
    relative = fold_dir(root, trainer).relative_to(root / "baseline-s17")
    return root / f"baseline-s{seed}" / relative


def held(path):
    if not path.exists():
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def checked_report(root, job, epochs=150):
    seed, trainer = job
    fold = trial_fold(root, job)
    path = fold / "fold0_report.json"
    run = json.loads(path.read_bytes())
    check_training(run, trainer, seed, epochs, fold)
    evaluation, cpu = run["evaluation"], run["cpu_scoring"]
    if (not evaluation["complete"] or evaluation["dice"]["cases"] != 98
            or Path(evaluation["file"]) != fold / "validation/dice.json"
            or Path(cpu["tumor_boundary_gap"]) != fold / "tumor_boundary_gap.json"
            or not all(p.is_file() for p in (Path(evaluation["file"]), Path(cpu["tumor_boundary_gap"]),
                                               fold / "checkpoint_final.safetensors"))):
        raise ValueError(f"Missing or mismatched final validation for {label(job)}: {path}")
    return str(path)


def require_full(root):
    require_h1_active(root)
    result = decide(root)
    if result["next"] != "H1_full":
        raise RuntimeError(f"Registered evidence selects {result['next']}; the H1 full queue is ineligible")
    return result["H1"]


def spawn(directory, phase, command, env):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{phase}.lock").open("a") as lock, (directory / f"{phase}.log").open("a") as log:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps([str(x) for x in command]), file=log, flush=True)
        return subprocess.Popen(["/usr/bin/time", "-q", "-f", "%e %x", "-o", directory / f"{phase}.elapsed", *command],
                                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                pass_fds=(lock.fileno(),), start_new_session=True)


def check_child(directory, phase):
    if held(directory / f"{phase}.lock"):
        return True
    elapsed = directory / f"{phase}.elapsed"
    if (directory / f"{phase}.lock").exists():
        fields = elapsed.read_text().split() if elapsed.is_file() else []
        status = fields[-1] if fields else "missing exit status"
        raise RuntimeError(f"{phase} exited ({status}) without its expected output: {directory / (phase + '.log')}")
    return False


class FullQueue:
    def __init__(self, root, *, jobs=JOBS, first_wave=FIRST_WAVE, state="full-queue", phase="full", cap=CAP):
        self.root = root
        self.jobs = jobs
        self.first_wave = first_wave
        self.phase = phase
        self.cap = cap
        self.epochs = 15 if phase == "pilot" else 150
        self.state = root / "attempts" / state
        self.children = []
        self.reports = {}

    def start(self, job, phase, command):
        env = {**os.environ, "PRIMUS_DATA_ROOT": str(self.root.parent)}
        if phase == "score":
            env["CUDA_VISIBLE_DEVICES"] = ""
        self.children.append(spawn(self.state / label(job), phase, command, env))
        print(f"Started {phase}: {label(job)} {' '.join(map(str, command))}", flush=True)

    def tick(self):
        self.children = [proc for proc in self.children if proc.poll() is None]
        budget = stage_budget(self.root, self.phase)
        available = budget["available_to_allocate_seconds"]
        busy = {r["gpu"] for r in budget["attempts"] if r["exit_status"] is None}
        pending = []
        unbooked = []
        attempts = {}
        for job in self.jobs:
            name = label(job)
            rows = [r for r in budget["attempts"] if r["attempt"].startswith(name + "-")]
            attempts[name] = [r["attempt"] for r in rows]
            directory = self.state / name
            fold = trial_fold(self.root, job)
            if not rows:
                if job in self.first_wave:
                    raise RuntimeError(f"Missing existing first-wave allocation for {name}")
                unbooked.append(job)
                if check_child(directory, "train"):
                    available -= self.cap
                    busy.add((directory / "gpu").read_text().strip())
                elif any(fold.glob("checkpoint_*")) or (fold / "fold0_report.json").exists():
                    raise RuntimeError(f"Existing training artifacts without an allocation for {name}: {fold}")
                else:
                    pending.append(job)
                continue

            row = rows[-1]
            attempt = self.root / "attempts" / self.phase / row["attempt"]
            if row["exit_status"] is None:
                age = time() - (attempt / "limit").stat().st_mtime
                if age > row["limit_seconds"] + 120:
                    raise RuntimeError(f"No GPU exit receipt after the hard limit: {attempt}")
                if age > 15 and not held(self.root / "attempts" / f"{row['gpu']}.lock"):
                    if not (attempt / "elapsed").is_file() or not (attempt / "elapsed").read_text().strip():
                        raise RuntimeError(f"GPU reservation released without an exit receipt: {attempt}")
                continue
            if row["exit_status"] != 0:
                raise RuntimeError(f"GPU attempt exited {row['exit_status']}: {row['log']}")
            if (fold / "fold0_report.json").is_file():
                if name not in self.reports:
                    if (fold / "fold0_report.json").stat().st_mtime_ns < (attempt / "elapsed").stat().st_mtime_ns:
                        raise RuntimeError(f"Report predates the latest completed GPU attempt: {fold}")
                    self.reports[name] = checked_report(self.root, job, self.epochs)
                    print(f"Accepted {name}: {self.reports[name]}", flush=True)
            elif job in self.first_wave:
                if not held(self.root / "attempts/first-followup.lock") and not held(fold):
                    raise RuntimeError(f"First-wave owner exited without its CPU report: {fold}")
            elif not check_child(directory, "score") and not held(fold):
                self.start(job, "score", [sys.executable, "-B", "-m", "experiments.score_loop", fold.parent,
                                          "--after-attempt", attempt])

        if len(self.reports) == len(self.jobs):
            write_summary({"reports": {label(job): checked_report(self.root, job, self.epochs) for job in self.jobs},
                           "attempts": attempts, "budget": budget}, self.state / "complete.json")
            return True
        if pending and available >= self.cap:
            # Start every arm of the current seed before admitting another seed to the ledger.
            earliest_seed = unbooked[0][0]
            ready = [job for job in pending if job[0] == earliest_seed]
            for gpu in sorted(gpu_inventory(), key=lambda g: g.index) if ready else ():
                if not gpu.idle() or gpu.uuid in busy or held(self.root / "attempts" / f"{gpu.uuid}.lock"):
                    continue
                job = ready.pop(0)
                directory = self.state / label(job)
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "gpu").write_text(gpu.uuid + "\n")
                seed, trainer = job
                self.start(job, "train", ["bash", "experiments/run_loop.sh", trainer, str(seed), gpu.uuid, str(self.cap)])
                available -= self.cap
                if not ready or available < self.cap:
                    break
        elif pending and not busy:
            raise RuntimeError(f"{self.phase} budget has {available} s available for a {self.cap} s allocation")
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Read the H1 decision and GPU ledger without launching work")
    mode.add_argument("--finish", action="store_true",
                      help="Wait for the current queue, finish outstanding jobs and publish the nine-run comparisons")
    args = parser.parse_args()
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve() / "loop"
    if args.status and (record := h1_stop_record(root)) is not None:
        print(json.dumps(record, indent=2))
        return
    decision = require_full(root)
    queue = FullQueue(root)
    if args.status:
        print(json.dumps({"H1": decision, "budget": stage_budget(root, "full"),
                          "folds": {label(job): str(trial_fold(root, job)) for job in JOBS}}, indent=2))
        return
    queue.state.mkdir(parents=True, exist_ok=True)
    with (queue.state / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if args.finish else fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f"H1_full: {decision}", flush=True)
        while True:
            require_h1_active(root)
            if queue.tick():
                break
            sleep(5)
        if args.finish:
            from experiments.loop_resources import h1_resources
            from experiments.summarize_loop import summarize

            outputs = ROOT / "experiments"
            audit = outputs / "loop-audit"
            scores = summarize("H1", root)
            resources = h1_resources(root)
            if scores["status"] != "complete" or resources["scored"] != len(JOBS):
                raise RuntimeError("Expected scored quality and resource records for all nine H1 runs")
            write_summary(scores, outputs / "loop-full-h1.json")
            write_summary(resources, audit / "full-resources.json")
            subprocess.run([sys.executable, "-B", audit / "untied_weights.py", "--output", audit / "untied-final.json"],
                           cwd=ROOT, check=True)
    print(queue.state / "complete.json", flush=True)


if __name__ == "__main__":
    main()
