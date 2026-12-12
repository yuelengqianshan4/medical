"""Admit one job per idle physical device and persist every launch and result on /data2."""
import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

from iter2_runtime import CODE, DATA, PYTHON, ROOT, atomic_json, file_sha, quiet_io, setup_paths, utc

STATE = ROOT / "queue_status.json"
LOCKS = ROOT / "locks"
RECEIPTS = ROOT / "jobs"
LOGS = ROOT / "logs"
TERMINAL = {"complete", "failed", "timed_out", "blocked"}
CLASSIFY = "classify_vlm_nodule3d"


@dataclass(frozen=True)
class Job:
    key: str
    args: tuple
    outputs: tuple
    needs: tuple = ()
    devices: tuple = (1, 0)
    cap: int | None = None


def jobs():
    work = [
        Job("e2_v2_train", ("train_iter2.py", "e2_v2_train"),
            ("E2_V2/train.json", "E2_V2/backbone_final.pt"), devices=(1,), cap=3600),
        Job("e2_v2_gate_fit", ("gate_fit_iter2.py", "--require-existing-cache"),
            ("E2_V2/gate_fit.json", "E2_V2/checkpoint_final.pt"), ("e2_v2_train",), (1, 0), 2400),
        Job("e2_v2_bench", ("bench_iter2.py",),
            ("E2_V2/eval.json", "E2_V2/oracle.json", "E2_V2/calibration.json"),
            ("e2_v2_gate_fit",), (1,), 5400)]
    for task, out in (("lung", "Lung_v2"), ("hepatic", "Hepatic")):
        work.append(Job(f"resample_{task}", ("organ_data.py", "--task", task),
                        (f"preprocess/{task}/complete.json",), devices=("cpu",)))
        for arm in ("S2a", "E2", "S0"):
            work.append(Job(f"{task}_{arm}", ("organ_train.py", "--task", task, "--arm", arm),
                            (f"{out}_{arm}.json",), (f"resample_{task}",)))
    for name in ("Frozen_S0_150ep", "Frozen_H1_150ep"):
        work.append(Job(f"wave3_{name}", ("wave3_eval.py", name), (f"Wave3/{name}_eval.json",)))
    work += [
        Job("wave3_e2_v2_75ep", ("train_iter2.py", "wave3_e2_v2_75ep"),
            ("Wave3/E2_V2_75ep_train.json", "Wave3/E2_V2_75ep.pt")),
        Job("wave3_e2_mid_eval", ("wave3_eval.py", "E2_V2_75ep"), ("Wave3/E2_V2_75ep_eval.json",),
            ("wave3_e2_v2_75ep",)),
        Job(CLASSIFY, ("classify_iter2.py",), ("Classification/vlm_and_nodule3d.json",),
            (), (1, 0), 1200),
        Job("wave3_e2_v2_150ep", ("train_iter2.py", "wave3_e2_v2_150ep"),
            ("Wave3/E2_V2_train.json", "Wave3/E2_V2_150ep.pt"), ("wave3_e2_mid_eval",)),
        Job("wave3_e2_final_eval", ("wave3_eval.py", "E2_V2_150ep"), ("Wave3/E2_V2_150ep_eval.json",),
            ("wave3_e2_v2_150ep",)),
        Job("wave3_s2a_150ep", ("train_iter2.py", "wave3_s2a_150ep"),
            ("Wave3/S2a_0.1A_train.json", "Wave3/S2a_0.1A_150ep.pt")),
        Job("wave3_s2a_eval", ("wave3_eval.py", "S2a_0.1A_150ep"), ("Wave3/S2a_0.1A_150ep_eval.json",),
            ("wave3_s2a_150ep",))]
    return {job.key: job for job in work}


JOBS = jobs()


def read(path):
    return json.loads(path.read_text())


def check_tests():
    test = read(ROOT / "unit_tests_iter2.json")
    actual = {p.name: file_sha(p) for p in sorted(CODE.glob("*.py"))}
    if (test["status"] != "passed" or len(test["tests"]) != 4 or
            not all(item["passed"] for item in test["tests"].values()) or
            test["code_sha256"] != actual):
        raise RuntimeError("The deployed source must match all four successful CPU tests")


def smi(fields):
    return subprocess.check_output(["nvidia-smi", fields, "--format=csv,noheader,nounits"],
                                   timeout=8, text=True).strip().splitlines()


def gpu_status():
    rows = {}
    for line in smi("--query-gpu=index,uuid,memory.used,utilization.gpu"):
        index, guid, used, util = [word.strip() for word in line.split(",")]
        rows[int(index)] = {"uuid": guid, "used_mib": int(used), "util": int(util), "compute_pids": []}
    by_uuid = {sample["uuid"]: sample for sample in rows.values()}
    for line in smi("--query-compute-apps=gpu_uuid,pid"):
        guid, pid = [word.strip() for word in line.split(",")]
        if guid in by_uuid:
            by_uuid[guid]["compute_pids"].append(int(pid))
    if sorted(rows) != [0, 1]:
        raise RuntimeError(f"Unexpected A6000s inventory {rows}")
    return rows


def idle(row):
    return row["used_mib"] < 2000 and row["util"] == 0 and not row["compute_pids"]


def admissible(row, key, device=None):
    if key == "e2_v2_bench" or (key == CLASSIFY and device == 0):
        return idle(row)
    return row["used_mib"] <= 25_000


def ready(job, device, states):
    if states[job.key]["status"] != "pending" or device not in job.devices:
        return False
    if any(states[dep]["status"] != "complete" for dep in job.needs):
        return False
    status = lambda k: states[k]["status"]
    if job.key == CLASSIFY and device == 1:
        return status("wave3_e2_mid_eval") == "complete"
    # Start both CPU pipelines as soon as the first backbone process owns its GPU.
    if device == "cpu":
        return status("e2_v2_train") != "pending"
    if job.key.startswith(("lung_", "hepatic_")) and status("e2_v2_bench") not in TERMINAL:
        return False
    if job.key.startswith("hepatic_") and any(
            row["status"] not in TERMINAL for key, row in states.items() if key.startswith("lung_")):
        return False
    if device == 1 and job.key != "e2_v2_train":
        # Keep the primary device available for the gate and exclusive benchmark.
        if job.key not in ("e2_v2_gate_fit", "e2_v2_bench") and status("e2_v2_bench") not in TERMINAL:
            return False
    if job.key.startswith("wave3_"):
        # All organ jobs must reach a terminal state before Wave 3 starts.
        if any(row["status"] not in TERMINAL for key, row in states.items()
               if key != CLASSIFY and not key.startswith("wave3_")):
            return False
    if job.key == "wave3_s2a_150ep" and device == 1:
        return status("wave3_e2_final_eval") in TERMINAL
    return True


def verified_outputs(job):
    for rel in job.outputs:
        path = ROOT / rel
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing expected output: {path}")
    # The primary JSON is published complete only after the matching checkpoint or evaluation.
    if read(ROOT / job.outputs[0]).get("status") != "complete":
        raise RuntimeError(f"Incomplete output: {job.outputs[0]}")
    if job.key == "e2_v2_bench":
        oracle = read(ROOT / "E2_V2/oracle.json")
        if oracle.get("status") != "complete" or len(oracle.get("cases", {})) != 2:
            raise RuntimeError("Missing native-grid two-case oracle observations")
        if len(list((ROOT / "E2_V2/eval_cases").glob("case_*.json"))) != 98:
            raise RuntimeError("Missing benchmark patient receipts")


def take_lock(stack, path, *, existing=False):
    handle = stack.enter_context(path.open("rb" if existing else "a+b"))
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle.fileno()


def stamp(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if stat[0] == "Z" else stat[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def stop_process_group(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run_worker(key, device, attempt):
    job = JOBS[key]
    path = RECEIPTS / f"{key}-{attempt}.json"
    started = time.monotonic()
    child = None
    event = {"job": key, "attempt": attempt, "worker_pid": os.getpid(), "physical_device": device,
             "started_utc": utc(), "cap_seconds": job.cap, "status": "running"}
    atomic_json(path, event)

    def terminate(sig, frame):
        raise InterruptedError(f"Worker received signal {sig}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, terminate)
    try:
        if device != "cpu":
            sample = gpu_status()[int(device)]
            event["admission"] = sample
            if not admissible(sample, job.key, int(device)):
                event.update(status="deferred", reason="GPU changed after dispatch", finished_utc=utc())
                atomic_json(path, event)
                return
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if device == "cpu" else str(device)
        with quiet_io(started + job.cap) if key == "e2_v2_bench" else nullcontext():
            cmd = [str(PYTHON), "-B", "-u", str(CODE / job.args[0]), *job.args[1:]]
            with (LOGS / f"{key}-{attempt}.log").open("a") as log:
                child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                event.update(child_pid=child.pid, command=cmd)
                atomic_json(path, event)
                remaining = max(.1, job.cap - (time.monotonic() - started)) if job.cap else None
                try:
                    code = child.wait(timeout=remaining)
                finally:
                    # Retain the I/O barrier and GPU lease until even timed-out work is gone.
                    stop_process_group(child)
                if code:
                    raise RuntimeError(f"Child exit code {code}; see {log.name}")
                verified_outputs(job)
        event.update(status="complete", outputs=job.outputs)
    except (subprocess.TimeoutExpired, TimeoutError):
        event.update(status="timed_out", error=f"{key} exceeded {job.cap}s")
    except BaseException:
        event.update(status="failed", error=traceback.format_exc(limit=8))
    finally:
        stop_process_group(child)
        event.update(finished_utc=utc(), active_seconds=time.monotonic() - started)
        atomic_json(path, event)


def dispatch(job, device, row):
    with ExitStack() as locks:
        try:
            fds = [take_lock(locks, LOCKS / f"{job.key}.lock")]
            if device != "cpu":
                fds.append(take_lock(locks, LOCKS / f"gpu{device}.lock"))
                legacy = DATA / f"loop-v2/locks/global_gpu{device}.lock"
                if legacy.exists():
                    fds.append(take_lock(locks, legacy, existing=True))
                if not admissible(gpu_status()[device], job.key, device):
                    return False
        except BlockingIOError:
            return False
        attempt = uuid.uuid4().hex[:12]
        log = str(LOGS / f"{job.key}-{attempt}.log")
        with (LOGS/"workers.log").open("a") as supervisor_log:
            proc = subprocess.Popen([str(PYTHON), "-B", "-u", str(CODE / "run_iter2_queue.py"),
                                     "--worker", job.key, "--device", str(device), "--attempt", attempt],
                                    cwd=ROOT, pass_fds=fds, start_new_session=True,
                                    stdout=supervisor_log, stderr=subprocess.STDOUT)
        row.update(status="running", device=device, attempt=attempt, pid=proc.pid, proc_start=stamp(proc.pid),
                   started_utc=utc(), log=log)
    return True


def refresh(states):
    for key, row in states.items():
        if row["status"] != "running":
            continue
        path = RECEIPTS / f"{key}-{row['attempt']}.json"
        event = read(path) if path.exists() else {}
        if event.get("status") == "deferred":
            states[key] = {"status": "pending", "last_deferral": event}
        elif event.get("status") in TERMINAL:
            row.update(status=event["status"], receipt=str(path), finished_utc=event["finished_utc"])
        elif (live := stamp(row["pid"])) is None or live != row["proc_start"]:
            row.update(status="failed", error="Worker exited without a terminal receipt")
        elif "child_pid" in event:
            row["child_pid"] = event["child_pid"]
    for key, row in states.items():
        if row["status"] == "pending":
            failed = [p for p in JOBS[key].needs if states[p]["status"] in TERMINAL - {"complete"}]
            if failed:
                row.update(status="blocked", failed_prerequisites=failed)


def scheduler():
    check_tests()
    for directory in (LOCKS, RECEIPTS, LOGS):
        directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        take_lock(stack, LOCKS / "scheduler.lock")
        report = read(STATE) if STATE.exists() else {"started_utc": utc(), "jobs": {k: {"status": "pending"} for k in JOBS}}
        states = report["jobs"]
        if set(states) != set(JOBS):
            raise RuntimeError("Persistent queue does not match this job plan")
        report.update(scheduler_pid=os.getpid(), screen="stage3_iter2")
        atomic_json(ROOT/"manifest.json", {k: vars(j) for k, j in JOBS.items()})
        while True:
            refresh(states)
            if all(row["status"] in TERMINAL for row in states.values()):
                report.update(status="complete" if all(r["status"] == "complete" for r in states.values()) else "finished_with_failures",
                              finished_utc=utc(), checked_utc=utc())
                atomic_json(STATE, report)
                return
            try:
                hardware = gpu_status()
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                report.update(status="waiting_for_gpu_telemetry", error=str(exc), checked_utc=utc())
                atomic_json(STATE, report)
                time.sleep(8)
                continue
            report.pop("error", None)
            report.update(status="running", gpu=hardware, checked_utc=utc())
            for device in (1, 0, "cpu"):
                if device != "cpu" and any(r["status"] == "running" and r["device"] == device for r in states.values()):
                    continue
                order = list(JOBS.values())
                # Take the short classification job first when the secondary card is idle.
                if device == 0 and states["wave3_e2_v2_75ep"]["status"] != "pending":
                    early = (CLASSIFY, "wave3_s2a_150ep")
                    order = [*(JOBS[k] for k in early), *(j for j in order if j.key not in early)]
                for job in order:
                    if device != "cpu" and not admissible(hardware[device], job.key, device):
                        continue
                    if ready(job, device, states) and dispatch(job, device, states[job.key]):
                        atomic_json(STATE, report)
                        if device != "cpu":
                            break
            atomic_json(STATE, report)
            time.sleep(6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=JOBS)
    parser.add_argument("--device", choices=("0", "1", "cpu"))
    parser.add_argument("--attempt")
    cli = parser.parse_args()
    setup_paths()
    if cli.worker:
        run_worker(cli.worker, cli.device, cli.attempt)
    else:
        scheduler()
