"""Detached zero-idle GPU 1 relay behind PID 444047 for EXP-Q17 (P-G and PO-G). No CUDA in this process."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from overnight_worker import DATA2, Q4, R, REQUEST, approved, requested
from study_runtime import FOLDS, LOCK, OUT, ROOT, S0, check_cpu, disk, load, now, put, smi

UPSTREAM_PID = 444047
ARMS = ("P-G", "PO-G")
ALL_FOUR = ("A-G", "P-G", "PO-G", "J-G")
STATUS = R / "Q17_STATUS.json"
HANDOFF = R / "GPU1_HANDOFF.json"
LOGS = OUT / "logs"


def pid_alive(pid):
    cmdline = Path(f"/proc/{pid}/cmdline")
    if not cmdline.is_file():
        return False
    try:
        return b"overnight_queue.py" in cmdline.read_bytes()
    except OSError:
        return False


def supervisor_lock_free():
    lock_path = OUT / "supervisor.lock"
    if not lock_path.exists():
        return True
    with lock_path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle, fcntl.LOCK_UN)
        return True


def gpu1_idle():
    with LOCK.open("r") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if smi("--query-compute-apps=pid"):
            return False
        used, util = map(int, smi("--query-gpu=memory.used,utilization.gpu").split(","))
        return used < 500 and util == 0


def progress(arm, action, pid=None, **kw):
    folder = OUT / "stage2" / arm if arm in ARMS else None
    if folder is not None and action == "train":
        trace = folder / "updates.jsonl"
        if trace.is_file():
            with trace.open() as f:
                last = next((json.loads(row) for row in reversed(f.readlines()) if row.endswith("\n")), None)
            if last:
                kw["last_update"] = {
                    k: last[k] for k in ("update", "targets", "loss", "lr", "grad_norm", "seconds", "targets_s")
                    if k in last
                }
                if last.get("memory"):
                    kw["memory"] = last["memory"][-1]
    if folder is not None and action in ("step0", "endpoint"):
        task_dir = (S0 / arm if action == "step0" else folder) / "tasks"
        if task_dir.is_dir():
            kw["finished_tasks"] = sorted(p.stem for p in task_dir.glob("*.json"))
    step0_done = [a for a in ARMS if (S0 / a / "complete.json").exists()]
    trained = [a for a in ARMS if (OUT / "stage2" / a / "train.json").exists()]
    completed = [a for a in ARMS if (OUT / "stage2" / a / "complete.json").exists()]
    put(
        STATUS,
        experiment="EXP-Q17",
        upstream_pid=UPSTREAM_PID,
        arm=arm,
        action=action,
        supervisor=os.getpid(),
        worker=pid,
        physical_gpu=1,
        step0_completed=step0_done,
        trained=trained,
        completed=completed,
        disk_free_gib=disk(),
        **kw,
    )


def make_room(arm, *, checkpoint=False):
    if not requested() and not checkpoint:
        return
    manual = REQUEST.exists()
    if manual:
        REQUEST.rename(OUT / "q4ct.accepted")
    until = time.time() + 480
    put(
        HANDOFF, phase="stage2_q17", arm=arm, released=True, until_unix=until, reason="q4ct",
        request="manual" if manual else "waiting_exclusive", checkpoint=checkpoint,
    )
    while time.time() < until:
        progress(arm, "q4ct_window", until_unix=until)
        if not manual and Q4.exists():
            try:
                if load(Q4).get("phase") in ("scoring_cpu", "complete"):
                    break
            except json.JSONDecodeError:
                pass
        time.sleep(10)
    put(HANDOFF, phase="stage2_q17", arm=arm, released=True, resume="exclusive admission required", window_ended=True)


def rotate_restart(arm):
    """Unlink 26 GiB restart.pt once complete.json passes and endpoint.pt exists."""
    folder = OUT / "stage2" / arm
    complete = folder / "complete.json"
    endpoint = folder / "endpoint.pt"
    restart = folder / "restart.pt"
    if not restart.is_file():
        return False
    if complete.is_file() and endpoint.is_file() and load(complete).get("status") == "passed":
        size_gib = restart.stat().st_size / (2**30)
        restart.unlink()
        print(now(), f"Rotated/unlinked {restart} ({size_gib:.2f} GiB); disk_free={disk()}", flush=True)
        return True
    return False


def run_step(arm, action):
    if action == "step0":
        folder = S0 / arm
        target = folder / "complete.json"
    elif action == "train":
        folder = OUT / "stage2" / arm
        target = folder / "train.json"
    else:
        folder = OUT / "stage2" / arm
        target = folder / "complete.json"
    log = LOGS / f"q17-{arm}-{action}.log"
    while not target.exists():
        make_room(arm)
        while not gpu1_idle() or requested():
            progress(arm, "waiting_gpu1")
            if requested():
                make_room(arm)
            else:
                time.sleep(10)
        print(now(), "EXP-Q17", arm, action, flush=True)
        with log.open("a") as stream:
            proc = subprocess.Popen(
                ["/bin/bash", "src/q17_gpu1_worker.sh", action, arm],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            )
            while proc.poll() is None:
                progress(arm, action, proc.pid)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        if proc.returncode == 75:
            if requested():
                make_room(arm, checkpoint=(OUT / "stage2" / arm / "restart.pt").is_file())
            else:
                time.sleep(12)
            continue
        if proc.returncode or not target.exists():
            raise RuntimeError(f"EXP-Q17 {arm} {action} exit {proc.returncode}: {log}")
        print(now(), "EXP-Q17 finished", arm, action, flush=True)


def acknowledge(arm, action):
    if action == "step0":
        data = load(S0 / arm / "complete.json")
        conv = load(S0 / arm / "conversion.json")
        assert data["status"] == "passed" and data["arm"] == arm
        assert len(data["summary"]["base7"]["tasks"]) == 7
        data["measured_utc"] = data.pop("utc")
        put(R / f"STAGE0_{arm}.json", **data, layout=conv["ledger"], conversion_seconds=conv["seconds"])
    elif action == "train":
        folder = OUT / "stage2" / arm
        data = load(folder / "train.json")
        assert data["update"] == 2048 and data["targets"] == 33554432
        assert (folder / "endpoint.pt").is_file()
        assert data["config"]["arm"] == arm and data["config"]["placement"] == "A6000s"
        dev = {n: {k: v[k] for k in ("kl", "nll", "ppl", "tokens")} for n, v in data["dev"].items()}
        put(
            R / f"STAGE2_TRAIN_{arm}.json",
            arm=arm, update=2048, targets=data["targets"],
            measured_targets_s=data["post_warmup_20_targets_s"], dev=dev, memory=data["memory"],
            stream=data["config"]["stream_id"], microbatch=data["config"]["batch_size"],
            seed=data["config"]["seed"], start="original_fold",
        )
    else:
        folder = OUT / "stage2" / arm
        data = load(folder / "complete.json")
        assert data["status"] == "passed" and data["arm"] == arm
        assert len(data["summary"]["base7"]["tasks"]) == 7
        data["measured_utc"] = data.pop("utc")
        put(R / f"STAGE2_{arm}.json", **data)


def paired_4arm():
    from qwen3_comfold.stats import paired_accuracy, paired_distribution

    pairs = (
        ("J-G", "P-G"),
        ("PO-G", "P-G"),
        ("J-G", "PO-G"),
        ("J-G", "A-G"),
        ("P-G", "A-G"),
        ("PO-G", "A-G"),
    )

    def compare_stage(stage_dir):
        def read(arm, record):
            return load(OUT / stage_dir / arm / f"{record}.json")

        records = {}
        for a, b in pairs:
            res = {k: paired_distribution(read(a, k), read(b, k), seed=17, draws=10_000)
                   for k in ("dev", "c4", "wikitext2", "fineweb")}
            res["base7"] = paired_accuracy(read(a, "base7"), read(b, "base7"), seed=17, draws=10_000)
            records[f"{a}_vs_{b}"] = res
        return records

    arms_summary = {
        arm: dict(
            stage0=load(S0 / arm / "complete.json")["summary"],
            stage2=load(OUT / "stage2" / arm / "complete.json")["summary"],
        )
        for arm in ALL_FOUR
    }
    put(
        R / "STAGE2_4ARM_PYTHAGOREAN_PAIRED.json",
        experiment="EXP-Q17",
        arms=list(ALL_FOUR),
        draws=10_000,
        seed=17,
        comparisons=compare_stage("stage2"),
        stage0_comparisons=compare_stage("stage0"),
        arms_summary=arms_summary,
        disk_free_gib=disk(),
    )


def run_relay():
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
    check_cpu()
    approved()
    for arm in ARMS:
        assert (FOLDS / f"{arm}.pt").is_file(), f"Missing fold {arm}.pt"
    assert load(R / "Q17_UNIT_GATES.json")["status"] == "passed"
    x = load(R / "STAGE2_DATA.json")
    assert x["state"] == "passed" and x["targets"] == 33554432
    assert x["verification"]["residual_matches"] == 0 and x["verification"]["stage1_prefix_windows"] == 4096
    assert x["stream"] == DATA2.name + "/" + load(DATA2 / "summary.json")["utc"]

    # Wait cleanly for PID 444047 (overnight_queue.py) to exit and release GPU 1
    while pid_alive(UPSTREAM_PID) or not supervisor_lock_free():
        progress("P-G", "waiting_pid_444047")
        time.sleep(20)

    # Confirm upstream Stage 2 A-G & J-G sealed cleanly, then free their completed restart.pt snapshots
    for upstream_arm in ("A-G", "J-G"):
        comp = OUT / "stage2" / upstream_arm / "complete.json"
        if not comp.is_file() or load(comp).get("status") != "passed":
            raise RuntimeError(f"Upstream Stage 2 {upstream_arm} did not complete cleanly: {comp}")
        rotate_restart(upstream_arm)

    for arm in ARMS:
        for action in ("step0", "train", "endpoint"):
            run_step(arm, action)
            acknowledge(arm, action)
        rotate_restart(arm)

    progress("PO-G", "paired_4arm")
    paired_4arm()
    progress("PO-G", "complete", pause=True)
    print(now(), "EXP-Q17 RELAY COMPLETE", flush=True)


if __name__ == "__main__":
    with (OUT / "q17_relay.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run_relay()
        except Exception as exc:
            last = load(STATUS) if STATUS.exists() else {}
            put(
                STATUS,
                experiment="EXP-Q17",
                upstream_pid=UPSTREAM_PID,
                arm=last.get("arm"),
                action="stopped",
                error=str(exc),
                traceback=traceback.format_exc()[-1600:],
            )
            raise
