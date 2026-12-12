"""Hand A6000s GPU 1 from completed clean conversion to the two native waves.

Without --dispatch-by this is a read-only readiness check. The explicit Unix deadline
bounds the wait for admission and does not change either training wave's own budget.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import clean_seg as seg
from admission import permitted

HERE = Path(__file__).resolve().parent
CLEAN = Path("/data2/primus-baseline/loop-v2/com_loop_clean")
OUT = CLEAN.parent / "nnunet_stagec_clean"
REF = CLEAN.parent / "nnunet_stagec"
PYTHON = Path("/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python")
LOCK = CLEAN.parent / "locks/global_gpu1.lock"
GPU = seg.DEVICES["paired"][1]
ARMS = ("H_6x2_clean", "F_6x2_clean", "H_4x3_clean")
H6_SHA = "3abdda50419cfd3e3ed06748ae05c793b59c710ec44d60cdf3858cf88e6f233e"
FILES = ("campaign.json", "CTRATE_COM_LOOP_CLEAN_BENCHMARK.json", "clean_weights.json",
         "stage_b_clean_telemetry.json")
RECEIPT = OUT / "wait_paired.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def readiness():
    return {name: seg.read_json(CLEAN / name).get("status", "missing") for name in FILES}


def verify():
    campaign, ct, weights, training = [seg.read_json(CLEAN / name) for name in FILES]
    assert all(x["status"] == "complete" for x in (campaign, ct, weights, training))
    assert set(weights["arms"]) == set(ARMS)
    assert set(ct["model_rows"]) == {"Official_CRM", *ARMS} and ct["weights"] == weights
    assert weights["arms"][seg.H6]["sha256"] == H6_SHA
    assert weights["audit_sha256"] == digest(CLEAN / "split_disjointness_audit.json")
    assert weights["patients_sha256"] == digest(CLEAN / "clean_patients.json")
    audit = seg.read_json(CLEAN / "split_disjointness_audit.json")
    assert audit["status"] == "complete" and weights["b1_sha256"] == audit["cache_sha256"]
    assert training["completed"] == [name.removesuffix("_clean") for name in ARMS]
    for name in ARMS:
        item = weights["arms"][name]
        trained = training["arms"][name.removesuffix("_clean")]
        assert item["step"] == trained["endpoint_step"] == 500
        assert item["path"] == name + ".pt"
        assert item["sha256"] == trained["endpoint_sha256"] == digest(CLEAN / item["path"])
    return weights["arms"][seg.H4]["sha256"]


def idle():
    # Read only this bus, including compute contexts which are currently at 0% utilization.
    def query(kind, fields):
        return subprocess.check_output(["nvidia-smi", "-i", "00000000:B8:00.0",
                                        "--query-" + kind + "=" + fields, "--format=csv,noheader,nounits"],
                                       text=True, timeout=8).strip()

    row = query("gpu", "index,pci.bus_id,uuid,memory.used,memory.free,utilization.gpu,temperature.gpu")
    idx, bus, uuid, used, free, util, temp = map(str.strip, row.split(","))
    assert (idx, bus, uuid) == ("1", "00000000:B8:00.0", GPU), row
    pids = list(map(int, query("compute-apps", "pid").split()))
    info = dict(uuid=uuid, bus=bus, used_mib=int(used), free_mib=int(free), util=int(util),
                temperature=int(temp), compute_pids=pids, other_compute_pids=pids)
    ready = permitted(int(free),int(used),int(temp))
    return ready, info


def dispatch(until):
    with (OUT / "wait_paired.lock").open("a") as watcher:
        fcntl.flock(watcher, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (OUT / "campaign_clean.json").exists()
        state = dict(pid=os.getpid(), started=time.time(), dispatch_by=until,
                     code=seg.sources(), test_sha256=digest(HERE / "clean_seg_test.py"))

        def report(status, **kw):
            state.update(status=status, updated=time.time(), **kw)
            seg.save_json(RECEIPT, state)
            print(json.dumps({k: v for k, v in state.items() if k != "code"}), flush=True)

        def remaining():
            left = until - time.time()
            if left <= 0:
                raise TimeoutError("No admission before dispatch deadline")
            return left

        try:
            while True:
                remaining()
                checks = readiness()
                if all(value == "complete" for value in checks.values()):
                    break
                if checks != state.get("conversion") or time.time() - state.get("updated", 0) > 60:
                    report("waiting_for_conversion", conversion=checks)
                time.sleep(min(10, remaining()))

            report("verifying", conversion=checks)
            h4 = verify()
            manifest_sha = digest(CLEAN / "clean_weights.json")
            args = ["--root", str(CLEAN / "repo"), "--out", str(OUT), "--reference", str(REF),
                    "--mode", "paired", "--gpu", "1", "--uuid", GPU, "--min-free", "72000",
                    "--mem-fraction", "0.36", "--budget", "36000", "--sha6", H6_SHA, "--sha4", h4]
            report("cpu_checks", manifest_sha256=manifest_sha, sha6=H6_SHA, sha4=h4)
            cmd = [str(PYTHON), "-B", "-u"]
            log = OUT / "logs/cpu_checks.log"
            with log.open("w") as stream:
                subprocess.run([*cmd, str(HERE / "clean_seg_test.py"), "--models", *args], check=True,
                               timeout=min(300, remaining()), stdout=stream, stderr=subprocess.STDOUT)
            results = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"dataset":')]
            assert [(r["dataset"], r["arm"]) for r in results if r["status"] == "passed"] == [
                (dataset, arm) for dataset, arms in seg.WAVES["paired"].items() for arm in arms]
            report("waiting_for_lock", cpu_checks=results)
            consecutive = 0
            with LOCK.open("r") as lock:
                while True:
                    remaining()
                    assert not (OUT / "campaign_clean.json").exists()
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        consecutive = 0
                        time.sleep(min(3, remaining()))
                        continue
                    ready, info = idle()
                    consecutive = consecutive + 1 if ready else 0
                    if consecutive >= 3:
                        break
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    if ready or info != state.get("gpu") or time.time() - state["updated"] > 60:
                        report("waiting_for_memory", gpu=info, consecutive=consecutive)
                    time.sleep(min(3, remaining()))
                assert all(value == "complete" for value in readiness().values())
                assert digest(CLEAN / "clean_weights.json") == manifest_sha
                assert seg.sources() == state["code"] and digest(HERE / "clean_seg_test.py") == state["test_sha256"]
                remaining()
                report("dispatching", gpu=info, consecutive=consecutive)
            # clean_seg takes the same exclusive lock and repeats the hardware check before spawning.
            # The watchdog is replaced by the actual coordinator, preserving its PID and log.
            os.execv(str(PYTHON), [*cmd, str(HERE / "clean_seg.py"), *args])
        except BaseException as exc:
            report("blocked", error=repr(exc))
            raise


def main():
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dispatch-by", type=int, metavar="UNIX_TIME")
    until = cli.parse_args().dispatch_by
    assert HERE.parents[2] == CLEAN / "repo" and Path(sys.executable).samefile(PYTHON)
    if until is None:
        status = readiness()
        print(json.dumps(status))
        if all(v == "complete" for v in status.values()):
            print("Verified", verify())
        return
    assert until > time.time()
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void", HOME=str(OUT / "home"),
                      TMPDIR=str(OUT / "tmp"), TMP=str(OUT / "tmp"), TEMP=str(OUT / "tmp"),
                      XDG_CACHE_HOME=str(OUT / "cache"), PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    dispatch(until)


if __name__ == "__main__":
    main()
