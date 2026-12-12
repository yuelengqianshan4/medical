"""Hand off only our own run between arms if co-tenancy exhausts the old estimate."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import statistics
import time

from wait_conversion import OUT, HERE, read, write, sha, LOCK

TELEMETRY = OUT / "stage_b_train_telemetry.json"
CLOCK = OUT / "stage_b_recovery_clock.json"
H6 = "3abdda50419cfd3e3ed06748ae05c793b59c710ec44d60cdf3858cf88e6f233e"


def estimate(data):
    times = [v["incl_health_s_per_step"] for v in data["arms"]["F_6x2"]["intervals"] if v["step"] > 100]
    # 500 H4 updates plus three 1,564-volume CT forward passes and bootstrap scoring.
    return int(max(1.0, statistics.median(times)) * 500 * 1.2 + 1800)


def finished_control(data):
    if data["completed"] != ["H_6x2","F_6x2"] or data["current_arm"] != "H_4x3":
        return False
    if data["current_step"] != 0 or data["arms"].get("H_4x3",{}).get("intervals"):
        return False
    for k in data["completed"]:
        row = data["arms"][k]
        assert row["status"] == "complete" and row["endpoint_step"] == 500
        assert len(row["intervals"]) == 20 and sha(OUT/(k+".pt")) == row["endpoint_sha256"]
    assert data["arms"]["H_6x2"]["endpoint_sha256"] == H6
    return True


def owned(pid, watcher):
    row = read(OUT / "campaign.json")
    assert row["pid"] == pid and row["stage"] == "Clean_recovery" and row["status"] == "running"
    assert row["memory_fraction"] == .72 and pid not in row["other_compute_pids"]
    assert read(CLOCK)["pid"] == watcher and read(CLOCK)["status"]=="running"
    proc = Path("/proc") / str(pid)
    assert proc.stat().st_uid == os.getuid()
    assert (proc/"cwd").resolve() == HERE/"conversion"
    cmd = (proc/"cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    assert cmd[-1].decode() == str(HERE/"recover_clean.py")
    parent = Path("/proc") / (proc/"stat").read_text().split()[3]
    assert (parent/"comm").read_text().strip()=="timeout"
    assert int((parent/"stat").read_text().split()[3])==watcher


def handoff(pid, watcher):
    while True:
        row = read(OUT / "campaign.json")
        if row["pid"] != pid or row["status"] != "running":
            print("Not running. No handoff.",row.get("error"),flush=True)
            return
        data=read(TELEMETRY)
        if data["current_arm"] != "F_6x2":
            break
        time.sleep(1)
    if not finished_control(data) or row["deadline"]-time.time() > estimate(data):
        print("No handoff required",flush=True)
        return
    # Do not interrupt a measured training interval. The next arm has no recorded step.
    owned(pid, watcher)
    assert not (OUT/"H_4x3.pt").exists()
    assert read(TELEMETRY)["current_step"] == 0
    print("F6 fully saved, restarting the H4 preflight on a separate clock",flush=True)
    os.kill(pid, signal.SIGTERM)
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        old=read(CLOCK)
        assert old["pid"] == watcher and old["status"] == "stopped"
        data=read(TELEMETRY)
        assert finished_control(data)
        write("stage_b_pre_h4_clock.json",old)
        write("stage_b_pre_h4_telemetry.json",data)
        data.update(status="between_arms",next_arm="H_4x3")
        write(TELEMETRY.name,data)
        old.update(status="waiting",remaining_active_s=9000, shared_h4_ct_cap_s=9000,
                   prior_limit_s=old.pop("limit_s"),prior_remaining_s=old["remaining_active_s"],
                   reason="shared GPU1: full F6 endpoint verified; new clock for H4 and CT only")
        write(CLOCK.name,old)
    os.execv(os.sys.executable, [os.sys.executable,"-Bu",str(HERE/"wait_conversion.py")])


if __name__=="__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU watcher required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",type=int,required=True)
    parser.add_argument("--watcher",type=int,required=True)
    args=parser.parse_args()
    handoff(args.worker,args.watcher)
