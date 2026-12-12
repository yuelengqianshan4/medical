"""Activate the registered shared-card allowance at a verified paired optimizer checkpoint."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

from run_reaudit_queue import (CODE, LOCKS, PYTHON, RECEIPTS, ROOT, STATE, atomic_json,
                               environment, file_sha, read, stamp, utc)

FIRST = "2c9bf78acd8c"
FOLDER = ROOT/"stage1_v3"
PERMIT = FOLDER/"shared_contention_budget.json"
HANDOFF = RECEIPTS/"alignment_checkpoint_handoff.json"


def prepare():
    q=read(STATE)
    job=q["jobs"]["align"]
    first=read(RECEIPTS/f"align-{FIRST}.json")
    if job["attempt"]!=FIRST or job["status"]!="running" or first["physical_device"]!=1:
        raise ValueError("Original alignment job is no longer running")
    result=read(ROOT/"StageI_v3_pair.json")
    rows={x["step"]:x for x in result["history"]}
    seconds=(rows[50]["wall_seconds"]-rows[25]["wall_seconds"])/25
    projected=rows[50]["wall_seconds"]+950*seconds+60
    other=first["admission"]["other_compute_pids"]
    nominal=q["phase_windows"]["align"]["deadline_epoch"]
    if not other or not 5400<projected<=7200 or nominal!=job["deadline_epoch"]:
        raise ValueError("The shared-card allowance does not apply")
    cert=dict(status="authorized_shared_contention",first_attempt=FIRST,other_compute_pids=other,
              phase_begin_epoch=nominal-5400,nominal_deadline_epoch=nominal,deadline_epoch=nominal+1800,
              observed_step=50,steady_seconds_per_update=seconds,projected_seconds=projected,
              wall_seconds_at_25=rows[25]["wall_seconds"],wall_seconds_at_50=rows[50]["wall_seconds"],
              training_entry_sha256=first["entry_sha256"],source_protocol_sha256=result["protocol_sha256"],
              contract="STAGE3_REAUDIT_DECISIVE_SPEC.md Step 3; 120 total minutes under shared-GPU contention",
              created_utc=utc())
    if cert["deadline_epoch"]>q["hard_deadline_epoch"]:
        raise ValueError("Extension would breach campaign clock")
    if PERMIT.exists():
        old=read(PERMIT)
        if any(v!=old.get(k) for k,v in cert.items() if k!="created_utc"):
            raise ValueError("Previously registered evidence differs")
    else:
        atomic_json(PERMIT,cert)


def confirm(pid, start, required, forbidden=()):
    if stamp(pid)!=start:
        raise RuntimeError("An owned process changed before handoff")
    argv=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    if not all(s.encode() in argv for s in required) or any(s.encode() in argv for s in forbidden):
        raise RuntimeError("Refusing to signal an unexpected command")


def switch():
    import torch
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("Checkpoint validation requires a CPU-only process")
    permit=read(PERMIT)
    cutoff=permit["deadline_epoch"]
    if not (CODE/"stage1_v3_shared_budget.py").is_file():
        raise RuntimeError("Shared-budget entry not deployed")
    if HANDOFF.is_file() and read(HANDOFF).get("status")=="complete":
        return
    path=FOLDER/"restart.pt"
    while time.time()<cutoff and not path.exists():
        time.sleep(.5)
    q=read(STATE)
    j=q["jobs"]["align"]
    if j.get("attempt")!=FIRST or j["status"]!="running":
        raise RuntimeError("First attempt changed before checkpoint handoff")
    ck=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    r=ck["report"]
    n=r["optimizer_step"]
    arms=("S2a_v3_aligned","StageI_v3")
    if (n<100 or n%100 or n>=1000 or ck["common"]["protocol_sha256"]!=permit["source_protocol_sha256"]
            or r["history"][-1]["crops_consumed"]!=16*n
            or any(not ck["optim"][a]["state"] or not ck["models"][a] for a in arms)
            or r["arms"][arms[0]]["teacher_targets_sha256"]!=r["arms"][arms[1]]["teacher_targets_sha256"]
            or r["arms"][arms[0]]["input_payload_sha256"]!=r["arms"][arms[1]]["input_payload_sha256"]):
        raise ValueError("Paired optimizer checkpoint is incomplete")
    event=dict(status="switching",original_attempt=FIRST,checkpoint_step=n,next_step=n+1,
               checkpoint_size_bytes=path.stat().st_size,checkpoint_sha256=file_sha(path),
               input_prefix_sha256=r["arms"][arms[0]]["input_payload_sha256"],
               teacher_prefix_sha256=r["arms"][arms[0]]["teacher_targets_sha256"],
               begin_epoch=permit["phase_begin_epoch"],deadline_epoch=cutoff,
               unaffected_cpu_worker=q["jobs"]["prepare_full"]["worker_pid"],started_utc=utc())
    del ck,r
    migrate(q,j,permit,event)


def migrate(q, j, permit, event):
    cutoff=permit["deadline_epoch"]
    old=q["scheduler_pid"]
    oldstamp=stamp(old)
    if oldstamp is None:
        raise RuntimeError("Scheduler unavailable")
    runner=str(CODE/"run_reaudit_queue.py")
    owned=[runner,"--worker","align","--attempt",FIRST]
    confirm(old,oldstamp,[runner],["--worker"])
    confirm(j["worker_pid"],j["worker_startstamp"],owned)
    first=read(RECEIPTS/f"align-{FIRST}.json")
    confirm(first["child_pid"],first["child_startstamp"],[str(CODE/"stage1_v3_pair.py")])
    atomic_json(HANDOFF,event)
    os.kill(old,signal.SIGTERM)
    try:
        for _ in range(100):
            if stamp(old)!=oldstamp:
                break
            time.sleep(.1)
        with (LOCKS/"scheduler.lock").open("a+b") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            q=read(STATE)
            if q["jobs"]["align"]["attempt"]!=FIRST:
                raise RuntimeError("Queue owner changed")
            window=q["phase_windows"]["align"]
            if window["deadline_epoch"]!=permit["nominal_deadline_epoch"]:
                raise RuntimeError("Unrecognized alignment phase deadline")
            window.update(nominal_deadline_epoch=window["deadline_epoch"],deadline_epoch=cutoff,
                          shared_contention_receipt_sha256=file_sha(PERMIT))
            atomic_json(STATE,q)
            requests=ROOT/"retry_requests.json"
            latest=read(requests) if requests.is_file() else {}
            latest["align"]=dict(failed_attempt=FIRST,reason=f"Resume both optimizers after step {event['checkpoint_step']} within the original R3 shared-card window")
            atomic_json(requests,latest)
            confirm(j["worker_pid"],j["worker_startstamp"],owned)
            os.kill(j["worker_pid"],signal.SIGTERM)
    finally:
        if stamp(old)!=oldstamp:
            subprocess.run(["screen","-dmS","stage3_reaudit",str(PYTHON),"-B","-u",runner,"--start",str(q["start_epoch"])],
                           cwd=ROOT,env={**os.environ,**environment(),"CUDA_VISIBLE_DEVICES":""},check=True)
    for _ in range(120):
        q=read(STATE)
        new=q["jobs"]["align"]
        if new.get("attempt")!=FIRST and new["status"]=="running" and new.get("deadline_epoch")==cutoff:
            receipt=RECEIPTS/f"align-{new['attempt']}.json"
            ev=read(receipt) if receipt.exists() else {}
            if ev.get("child_pid") and str(CODE/"stage1_v3_shared_budget.py") in ev["command"]:
                event.update(status="complete",new_attempt=new["attempt"],new_pid=ev["child_pid"],
                             new_scheduler_pid=q["scheduler_pid"],unaffected_cpu_worker_reconnected=
                             q["jobs"]["prepare_full"]["worker_pid"]==event["unaffected_cpu_worker"],utc=utc())
                atomic_json(HANDOFF,event)
                return
        time.sleep(1)
    raise RuntimeError("New alignment worker handoff not yet confirmed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--switch",action="store_true")
    opt=parser.parse_args()
    if opt.switch:
        switch()
    else:
        prepare()
