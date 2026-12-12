"""Retry only the audited split-head child, under its existing absolute phase deadline."""
from collections import Counter
import ctypes
from datetime import datetime
import os
from pathlib import Path
import signal
import time

from run_reaudit_queue import CODE, PYTHON, RECEIPTS, ROOT, STATE, atomic_json, file_sha, read, stamp, utc

ATTEMPT="26e9efde0bd7"
OLD_ENTRY="c426577f2fd05bb8fc8575db30a176ebec09b7141e90449d94380e8850832e00"
OLD_METHOD="579a2488a5c20bb690cdb25498d150370b4229ca9ad678c6151248fa9d6ffd31"
RUN=ROOT/"split_head"


def main():
    import torch
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("The retry controller must be CPU-only")
    q=read(STATE)
    j=q["jobs"]["heads"]
    evidence=read(RECEIPTS/f"heads-{ATTEMPT}.json")
    phase=q["phase_windows"]["heads"]
    deadline=phase["deadline_epoch"]
    begin=datetime.fromisoformat(phase["begin_utc"]).timestamp()
    if (q["terminal"] or j.get("attempt")!=ATTEMPT or j["status"]!="running"
            or evidence["status"]!="running" or evidence["entry_sha256"]!=OLD_ENTRY
            or evidence["physical_device"]!=1 or abs(deadline-begin-85*60)>.01 or deadline!=j["deadline_epoch"]):
        raise ValueError("The original registered continuation attempt and its 85-minute window are required")
    script=CODE/"split_head_150ep_diag.py"
    cpu=read(RUN/"cpu_check.json")
    if (cpu.get("code_sha256")!=file_sha(script) or cpu["code_sha256"]==OLD_ENTRY
            or cpu.get("status")!="complete" or cpu["training_method_sha256"]==OLD_METHOD
            or not cpu.get("first_step_autocast_regression",{}).get("passed")
            or not cpu["paired_checkpoint_resume"]["both_adamw_states_bit_equal"]):
        raise ValueError("A separately verified corrected training entry is required")
    if time.time()>=deadline:
        raise TimeoutError("The original continuation budget has expired")
    directory=RUN/"recovery/first_step_autocast"/ATTEMPT
    directory.mkdir(parents=True,exist_ok=True)
    cursor=RUN/("continuation-"+OLD_METHOD[:16]+".resume.pt")
    archived=directory/"optimizer_checkpoint.pt"
    if not archived.exists():
        os.link(cursor,archived)
    saved=torch.load(archived,map_location="cpu",mmap=True,weights_only=True)
    n=saved["report"]["step"]
    if n%100 or n<100 or saved["identity"]["training_method_sha256"]!=OLD_METHOD:
        raise ValueError("Unexpected previous optimizer checkpoint")
    counts={a:Counter(int(x["step"].item()) for x in saved["optimizers"][a]["state"].values()) for a in ("shared","split")}
    if counts!={"shared":{n-1:112,n:74},"split":{n-1:116,n:74}}:
        raise ValueError("Checkpoint does not demonstrate the registered first-step gradient defect")
    del saved
    progress=read(RUN/"train.progress.json")
    if progress["training_identity"]["training_method_sha256"]!=OLD_METHOD:
        raise ValueError("The active job is no longer the affected run")
    atomic_json(directory/"progress.json",progress)
    pid=evidence["child_pid"]
    # The primus Python was built without the optional os.pidfd_open binding.
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.pidfd_open(pid,0)
    if fd<0:
        raise OSError(ctypes.get_errno(),"Could not pin the verified child process")
    try:
        command=[x.decode() for x in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if x]
        if (pid!=j.get("child_pid") or stamp(pid)!=evidence["child_startstamp"]
                or command!=[str(PYTHON),"-B","-u",str(script)] or command!=evidence["command"]
                or os.getpgid(pid)!=pid or j["worker_pid"]!=evidence["worker_pid"]
                or stamp(j["worker_pid"])!=j["worker_startstamp"]):
            raise ValueError("The owned split-head worker child identity changed")
        request=ROOT/"retry_requests.json"
        requests=read(request) if request.is_file() else {}
        requests["heads"]=dict(failed_attempt=ATTEMPT,reason="First minibatch omitted trainable gradients under autocast; restart both arms from frozen 150ep within original 85 minutes")
        atomic_json(request,requests)
        atomic_json(RUN/"first_step_gradient_recovery.json",dict(status="validated_retry_requested",
            source_attempt=ATTEMPT,old_training_entry_sha256=OLD_ENTRY,new_training_entry_sha256=cpu["code_sha256"],
            old_training_method_sha256=OLD_METHOD,new_training_method_sha256=cpu["training_method_sha256"],
            archived_optimizer_checkpoint=str(archived),archived_optimizer_sha256=file_sha(archived),checkpoint_step=n,
            adamw_step_counts={a:dict(c) for a,c in counts.items()},previous_progress_step=progress["step"],
            gpu_child_pid=pid,scheduler_pid=q["scheduler_pid"],absolute_phase_deadline=deadline,
            cpu_regression_sha256=file_sha(RUN/"cpu_check.json"),utc=utc()))
        if libc.pidfd_send_signal(fd,signal.SIGTERM,None,0)!=0:
            raise OSError(ctypes.get_errno(),"The verified child did not receive SIGTERM")
    finally:
        os.close(fd)


if __name__=="__main__":
    main()
