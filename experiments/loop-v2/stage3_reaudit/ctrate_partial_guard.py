"""Measure the independent CT-RATE rows if the registered paired alignment finishes incomplete."""
from contextlib import ExitStack
import fcntl
import os
import subprocess
import time

from run_reaudit_queue import (CODE, DATA, GLOBAL_PAUSE, LOCKS, LOGS, PYTHON, ROOT, STATE, admissible,
                               atomic_json, cpu_gate, environment, file_sha, lease, read, smoke_passed, snapshot, utc)

STATUS=ROOT/"ctrate_partial_status.json"
RESULT=ROOT/"CTRATE_PARTIAL_MISSING_ALIGNED_PAIR.json"
FINAL={"failed","timed_out","blocked","skipped"}


def record(status, **values):
    current=read(STATUS) if STATUS.exists() else {}
    value={"status":status,**values}
    if any(current.get(k)!=v for k,v in value.items()):
        atomic_json(STATUS,{**value,"checked_utc":utc()})


def eligibility(q):
    jobs=q["jobs"]
    if jobs["align"]["status"]=="complete" or jobs["ct_eval"]["status"]=="complete":
        return "not_needed"
    if jobs["prepare_full"]["status"] in FINAL:
        return "full_cohort_unavailable"
    if jobs["align"]["status"] not in FINAL or jobs["ct_eval"]["status"]!="blocked":
        return "waiting_for_original_alignment"
    if jobs["prepare_full"]["status"]!="complete":
        return "waiting_for_full_cohort"
    phase=q["phase_windows"]["align"]
    if time.time()<phase["deadline_epoch"]:
        return "waiting_for_alignment_phase_to_close"
    if any(jobs[k]["status"]=="running" for k in ("gate","bench","align","ct_eval","heads","timing")):
        return "waiting_for_scheduled_gpu_job"
    if GLOBAL_PAUSE.exists():
        return "waiting_for_exclusive_timing"
    return "eligible"


def run(q):
    with ExitStack() as locks:
        lease(locks,LOCKS/"ct_eval.lock")
        lease(locks,DATA/"loop-v2/locks/global_gpu1.lock")
        if eligibility(read(STATE))!="eligible":
            return False
        admission=snapshot(1)
        if not admissible("ct_eval",admission):
            record("waiting_for_gpu1_admission")
            return False
        if not cpu_gate() or not smoke_passed():
            raise ValueError("Geometry or locked Official_CRM smoke did not pass")
        if read(ROOT/"ctrate_manifest.json")["n_volumes"]!=1564:
            raise ValueError("Full frozen cohort is missing")
        started=time.time()
        deadline=min(started+3000,q["hard_deadline_epoch"],
                     q["phase_windows"].get("ct_eval",{}).get("deadline_epoch",float("inf")))
        if deadline<=started:
            record("expired",reason="Original CT-RATE or campaign wall limit reached")
            return True
        entry=CODE/"ctrate_eval_partial.py"
        env={**os.environ,**environment(),"CUDA_VISIBLE_DEVICES":"1","REAUDIT_PHYSICAL_GPU":"1",
             "REAUDIT_STAGE":"ct_eval_partial","REAUDIT_DEADLINE_EPOCH":str(deadline)}
        record("running",entry_sha256=file_sha(entry),started_epoch=started,deadline_epoch=deadline,admission=admission)
        with (LOGS/"ct_eval_partial.log").open("a") as log:
            subprocess.run([str(PYTHON),"-B","-u",str(entry),"--partial-missing-aligned-pair"],
                           cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                           timeout=deadline-started,check=True)
        result=read(RESULT)
        if (result.get("execution_status")!="complete" or result.get("status")!="partial_missing_aligned_pair"
                or result.get("measured_rows")!=7 or result.get("matched_v3_inference") is not False):
            raise ValueError("Independent-row output is incomplete or mislabeled")
        record("complete",measured_rows=7,required_rows=11,started_epoch=started,ended_utc=utc(),
               wall_seconds=time.time()-started,entry_sha256=file_sha(entry),output_sha256=file_sha(RESULT),admission=admission)
        return True


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("Waiting supervisor must start with CUDA hidden")
    with (LOCKS/"ctrate_partial_supervisor.lock").open("a+b") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RESULT.is_file() and read(RESULT).get("execution_status")=="complete":
            return
        while True:
            q=read(STATE)
            if time.time()>=q["hard_deadline_epoch"]:
                record("expired",reason="Campaign hard limit reached")
                return
            why=eligibility(q)
            if why in {"not_needed","full_cohort_unavailable"}:
                record(why)
                return
            if why=="eligible":
                try:
                    if run(q):
                        return
                except BlockingIOError:
                    record("waiting_for_gpu1_lease")
            else:
                record(why)
            time.sleep(10)


if __name__=="__main__":
    try:
        main()
    except subprocess.TimeoutExpired as exc:
        record("timed_out",reason=str(exc))
        raise
    except Exception as exc:
        record("failed",reason=repr(exc))
        raise
