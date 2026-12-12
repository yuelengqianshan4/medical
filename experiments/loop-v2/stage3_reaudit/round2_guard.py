"""Round 2 follow-through. GPU 1 only. Preserve historical evidence and use fresh serial leases."""
from contextlib import ExitStack
from datetime import datetime,timezone
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

from reaudit_runtime import (CODE, DATA, GLOBAL_PAUSE, ROOT, PYTHON, atomic_json, file_sha,
                              environment, setup_paths, utc)
from run_reaudit_queue import (admissible, lease, read, snapshot, stamp, suspend_io, terminate)

START=1797057404
A_END=START+25*60
HARD=START+55*60
DIR=ROOT/"round2"
OUT=ROOT/"stage1_v3"
STATE=DIR/"status.json"
CT=ROOT/"CTRATE_OFFICIAL_BENCHMARK.json"
BENCH=ROOT/"Wave3_150ep_L8L12_Exclusive_Bench.json"
LOCKS=ROOT/"locks"
FROZEN={
    "Wave3_150ep_SameCkpt_Bench.json":"13260421bfe81daf9360af4a19b222a243b9d65a1411fe966499facbccfa0944",
    "exclusive_timing.json":"cef40990efb3b0005c2d1fc404d51351d97546da9b4e337a561adb8811873531",
    "CTRATE_PARTIAL_MISSING_ALIGNED_PAIR.json":"247daa40a11abbfce2666511135ccd9de3347c8fb2b3392ed98a36e05834a5fd",
    "SplitHead_150ep_Diagnostic.json":"e18a1b247c3109a03f50c5bd107b6783ead57620a5572f68563281425a952ac9",
    "stage1_v3/incomplete_result_audit.json":"1b913493ff023a7fcaae5bf9c2b7213b5c2f9bf02e4362555d10a80418e270ad",
    "gate_fit_150ep.json":"5ebbe7c8b1bc8b991e57a5f279bf4a0638f8a28f17186f099904624719dd858e",
    "calibration_order_statistics.json":"0f9ef5183bc129fbe5401cf667dbdffaa8ba14aeaffcec8e097f944688f1a694",
    "queue_status.json":"d791cd67dbd56516f1d8033402b597c3efa04e3c6598882bf8dac563a90546ff",
    "stage1_v3/round1/StageI_v3_pair.json":"55c625a6d7837faddbd826a3ef5d463feebf533ca666a6c0da6fbd23c4eefd30",
}
def check_frozen():
    bad=[name for name,digest in FROZEN.items() if file_sha(ROOT/name)!=digest]
    if bad:
        raise ValueError(f"Historical artifacts changed: {bad}")


def publish(state,phase):
    state.update(phase=phase,checked_utc=utc(),elapsed_s=time.time()-START)
    atomic_json(STATE,state)


def run_child(kind,script,flags,deadline,state):
    cpu=(kind=="verify")
    timing=(kind=="bench")
    observations=[]
    receipt=dict(kind=kind,script=script,source_sha256=file_sha(CODE/script),started_utc=utc(),
                 deadline_epoch=deadline,status="running")
    proc=None
    try:
        with ExitStack() as locks:
            lease(locks,LOCKS/("round2_"+kind+".lock"))
            if not cpu:
                lease(locks,DATA/"loop-v2/locks/global_gpu1.lock")
                sample=snapshot(1)
                observations.append(sample)
                if not admissible("timing",sample):
                    raise RuntimeError(f"GPU 1 is not idle: {sample}")
            if timing:
                token=f"reaudit {os.getpid()} {stamp(os.getpid())} round2_l8l12"
                locks.enter_context(suspend_io(token))
                receipt["pause_token"]=token
                sample=snapshot(1)
                observations.append(sample)
                if not admissible("timing",sample):
                    raise RuntimeError("GPU 1 lost exclusivity before benchmark")
            env=dict(os.environ,**environment())
            env.update(CUDA_VISIBLE_DEVICES="" if cpu else "1", REAUDIT_PHYSICAL_GPU="" if cpu else "1",
                       REAUDIT_STAGE="timing" if timing else kind,REAUDIT_DEADLINE_EPOCH=str(deadline))
            if time.time()>=deadline:
                raise TimeoutError("Phase window closed before launch")
            with (DIR/(kind+".log")).open("a") as log:
                proc=subprocess.Popen([str(PYTHON),"-B","-u",str(CODE/script),*flags],cwd=ROOT,env=env,
                                      stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
                locks.callback(terminate,proc)
                receipt.update(pid=proc.pid,startstamp=stamp(proc.pid))
                state["running"]=dict(kind=kind,child_pid=proc.pid,started_utc=receipt["started_utc"],
                                      deadline_epoch=deadline)
                publish(state,kind)
                while proc.poll() is None:
                    if time.time()>=deadline:
                        raise TimeoutError(f"{kind} exceeded its authorized window")
                    if not cpu:
                        sample=snapshot(1,proc.pid)
                        observations.append(sample)
                        if timing and (sample["other_compute_pids"] or GLOBAL_PAUSE.read_text()!=token):
                            raise RuntimeError(f"Exclusive timing invalidated: {sample}")
                    time.sleep(.55 if timing else 1.0)
                receipt["returncode"]=proc.returncode
                if not cpu:
                    observations.append(snapshot(1,proc.pid))
                if proc.returncode:
                    raise RuntimeError(f"{kind} exited with code {proc.returncode}")
                if timing:
                    out=read(BENCH)
                    if (out["status"]!="complete" or out["cases_complete"]!=98 or out["total_physical_windows"]!=9949
                            or len(out["policies"])!=7 or out["study_tier"]!="diagnosed_post_saturation_followup_zero_retrain"
                            or out["new_compiled_graphs_during_timing"]!=0 or out["other_compute_pids"]
                            or out["hardware"].get("errors") or any(r["other_compute_pids"] for r in observations)):
                        raise ValueError("Exclusive seven-policy verification failed")
                    receipt.update(output_sha256=file_sha(BENCH),exclusive_hardware=True)
                elif cpu:
                    result=read(OUT/"result_audit.json")
                    if result["status"]!="complete" or result["source_receipt_sha256"]!=file_sha(ROOT/"StageI_v3_pair.json"):
                        raise ValueError("Final CPU verification not bound to current result")
                    receipt["output_sha256"]=file_sha(OUT/"result_audit.json")
                else:
                    result=read(CT)
                    if (result["status"]!="complete" or len(result["model_rows"])!=11
                            or result["paired_patient_bootstrap"]["B"]!=1000):
                        raise ValueError("CT-RATE matrix is incomplete")
                    receipt["output_sha256"]=file_sha(CT)
                receipt["status"]="complete"
    except BaseException:
        receipt.update(status="failed",error=traceback.format_exc())
        raise
    finally:
        terminate(proc)
        if observations:
            trace=DIR/(kind+"_telemetry.json")
            other=sorted({pid for s in observations for pid in s["other_compute_pids"]})
            atomic_json(trace,dict(other_compute_pids=other,samples=observations))
            receipt.update(sample_count=len(observations),other_compute_pids=other,telemetry_sha256=file_sha(trace))
            if timing:
                receipt["pause_released"]=not GLOBAL_PAUSE.exists()
                if other:
                    receipt.update(exclusive_hardware=False,speed_gate_status="NOT_CERTIFIED_NON_EXCLUSIVE")
        receipt.update(finished_utc=utc(),elapsed_s=time.time()-datetime.fromisoformat(receipt["started_utc"]).timestamp())
        state.pop("running",None)
        state["jobs"][kind]=receipt
        atomic_json(DIR/(kind+"_guard.json"),receipt)
        publish(state,kind+"_"+receipt["status"])


def wait_ready(state,phase,condition,deadline):
    publish(state,phase)
    while not condition():
        if time.time()>=deadline:
            raise TimeoutError(phase)
        time.sleep(1)


def main():
    setup_paths()
    with ExitStack() as locks:
        lease(locks,LOCKS/"round2.lock")
        if STATE.exists():
            raise RuntimeError("Preserving an existing Round 2 receipt")
        check_frozen()
        state=dict(start_epoch=START,part_a_deadline_epoch=A_END,hard_deadline_epoch=HARD,
                   pid=os.getpid(),jobs={},terminal=False,round1_sha256=FROZEN)
        def interrupted(*args):
            raise InterruptedError("Round 2 guard interrupted")
        signal.signal(signal.SIGTERM,interrupted)
        signal.signal(signal.SIGINT,interrupted)
        try:
            wait_ready(state,"resume",lambda:read(OUT/"resumption_receipt.json")["status"]!="running",A_END)
            resumed=read(OUT/"resumption_receipt.json")
            state["jobs"]["resume"]=resumed
            if resumed["status"]!="complete":
                raise RuntimeError("Resume failed")
            wait_ready(state,"await_verify",lambda:"resumption_receipt" in (CODE/"stage1_v3_verify.py").read_text(),A_END)
            run_child("verify","stage1_v3_verify.py",["--results"],A_END,state)
            wait_ready(state,"await_ct",lambda:(CODE/"ctrate_round2.py").is_file() and admissible("timing",snapshot(1)),A_END)
            run_child("ct_eval","ctrate_round2.py",[],A_END,state)
            state["part_a_completed_utc"]=utc()
            state["part_a_elapsed_s"]=time.time()-START
        except Exception:
            state["part_a_error"]=traceback.format_exc()
            publish(state,"part_a_error")
        try:
            wait_ready(state,"await_bench",lambda:(ROOT/"bench_150ep_l8l12_cpu.json").exists()
                       and (CODE/"bench_150ep_l8l12.py").exists() and not GLOBAL_PAUSE.exists()
                       and admissible("timing",snapshot(1)),HARD)
            cpu=read(ROOT/"bench_150ep_l8l12_cpu.json")
            if cpu["status"] not in ("passed","complete"):
                raise RuntimeError("L8/L12 CPU checks failed")
            check_frozen()
            end=min(HARD,time.time()+1800)
            state.update(part_b_deadline_epoch=end,bench_cpu_sha256=file_sha(ROOT/"bench_150ep_l8l12_cpu.json"))
            run_child("bench","bench_150ep_l8l12.py",[],end,state)
            check_frozen()
        except Exception:
            state["part_b_error"]=traceback.format_exc()
        state.update(terminal=True,finished_utc=utc())
        complete=all(state["jobs"].get(k,{}).get("status")=="complete" for k in ("resume","verify","ct_eval","bench"))
        publish(state,"complete" if complete else "incomplete")


if __name__=="__main__":
    main()

