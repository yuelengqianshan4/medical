"""Run the preregistered single-card sequence, the independent CPU transfer, and pure timing."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

from reaudit_runtime import (CODE, DATA, GLOBAL_PAUSE, PYTHON, ROOT, atomic_json, environment,
                             file_sha, setup_paths, utc)

OPTIONS = {
    "smoke": ("ctrate_eval.py", ["--smoke-only"], "ctrate_smoke.json"),
    "prepare_full": ("ctrate_prepare.py", ["--full"], "ctrate_manifest.json"),
    "gate": ("gate_fit_150ep.py", [], "gate_fit_150ep.json"),
    "bench": ("bench_150ep.py", [], "Wave3_150ep_SameCkpt_Bench.json"),
    "align": ("stage1_v3_pair.py", [], "StageI_v3_pair.json"),
    "ct_eval": ("ctrate_eval.py", [], "CTRATE_OFFICIAL_BENCHMARK.json"),
    "heads": ("split_head_150ep_diag.py", [], "SplitHead_150ep_Diagnostic.json"),
    "timing": ("timing_replay_150ep.py", ["--timing-only"], "exclusive_timing.json"),
}
STATE = ROOT/"queue_status.json"
RECEIPTS = ROOT/"receipts"
LOGS = ROOT/"logs"
TELEMETRY = ROOT/"telemetry"
LOCKS = ROOT/"locks"
CONCLUDED = {"complete", "failed", "blocked", "skipped", "timed_out"}
TRACK_PIDS = {"bench", "timing", "heads"}
GPU_UUID = {0:"GPU-c85904f8-365c-2afc-1488-c700fed667f4", 1:"GPU-6ef3e516-41be-9607-5a42-2f987784592a"}


def read(path):
    return json.loads(Path(path).read_text())


def certify_replay(result):
    reference=read(ROOT/OPTIONS["bench"][2])
    protocol=reference["protocol"]
    cases=result["cases"]
    names=protocol["policies"]
    if (len(cases)!=98 or set(cases)!=set(protocol["order"]) or len(names)!=10
            or result["cases_complete"]!=98 or result["interleaved_policy_count"]!=10):
        raise ValueError("Incomplete set of frozen replay cases or policies")
    totals=[0,0,0]
    for case,entry in cases.items():
        original=read(ROOT/"step2_cases"/case/"case.json")
        if set(entry["policies"])!=set(names) or entry["policy_order"]!=original["policy_order"]:
            raise ValueError(f"Interleaved policies changed for {case}")
        for name,actual in entry["policies"].items():
            expected=original["policies"][name]
            route=actual["route_sha256"]==expected["route_sha256"]
            native=actual["native_prediction_sha256"]==expected["native_prediction_sha256"]
            for i,match in enumerate((route,native,route and native)):
                totals[i]+=int(match)
    fields=("route_hash_matches","native_prediction_hash_matches","route_and_native_prediction_hash_matches")
    if totals!=[result[k] for k in fields]:
        raise ValueError("Independent comparison of replay hashes disagrees with timing receipt")
    result["speed_gates"]=None
    if result["new_compiled_graphs_during_timing"]!=0:
        return "NOT_CERTIFIED_NEW_GRAPHS"
    if not result["internally_clean_timing"]:
        return "NOT_CERTIFIED_TELEMETRY"
    if totals!=[980,980,980]:
        return "NOT_CERTIFIED_OUTPUT_DRIFT"
    ratios=result["measured_speed_ratios"]
    result["speed_gates"]={"gpu_vs_S0_ge_1p50":ratios["gpu_vs_S0"]>=1.5,
                           "e2e_vs_S0_ge_1p40":ratios["e2e_vs_S0"]>=1.4,
                           "depth_increment_ge_1p10":ratios["skip_only_e2e_vs_three_tier"]>=1.1}
    return "CERTIFIED_THRESHOLDS_PASSED" if all(result["speed_gates"].values()) else "CERTIFIED_THRESHOLDS_NOT_MET"


def source_snapshot():
    """Store the exact entrypoints and helper sources once per digest for later reproduction."""
    index={}
    for path in sorted(CODE.glob("*.py")):
        payload=path.read_bytes()
        sha=hashlib.sha256(payload).hexdigest()
        artifact=ROOT/"sources"/(sha+".json")
        if not artifact.is_file():
            atomic_json(artifact,{"sha256":sha,"encoding":"utf-8","source":payload.decode("utf-8")})
        index[path.name]=sha
    return index


def stamp(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def smi(*args):
    return subprocess.check_output(["nvidia-smi",*args,"--format=csv,noheader,nounits"],
                                   text=True, timeout=5).strip().splitlines()


def snapshot(device, group=None):
    line, = smi("-i",str(device),"--query-gpu=index,uuid,memory.used,utilization.gpu")
    index, guid, used, util = [s.strip() for s in line.split(",")]
    if int(index) != device or guid != GPU_UUID[device]:
        raise RuntimeError(f"Physical GPU mapping changed: {line}")
    pids = sorted(int(row.strip()) for row in smi("-i", str(device),"--query-compute-apps=pid") if row.strip())
    ours = set()
    if group is not None:
        for pid in pids:
            try:
                if os.getpgid(pid) == group:
                    ours.add(pid)
            except ProcessLookupError:
                pass
    return dict(utc=utc(), physical_device=device, uuid=guid, used_mib=int(used), util=int(util),
                compute_pids=pids, other_compute_pids=sorted(set(pids)-ours))


def admissible(key, sample):
    if key == "timing":
        return sample["used_mib"] < 2000 and not sample["other_compute_pids"] and sample["util"] == 0
    return sample["physical_device"] == 1 and sample["used_mib"] <= 25000


def lease(stack, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    handle = stack.enter_context(path.open("a+b"))
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


@contextmanager
def suspend_io(token):
    with GLOBAL_PAUSE.open("x") as f:
        f.write(token)
    try:
        with ExitStack() as drain:
            for path in (LOCKS/"ct_eval.lock", LOCKS/"background_io.lock", ROOT/"ctrate_io.lock"):
                handle=drain.enter_context(path.open("a+b"))
                fcntl.flock(handle, fcntl.LOCK_EX)
            yield
    finally:
        if GLOBAL_PAUSE.exists() and GLOBAL_PAUSE.read_text() == token:
            GLOBAL_PAUSE.unlink()


def terminate(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def cpu_gate():
    p=ROOT/"unit_tests_reaudit.json"
    if not p.is_file():
        return False
    d=read(p)
    if d.get("status") not in ("passed","complete"):
        return False
    t=d["totals"]
    return (len(d["cases"])==194 and d["group_windows"]=={"gate_train":6172,"gate_calibration":2868,"validation":9949}
            and all(t[k]==0 for k in ("zero_owner","multi_owner","out_of_window_owner","uncovered_voxels"))
            and t["oracle_voxels"]>0 and d["geometry_sha256"]==file_sha(CODE/"voronoi_150ep.py")
            and d["unit_source_sha256"]==file_sha(CODE/"unit_tests_reaudit.py"))


def smoke_passed():
    p=ROOT/"ctrate_smoke.json"
    if not p.exists():
        return False
    d=read(p)
    return (d.get("status")=="complete" and d.get("passed") is True and d.get("n_volumes")==64
            and d.get("macro_auroc_16",0)>=.73 and d.get("axis_order")=="RAS")


def verify_head_cpu(deadline):
    script=CODE/"split_head_150ep_diag.py"
    evidence=ROOT/"split_head/cpu_check.json"
    with (LOCKS/"heads_cpu_check.lock").open("a+b") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX)
        current=read(evidence) if evidence.is_file() else {}
        sha=file_sha(script)
        if current.get("code_sha256")==sha and current.get("paired_checkpoint_resume",{}).get("both_adamw_states_bit_equal"):
            return
        time_left=min(300,deadline-time.time())
        if time_left<=0:
            raise TimeoutError("No time remains for the continuation CPU preflight")
        env={**os.environ,**environment(),"CUDA_VISIBLE_DEVICES":""}
        with (LOGS/"heads_cpu_preflight.log").open("a") as log:
            subprocess.run(["nice","-n","10",str(PYTHON),"-B","-u",str(script),"--cpu-check"],cwd=ROOT,env=env,
                           stdin=subprocess.DEVNULL,stdout=log,stderr=log,timeout=time_left,check=True)
        result=read(evidence)
        if result.get("status")!="complete" or result["code_sha256"]!=sha:
            raise RuntimeError("Continuation CPU receipt and source digest differ")


def post_bench_preflight():
    status=ROOT/"split_head/scheduled_cpu_check.json"
    atomic_json(status,dict(status="waiting_for_bench",pid=os.getpid(),started_utc=utc()))
    try:
        while True:
            state=read(STATE)
            deadline=state["hard_deadline_epoch"]
            if state["terminal"] or time.time()>=deadline:
                atomic_json(status,dict(status="skipped",reason="Campaign closed",utc=utc()))
                return
            if state["jobs"]["bench"]["status"] in CONCLUDED and not GLOBAL_PAUSE.exists():
                break
            time.sleep(25)
        verify_head_cpu(deadline)
        atomic_json(status,dict(status="complete",source_sha256=file_sha(CODE/"split_head_150ep_diag.py"),
                                cpu_receipt_sha256=file_sha(ROOT/"split_head/cpu_check.json"),utc=utc()))
    except Exception:
        atomic_json(status,dict(status="failed",error=traceback.format_exc(limit=8),utc=utc()))
        raise


def worker(key, device, attempt, deadline):
    target=RECEIPTS/f"{key}-{attempt}.json"
    trace_path=TELEMETRY/f"{key}-{attempt}.json"
    script, flags, output=OPTIONS[key]
    ev=dict(key=key,attempt=attempt,worker_pid=os.getpid(),started_utc=utc(),physical_device=device,
            entry_sha256=file_sha(CODE/script), output=output, status="running")
    child=None
    records=[]
    monitoring_error=None
    def interrupted(sig, frame):
        raise InterruptedError(f"Owned worker received {sig}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    atomic_json(target,ev)
    try:
        with ExitStack() as stack:
            lease(stack,LOCKS/f"{key}.lock")
            ev["source_files_sha256"]=source_snapshot()
            if ev["entry_sha256"]!=ev["source_files_sha256"][script]:
                raise RuntimeError("Entrypoint changed while recording its source")
            if key=="heads":
                verify_head_cpu(deadline)
            if device is not None:
                lease(stack,DATA/f"loop-v2/locks/global_gpu{device}.lock")
                sample=snapshot(device)
                if not admissible(key,sample):
                    ev.update(status="deferred", admission=sample)
                    return
                records.append(sample)
                ev["admission"]=sample
            pause=suspend_io(f"reaudit {os.getpid()} {stamp(os.getpid())} {attempt}") if key=="timing" else nullcontext()
            stack.enter_context(pause)
            with (LOGS/f"{key}-{attempt}.log").open("a") as log:
                env={**os.environ, **environment(), "CUDA_VISIBLE_DEVICES":"" if device is None else str(device),
                     "REAUDIT_PHYSICAL_GPU":"" if device is None else str(device), "REAUDIT_STAGE":key,
                     "REAUDIT_DEADLINE_EPOCH":str(deadline)}
                if device is not None:
                    sample=snapshot(device)
                    records.append(sample)
                    if not admissible(key,sample):
                        ev.update(status="deferred",admission=sample)
                        return
                entry=CODE/script
                extension=ROOT/"stage1_v3/shared_contention_budget.json"
                if key=="align" and extension.is_file():
                    permit=read(extension)
                    if (permit.get("status")!="authorized_shared_contention" or
                            abs(permit["deadline_epoch"]-deadline)>.01):
                        raise ValueError("Alignment retry does not match its original phase deadline")
                    entry=CODE/"stage1_v3_shared_budget.py"
                    ev.update(shared_contention_receipt_sha256=file_sha(extension),
                              budget_wrapper_sha256=ev["source_files_sha256"][entry.name])
                command=[str(PYTHON),"-B","-u",str(entry),*flags]
                child=subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                       env=env, start_new_session=True)
                stack.callback(terminate,child)
                ev.update(child_pid=child.pid,child_startstamp=stamp(child.pid),command=command)
                atomic_json(target,ev)
                while child.poll() is None:
                    if time.time()>=deadline:
                        raise TimeoutError("Registered phase or campaign wall limit reached")
                    if key in TRACK_PIDS:
                        try:
                            sample=snapshot(device,child.pid)
                            records.append(sample)
                            if key=="timing" and sample["other_compute_pids"]:
                                ev.update(status="deferred",reason="External compute PID detected in pure timing pass")
                                return
                        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as err:
                            monitoring_error=repr(err)
                            if key=="timing":
                                ev.update(status="deferred",reason="Incomplete pure timing telemetry")
                                return
                    time.sleep(.55 if key in TRACK_PIDS else 1.)
                ev["returncode"]=child.returncode
                if device is not None:
                    try:
                        records.append(snapshot(device,child.pid))
                    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as err:
                        monitoring_error=repr(err)
                p=ROOT/output
                if key=="smoke" and p.is_file() and not smoke_passed():
                    result=read(p)
                    if result.get("macro_auroc_16") is not None and result.get("n_volumes")==64:
                        ev.update(status="failed", reason="Official_CRM smoke did not satisfy the prespecified 16-class gate",
                                  scientific_gate_failed=True, output_sha256=file_sha(p))
                        return
                if key=="timing" and child.returncode:
                    error_path=ROOT/"exclusive_timing.error.json"
                    if error_path.is_file() and error_path.stat().st_mtime>=datetime.fromisoformat(ev["started_utc"]).timestamp():
                        diagnostic=read(error_path)
                        hw=diagnostic.get("hardware",{})
                        if hw.get("other_compute_pids") or hw.get("errors"):
                            ev.update(status="deferred",reason="Strict in-process monitor invalidated pure timing",
                                      in_process_telemetry=hw)
                            return
                if child.returncode or not p.is_file():
                    raise RuntimeError(f"Exit {child.returncode}, result exists={p.is_file()}; see {log.name}")
                result=read(p)
                if result.get("status")!="complete":
                    raise ValueError(f"Result {p} has status {result.get('status')}")
                if key=="smoke" and not smoke_passed():
                    raise ValueError("Incomplete or mismatched frozen smoke protocol")
                if key in {"bench","timing"}:
                    others=sorted({pid for s in records for pid in s["other_compute_pids"]})
                    exclusive=bool(records and not others and monitoring_error is None)
                    result.update(exclusive_hardware=exclusive, other_compute_pids=others,
                                  physical_gpu_uuid=GPU_UUID[device], pid_telemetry=str(trace_path))
                    internal=result.get("hardware",{})
                    if internal.get("other_compute_pids") or internal.get("errors"):
                        exclusive=False
                        result["other_compute_pids"]=sorted(set(others)|set(internal.get("other_compute_pids",[])))
                        result["exclusive_hardware"]=False
                    if not exclusive:
                        result["speed_gate_status"]="NOT_CERTIFIED_NON_EXCLUSIVE"
                    elif key=="timing":
                        result["speed_gate_status"]=certify_replay(result)
                    else:
                        result["speed_gate_status"]="AWAITING_MATCHED_PURE_TIMING"
                    if key=="timing" and not exclusive:
                        ev.update(status="deferred",reason="Timing exclusivity lost at post-run sample")
                        atomic_json(p,result)
                        return
                    atomic_json(p,result)
                ev.update(status="complete",output_sha256=file_sha(p))
    except BlockingIOError:
        ev.update(status="deferred",reason="A cooperating worker holds the lease")
    except FileExistsError as err:
        if key=="timing" and err.filename==str(GLOBAL_PAUSE):
            ev.update(status="deferred",reason="Another experiment owns PAUSE_IO")
        else:
            ev.update(status="failed",error=traceback.format_exc(limit=8))
    except TimeoutError as err:
        ev.update(status="timed_out",error=str(err))
    except BaseException:
        ev.update(status="failed",error=traceback.format_exc(limit=8))
    finally:
        terminate(child)
        if records:
            others=sorted({pid for s in records for pid in s["other_compute_pids"]})
            atomic_json(trace_path,dict(key=key,attempt=attempt,samples=records,
                    other_compute_pids=others,telemetry_error=monitoring_error, sample_count=len(records)))
            ev.update(pid_telemetry=str(trace_path), other_compute_pids=others, telemetry_error=monitoring_error)
        ev["finished_utc"]=utc()
        atomic_json(target,ev)


def refresh(state):
    for key,row in state["jobs"].items():
        if row["status"]!="running":
            continue
        path=RECEIPTS/f"{key}-{row['attempt']}.json"
        ev=read(path) if path.exists() else {}
        status=ev.get("status")
        if status in CONCLUDED:
            row.update(status=status, receipt=str(path), finished_utc=ev["finished_utc"])
            if ev.get("scientific_gate_failed"):
                row["scientific_gate_failed"]=True
            if status!="complete":
                row["error"]=ev.get("reason",ev.get("error",""))
        elif status=="deferred":
            row.update(status="pending", last_deferral=ev.get("reason","admission changed"), receipt=str(path))
        elif stamp(row["worker_pid"])!=row["worker_startstamp"]:
            row.update(status="failed",error="Owned worker exited without a terminal receipt")
        elif ev.get("child_pid"):
            row["child_pid"]=ev["child_pid"]
    if GLOBAL_PAUSE.exists():
        parts=GLOBAL_PAUSE.read_text().split()
        if len(parts)==4 and parts[0]=="reaudit" and stamp(int(parts[1]))!=parts[2]:
            # Recover only a marker whose owning process has demonstrably exited.
            if parts[3] in [r.get("attempt") for r in state["jobs"].values()]:
                GLOBAL_PAUSE.unlink(missing_ok=True)
    requests=ROOT/"retry_requests.json"
    if requests.exists():
        for key, req in read(requests).items():
            row=state["jobs"].get(key,{})
            if row.get("status") in {"timed_out","failed","blocked"} and row.get("attempt")==req.get("failed_attempt"):
                if row.get("scientific_gate_failed"):
                    continue
                row.update(status="pending", retry_reason=req["reason"], last_failed_attempt=row["attempt"])


def launch(state,key,device,deadline):
    script=CODE/OPTIONS[key][0]
    if not script.is_file() or time.time() >= deadline:
        return False
    if device is not None:
        if not admissible(key,snapshot(device)):
            return False
    attempt=uuid.uuid4().hex[:12]
    args=[str(PYTHON),"-B","-u",str(CODE/"run_reaudit_queue.py"),"--worker",key,
          "--device","cpu" if device is None else str(device),"--attempt",attempt,"--deadline",str(deadline)]
    with (LOGS/"workers.log").open("a") as log:
        p=subprocess.Popen(args,cwd=ROOT, env={**os.environ,"CUDA_VISIBLE_DEVICES":""},
                           stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    row=state["jobs"][key]
    row.update(status="running",attempt=attempt,worker_pid=p.pid,worker_startstamp=stamp(p.pid),
               device=device,deadline_epoch=deadline,started_utc=utc())
    atomic_json(STATE,state)
    return True


def conclude(state, reason):
    mandatory=("smoke","prepare_full","gate","bench","align","ct_eval")
    timing=state["jobs"]["timing"]
    watch=state.get("timing_admission",{})
    waited_for_empty=(timing["status"]=="pending" and reason=="480-minute hard limit reached"
                      and watch.get("checks",0)>0 and watch.get("eligible_observations",0)==0)
    for r in state["jobs"].values():
        if r["status"]=="pending":
            r.update(status="blocked",reason=reason)
    if waited_for_empty:
        timing.update(reason="No admissible empty physical GPU was observed before the hard limit",
                      speed_gate_status="NOT_CERTIFIED_NON_EXCLUSIVE")
    state.update(terminal=True,finished_utc=utc(),reason=reason,
                 status="complete" if all(state["jobs"][k]["status"]=="complete" for k in mandatory)
                 and state["jobs"]["heads"]["status"] in ("complete","skipped")
                 and (timing["status"]=="complete" or waited_for_empty) else "incomplete")
    artifacts={}
    for k,(_,_,out) in OPTIONS.items():
        path=ROOT/out
        if state["jobs"][k]["status"]=="complete" and path.is_file():
            artifacts[out]=file_sha(path)
    state["artifact_sha256"]=artifacts
    atomic_json(STATE,state)


def budget(state,key,minutes):
    windows=state["phase_windows"]
    group="step2" if key in ("gate","bench") else key
    if group not in windows:
        windows[group]=dict(begin_utc=utc(),deadline_epoch=time.time()+minutes*60)
    return min(state["hard_deadline_epoch"],windows[group]["deadline_epoch"])


def reopen_failed_timing(state):
    if not state.get("terminal") or state["jobs"]["timing"]["status"]!="failed":
        raise ValueError("Only a concluded technical timing failure may be reopened")
    if time.time()>=state["hard_deadline_epoch"] or state["hard_deadline_epoch"]!=state["start_epoch"]+480*60:
        raise ValueError("Original campaign clock must still be open")
    original=ROOT/OPTIONS["bench"][2]
    frozen=file_sha(original)
    if state["artifact_sha256"][original.name]!=frozen or read(original)["protocol"]["runner_sha256"]!=file_sha(CODE/"bench_150ep.py"):
        raise ValueError("Frozen reference changed")
    cpu=read(ROOT/"timing_replay_cpu.json")
    if (cpu["status"]!="complete" or not cpu["cpu_only"] or cpu["torch_imported"]
            or cpu["replay_script_sha256"]!=file_sha(CODE/OPTIONS["timing"][0])
            or cpu["frozen_runner_sha256"]!=file_sha(CODE/"bench_150ep.py")):
        raise ValueError("Current replay entry does not have its CPU verification")
    row=state["jobs"]["timing"]
    past=read(Path(row["receipt"]))
    error=read(ROOT/"exclusive_timing.error.json")
    if (past["status"]!="failed" or error["error"]!="Timing predictions or routes changed: case_00223 S0_Fixed_L16"
            or error["hardware"]["other_compute_pids"] or error["hardware"]["errors"]):
        raise ValueError("The previous failure is not the diagnosed native-output mismatch")
    audit=dict(prior_terminal_sha256=file_sha(STATE),prior_state=state.copy(),prior_error=error,
               prior_receipt_sha256=file_sha(Path(row["receipt"])),reference_sha256=frozen,
               replay_entry_sha256=file_sha(CODE/OPTIONS["timing"][0]),utc=utc())
    archive=RECEIPTS/("timing_recovery_prior_"+row["attempt"]+".json")
    if archive.exists():
        if read(archive)["prior_terminal_sha256"]!=audit["prior_terminal_sha256"]:
            raise RuntimeError("Timing recovery archive already exists with a different prior state")
    else:
        atomic_json(archive,audit)
    state["timing_recovery"]=dict(prior_terminal_sha256=audit["prior_terminal_sha256"],prior_receipt=str(archive),
                                  opened_utc=utc(),replay_entry_sha256=audit["replay_entry_sha256"])
    state["jobs"]["timing"]=dict(status="pending",last_failed_attempt=row["attempt"],
        retry_reason="Complete all 980 frozen outputs and quantify any native label or route drift")
    state.update(terminal=False,status="waiting_for_empty_card")
    for field in ("finished_utc","reason","artifact_sha256"):
        state.pop(field,None)
    atomic_json(STATE,state)


def scheduler(start,resume_timing=False):
    for directory in (LOCKS,RECEIPTS,TELEMETRY,LOGS):
        directory.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        lease(locks,LOCKS/"scheduler.lock")
        if STATE.exists():
            state=read(STATE)
            if resume_timing:
                reopen_failed_timing(state)
            if state.get("terminal"):
                return
        else:
            state=dict(started_utc=datetime.fromtimestamp(start,timezone.utc).isoformat(),start_epoch=start,
                        hard_deadline_epoch=start+480*60,target_minutes=430,terminal=False,
                        status="waiting_for_preflight",phase_windows={},jobs={k:{"status":"pending"} for k in OPTIONS})
        state["scheduler_pid"]=os.getpid()
        state["screen"]="stage3_reaudit"
        hard=state["hard_deadline_epoch"]
        while True:
            refresh(state)
            now=time.time()
            jobs=state["jobs"]
            state.update(checked_utc=utc(),elapsed_minutes=round((now-state["start_epoch"])/60,2))
            if now>=hard:
                if any(r["status"]=="running" for r in jobs.values()):
                    time.sleep(2)
                    continue
                conclude(state,"480-minute hard limit reached")
                return
            try:
                geom=cpu_gate()
                subset=ROOT/"ctrate_smoke_inputs.json"
                state["prerequisites"]={"geometry_194":geom, "smoke_inputs_present":subset.exists(),
                                        "official_smoke_pass":smoke_passed()}
                if not geom or not subset.exists():
                    state["status"]="waiting_for_cpu_preflight"
                elif not smoke_passed():
                    if jobs["smoke"]["status"]=="pending":
                        launch(state,"smoke",1,hard)
                    state["status"]="waiting_for_official_smoke"
                    if jobs["smoke"].get("scientific_gate_failed"):
                        conclude(state,"Prespecified Official_CRM smoke gate failed")
                        return
                elif jobs["smoke"]["status"]=="complete":
                    state["status"]="running"
                    if jobs["prepare_full"]["status"]=="pending":
                        launch(state,"prepare_full",None,hard)
                    for key,cap in (("gate",110),("bench",110),("align",90),("ct_eval",50),("heads",85),("timing",480)):
                        row=jobs[key]
                        if row["status"]=="complete" or row["status"] in ("blocked","skipped"):
                            continue
                        if row["status"]=="running":
                            break
                        # Independent later questions can still run after the operator has closed a failed job.
                        if row["status"] in ("failed","timed_out"):
                            window="step2" if key in ("gate","bench") else key
                            phase_end=state["phase_windows"].get(window,{}).get("deadline_epoch",hard)
                            if row["status"]=="timed_out" or now>=phase_end:
                                row["phase_closed"]=True
                                continue
                            state["status"]="awaiting_repair"
                            break
                        if key=="bench" and jobs["gate"]["status"]!="complete":
                            row.update(status="blocked",reason="Frozen gate unavailable")
                            continue
                        if key=="align":
                            required=("stage1_v3/crop_plan.json","stage1_v3/leakage.json",
                                      "stage1_v3/validation/manifest.json","stage1_v3/physical_hu.json",
                                      "stage1_v3/protocol_cpu.json")
                            if not all((ROOT/r).is_file() and read(ROOT/r).get("status")=="complete" for r in required):
                                state["status"]="waiting_for_alignment_preflight"
                                break
                        if key=="ct_eval":
                            if jobs["align"]["status"]!="complete" or jobs["prepare_full"]["status"] in CONCLUDED-{"complete"}:
                                row.update(status="blocked",reason="Missing full CT stream or matched physical-HU checkpoints")
                                continue
                            if jobs["prepare_full"]["status"]!="complete":
                                state["status"]="waiting_for_full_ct_cache"
                                break
                        if key=="heads" and now-state["start_epoch"]>=360*60:
                            row.update(status="skipped",reason="Step 4B launch cutoff at T=360 min")
                            continue
                        if key=="timing" and jobs["bench"]["status"]!="complete":
                            row.update(status="blocked",reason="Matching accuracy run unavailable")
                            continue
                        if not (CODE/OPTIONS[key][0]).is_file():
                            state["status"]="waiting_for_entrypoint_"+key
                            break
                        if key=="timing":
                            state["status"]="waiting_for_empty_card"
                            watch=state.setdefault("timing_admission",dict(checks=0,eligible_observations=0,
                                                                        first_checked_utc=utc(),last_samples={}))
                            watch["checks"]+=1
                            for dev in (1,0):
                                sample=snapshot(dev)
                                watch["last_samples"][str(dev)]=sample
                                if not admissible(key,sample):
                                    continue
                                watch["eligible_observations"]+=1
                                if launch(state,key,dev,hard):
                                    state["status"]="exclusive_timing"
                                    break
                        elif admissible(key,snapshot(1)):
                            deadline=budget(state,key,cap)
                            if deadline<=now:
                                row.update(status="timed_out",error="Phase budget exhausted before launch")
                            else:
                                launch(state,key,1,deadline)
                        break
                    if state["status"]!="awaiting_repair" and all(r["status"] in CONCLUDED for r in jobs.values()):
                        conclude(state,"Registered queue reached terminal states")
                        return
                else:
                    state["status"]="waiting_for_smoke_receipt"
                state.pop("scheduler_error",None)
            except (OSError,ValueError,KeyError,RuntimeError,subprocess.SubprocessError) as err:
                state["scheduler_error"]=repr(err)
            atomic_json(STATE,state)
            time.sleep(5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=OPTIONS)
    parser.add_argument("--device",choices=["cpu","0","1"])
    parser.add_argument("--attempt")
    parser.add_argument("--deadline",type=float)
    parser.add_argument("--start",type=float)
    parser.add_argument("--resume-timing",action="store_true")
    parser.add_argument("--post-bench-heads-check",action="store_true")
    args=parser.parse_args()
    setup_paths()
    if args.post_bench_heads_check:
        post_bench_preflight()
    elif args.worker:
        worker(args.worker,None if args.device=="cpu" else int(args.device),args.attempt,args.deadline)
    else:
        scheduler(args.start or time.time(),args.resume_timing)


if __name__=="__main__":
    main()
