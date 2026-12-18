"""Approved 1B/2A sequence. A completed, positive H1 is the sole entry to 1a."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from study_runtime import ROOT,OUT,S0,S1,FOLDS,DATA,load,put,disk,now,check_cpu
from qwen3_comfold.topology import ARMS
from study_score import PROFILE, SPLITS

R=OUT/"receipts"
ST=R/"STUDY_STATUS.json"
REPORTS={"stage0":S0,"stage1a":S1}


def status(phase,arm=None,pid=None,**extra):
    payload=dict(phase=phase,arm=arm,active_pid=pid,supervisor=os.getpid(),cuda_index=1,
                 completed=[k for k in ARMS if (S0/k/"complete.json").exists()],
                 converted=[k for k in ARMS[1:] if (S0/k/"conversion.json").exists()],
                 profiled=sorted(p.stem for p in (S0/"profile").glob("*.json") if p.stem!="tolerance"),
                 disk_free_gib=disk())
    if phase in ("score","endpoint","pilot"):
        folder=(S0 if phase=="score" else S1)/arm
        payload["finished_tasks"]=[p.stem for p in sorted((folder/"tasks").glob("*.json"))]
        payload["metrics"]={}
        for name in SPLITS:
            path=folder/(name+".json")
            if path.exists():
                record=load(path)
                payload["metrics"][name]={key:record[key] for key in ("ppl","kl","nll","tokens")}
        if phase=="pilot" and (folder/"updates.jsonl").exists():
            with (folder/"updates.jsonl").open() as f:
                row=next((json.loads(line) for line in reversed(f.readlines()) if line.endswith("\n")),None)
            if row:
                payload["last_update"]={k:row[k] for k in ("update","targets","loss","seconds","targets_s") if k in row}
    put(ST,**payload,**extra)


def active_process(pid):
    p=Path(f"/proc/{pid}/cmdline")
    return p.is_file() and bool(p.read_bytes())


def run(mode,arm):
    logfile=OUT/"logs"/f"{mode}-{arm}.log"
    print(now(),mode,arm,flush=True)
    time.sleep(4)
    with logfile.open("a") as log:
        worker=subprocess.Popen(["/bin/bash","src/one_gpu1.sh",mode,arm],cwd=ROOT,
                                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        while worker.poll() is None:
            status(mode,arm,worker.pid)
            try:
                worker.wait(timeout=60)
            except subprocess.TimeoutExpired:
                continue
    if worker.returncode:
        raise RuntimeError(f"{mode} {arm} exit {worker.returncode}, see {logfile}")
    print(now(),"finished",mode,arm,flush=True)


def require_conversion(arm):
    while not (S0/arm/"conversion.json").exists():
        if not active_process(int((OUT/"conversion.pid").read_text())):
            raise RuntimeError(f"conversion stopped before {arm}")
        status("converting",arm)
        time.sleep(30)
    report=load(S0/arm/"conversion.json")
    assert report["status"]=="passed" and len(report["audit"]["projections"])>=112
    assert (FOLDS/(arm+".pt")).exists()


def capture(phase,arm):
    record=load(REPORTS[phase]/arm/"complete.json")
    assert record["status"]=="passed" and record["arm"]==arm
    if phase=="stage0" and arm!="T0":
        conversion=load(S0/arm/"conversion.json")
        record["layout"]=conversion["ledger"]
        record["conversion_seconds"]=conversion["seconds"]
    record["measured_utc"]=record.pop("utc")
    put(R/(phase.upper()+"_"+arm+".json"),**record)


def stage0():
    # The separately started teacher process has the same lock and outputs as a resumed run.
    if (OUT/"teacher.pid").exists():
        pid=int((OUT/"teacher.pid").read_text())
        while active_process(pid) and not (S0/"T0/complete.json").exists():
            status("score","T0",pid)
            time.sleep(20)
    for arm in ARMS:
        if arm!="T0":
            require_conversion(arm)
        if not (S0/arm/"complete.json").exists():
            run("score",arm)
        capture("stage0",arm)
        if arm=="T0" and not (S0/"profile/T0.json").exists():
            run("profile","T0")
    for arm in PROFILE:
        implementations=[arm]+([arm+"-D0"] if arm in ("J-S","J-B") else [])
        if not all((S0/"profile"/(key+".json")).exists() for key in implementations):
            run("profile",arm)
        for key in implementations:
            p=load(S0/"profile"/(key+".json"))
            assert p["repetitions"]==30 and len(p["decode"])==2 and len(p["prefill"])==7
            assert p["dtype"]==p["timed_cache"]=="torch.float32"
            put(R/("PROFILE_"+key+".json"),**{k:v for k,v in p.items() if k!="utc"})
    return h1()


def h1():
    from qwen3_comfold import stats
    from qwen3_comfold.trainer import track_b_decision
    status("stage0_tests")
    assert load(S0/"conversion_progress.json")["status"]=="complete"
    expected=load(DATA/"summary.json")["base7"]
    rows={}
    for arm in ARMS:
        folder=S0/arm
        assert load(folder/"complete.json")["status"]=="passed"
        rows[arm]={s:load(folder/(s+".json")) for s in (*SPLITS,"base7")}
        b=rows[arm]["base7"]
        assert b["scope"]=="full" and {k:len(v["items"]) for k,v in b["tasks"].items()}==expected
        if arm!="T0":
            assert len(load(folder/"diagnostics.json")["fixed_windows"])==18
    family=stats.step0_family(rows)
    assert len(family)==18 and all(r["claimed"] for r in family)
    passed=stats.h1_joint_kl(family)
    track=track_b_decision(*(load(S0/arm/"selection.json")["kl"] for arm in ("B2","B3","B4")))
    ladder={}
    for split in ("c4","fineweb"):
        ladder[split]=[dict(candidate=a,reference=b,delta=rows[a][split]["kl"]-rows[b][split]["kl"])
                       for a,b in (("I-S","A-S-FP64"),("P-S","I-S"),("J-S","P-S"),
                                   ("P-B","I-B"),("J-B","P-B"))]
    interaction=stats.kl_interaction({a:rows[a]["c4"] for a in ("J-G","A-G","J-S","A-S")})
    report=dict(complete=True,passed=bool(passed),arms=len(ARMS),implementations=7,
                decision="Both J-G vs A-G and J-S vs A-S have negative reporting C4 KL deltas and Holm p < 0.01",
                tests=family,ladder=ladder,interaction=interaction,selection_only=track)
    put(S0/"H1.json",**report)
    put(R/"H1.json",**report)
    return passed


def stage1a():
    from qwen3_comfold import stats
    from qwen3_comfold.trainer import h2_decision
    assert load(S0/"H1.json")["passed"]
    for arm in ("A-G","J-G"):
        record=S1/arm/"train.json"
        if not record.exists():
            run("pilot",arm)
        training=load(record)
        assert training["targets"]==4194304 and training["update"]==256
        put(R/("PILOT_"+arm+".json"),targets=training["targets"],update=training["update"],
            measured_targets_s=training["post_warmup_20_targets_s"],memory=training["memory"],
            dev={n:{k:v[k] for k in ("kl","nll","ppl","tokens")} for n,v in training["dev"].items()})
    for arm in ("A-G","J-G"):
        if not (S1/arm/"complete.json").exists():
            run("endpoint",arm)
        capture("stage1a",arm)
    a,j=({int(k):v for k,v in load(S1/arm/"train.json")["dev"].items()} for arm in ("A-G","J-G"))
    metrics=stats.paired_distribution(j[256],a[256])
    decision=h2_decision(a,j,metrics["kl"]["ci95"])
    paired={key:stats.paired_distribution(load(S1/"J-G"/(key+".json")),load(S1/"A-G"/(key+".json")))
            for key in ("c4","wikitext2","fineweb")}
    paired["base7"]=stats.paired_accuracy(load(S1/"J-G/base7.json"),load(S1/"A-G/base7.json"))
    put(R/"H2.json",decision=decision,dev=metrics,paired=paired)
    status("stage1a_complete",pause=True,reason="2A owner review before controls or scale-up")


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    check_cpu()
    R.mkdir(exist_ok=True)
    with (OUT/"supervisor.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if stage0():
                stage1a()
            else:
                status("stage0_complete_h1_not_met",pause=True,reason="H1 gated Stage 1a off")
        except Exception as exc:
            last=load(ST) if ST.exists() else {}
            put(ST,phase="stopped",prior_phase=last.get("phase"),arm=last.get("arm"),
                error=str(exc),traceback=traceback.format_exc()[-1500:])
            raise


if __name__=="__main__":
    main()
