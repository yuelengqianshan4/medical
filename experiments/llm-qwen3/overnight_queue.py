"""Exclusive, restartable 1b / Track B / Stage 2 queue. No CUDA in this process."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from overnight_worker import R, Q4, REQUEST, DATA2, requested, approved
from study_runtime import OUT, ROOT, FOLDS, LOCK, load, put, disk, now, smi, check_cpu

PHASES = {"stage1b": ("A-S","J-S","I-B","P-B","J-B","J-BG","B2","B3"),
          "stage2": ("A-G","J-G")}
STATUS = R / "OVERNIGHT_STATUS.json"
HANDOFF = R / "GPU1_HANDOFF.json"
LOGS = OUT / "logs"


def progress(phase, arm, action, pid=None, **kw):
    folder = OUT / phase / arm
    trace = folder / "updates.jsonl"
    if trace.is_file():
        with trace.open() as f:
            last = next((json.loads(row) for row in reversed(f.readlines()) if row.endswith("\n")),None)
        if last:
            kw["last_update"] = {k:last[k] for k in ("update","targets","loss","lr","grad_norm","seconds","targets_s") if k in last}
            if last.get("memory"):
                kw["memory"] = last["memory"][-1]
    if action=="endpoint":
        kw["finished_tasks"] = sorted(p.stem for p in (folder/"tasks").glob("*.json"))
    done = {stage:[a for a in arms if (OUT/stage/a/"complete.json").exists()] for stage,arms in PHASES.items()}
    trained = {stage:[a for a in arms if (OUT/stage/a/"train.json").exists()] for stage,arms in PHASES.items()}
    put(STATUS, phase=phase, arm=arm, action=action, supervisor=os.getpid(), worker=pid,
        physical_gpu=1, trained=trained, completed=done, disk_free_gib=disk(), **kw)


def idle():
    with LOCK.open("r") as lease:
        try:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if smi("--query-compute-apps=pid"):
            return False
        used, util = map(int, smi("--query-gpu=memory.used,utilization.gpu").split(","))
        return used<500 and util==0


def make_room(phase, arm, *, checkpoint=False):
    if not requested() and not checkpoint:
        return
    manual = REQUEST.exists()
    if manual:
        REQUEST.rename(OUT / "q4ct.accepted")
    until = time.time() + 480
    put(HANDOFF, phase=phase,arm=arm, released=True, until_unix=until, reason="q4ct",
        request="manual" if manual else "waiting_exclusive",checkpoint=checkpoint)
    while time.time() < until:
        progress(phase,arm,"q4ct_window",until_unix=until)
        if not manual and Q4.exists():
            try:
                if load(Q4).get("phase") in ("scoring_cpu","complete"):
                    break
            except json.JSONDecodeError:
                pass
        time.sleep(10)
    put(HANDOFF,phase=phase,arm=arm,released=True,resume="exclusive admission required",window_ended=True)


def run(phase,arm,action):
    folder = OUT / phase / arm
    target = folder / ("train.json" if action=="train" else "complete.json")
    log = LOGS / f"{phase}-{arm}-{action}.log"
    while not target.exists():
        make_room(phase,arm)
        while not idle() or requested():
            progress(phase,arm,"waiting_gpu1")
            if requested():
                make_room(phase,arm)
            else:
                time.sleep(10)
        print(now(),phase,arm,action,flush=True)
        with log.open("a") as stream:
            proc = subprocess.Popen(["/bin/bash","src/one_gpu1.sh","overnight",phase,arm,action],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                progress(phase,arm,action,proc.pid)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        if proc.returncode==75:
            if requested():
                make_room(phase,arm,checkpoint=(folder/"restart.pt").is_file())
            else:
                time.sleep(12)
            continue
        if proc.returncode or not target.exists():
            raise RuntimeError(f"{phase} {arm} {action} exit {proc.returncode}: {log}")
        print(now(),"finished",phase,arm,action,flush=True)


def acknowledge(phase,arm,action):
    folder = OUT / phase / arm
    prefix = phase.upper()
    if action=="train":
        data = load(folder / "train.json")
        expected = 256 if phase=="stage1b" else 2048
        assert data["update"]==expected and data["targets"]==16384*expected
        assert (folder/"restart.pt").is_file() and (folder/"endpoint.pt").is_file()
        assert data["config"]["arm"]==arm and data["config"]["placement"]=="A6000s"
        dev = {n:{k:v[k] for k in ("kl","nll","ppl","tokens")} for n,v in data["dev"].items()}
        put(R/(prefix+"_TRAIN_"+arm+".json"),arm=arm,update=expected,targets=data["targets"],
            measured_targets_s=data["post_warmup_20_targets_s"],dev=dev,memory=data["memory"],
            stream=data["config"]["stream_id"],microbatch=data["config"]["batch_size"],
            seed=data["config"]["seed"],start="original_fold")
    else:
        data = load(folder/"complete.json")
        assert data["status"]=="passed" and data["arm"]==arm
        assert len(data["summary"]["base7"]["tasks"])==7
        data["measured_utc"]=data.pop("utc")
        put(R/(prefix+"_"+arm+".json"),**data)


def paired(phase):
    from qwen3_comfold.stats import paired_accuracy, paired_distribution, kl_interaction
    pairs = (("J-S","A-S"),("P-B","I-B"),("J-B","P-B"),("J-B","J-S"),
             ("J-BG","J-G"),("J-G","J-S"),("A-G","A-S"),("J-BG","J-B"),("B3","B2")) if phase=="stage1b" else (("J-G","A-G"),)
    def read(arm,record):
        source = "stage1a" if phase=="stage1b" and arm in ("A-G","J-G") else phase
        return load(OUT/source/arm/(record+".json"))
    records = {}
    for a,b in pairs:
        result = {k:paired_distribution(read(a,k),read(b,k)) for k in ("dev","c4","wikitext2","fineweb")}
        result["base7"] = paired_accuracy(read(a,"base7"),read(b,"base7"))
        records[f"{a}_vs_{b}"]=result
    if phase=="stage1b":
        interaction=kl_interaction({a:read(a,"c4") for a in ("J-G","A-G","J-S","A-S")})
        dev = records["J-S_vs_A-S"]["dev"]
        extra=dict(c4_kl_interaction=interaction,H3=all(dev[k]["ci95"][1]<0 for k in ("kl","nll")))
    else:
        extra={}
    put(R/(phase.upper()+"_PAIRED.json"),comparisons=records,draws=10000,seed=17,**extra)


def run_queue():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    check_cpu()
    selection,h2=approved()
    assert all((FOLDS/(a+".pt")).exists() for arms in PHASES.values() for a in arms)
    assert load(R/"STUDY_STATUS.json")["phase"]=="stage1a_complete"
    put(R/"OVERNIGHT_PLAN.json",phases=PHASES,targets_per_arm=dict(stage1b=4194304,stage2=33554432),
        total_targets=100663296,stage2_eligible=h2["stage2_eligible"],track_b=selection,
        gpu=1,lock=str(LOCK),seed=17,batch=2,accumulation=8,checkpoint="per arm restart.pt",
        stage2_start="original A-G and J-G BF16 folds",evaluation="C4, FineWeb, WikiText-2, dev and full Base-7",
        q4ct_window_seconds=480,q4ct_manual_request=str(REQUEST),status=str(STATUS))
    first = int((OUT/"first_control.pid").read_text())
    proc = Path("/proc")/str(first)/"cmdline"
    while proc.is_file() and b"overnight_worker.py" in proc.read_bytes():
        progress("stage1b","A-S","train",first)
        time.sleep(15)
    if not (OUT/"stage1b/A-S/train.json").exists():
        checkpoint=R/"CHECKPOINT_stage1b_A-S.json"
        if not checkpoint.is_file() or not load(checkpoint).get("handoff"):
            raise RuntimeError("First A-S worker did not finish. See stage1b-A-S-train.log")
        make_room("stage1b","A-S",checkpoint=True)
    for phase,arms in PHASES.items():
        if phase=="stage2":
            x=load(R/"STAGE2_DATA.json")
            assert x["state"]=="passed" and x["targets"]==33554432
            assert x["verification"]["residual_matches"]==0 and x["verification"]["stage1_prefix_windows"]==4096
            assert x["stream"]==DATA2.name+"/"+load(DATA2/"summary.json")["utc"]
        for arm in arms:
            for action in ("train","endpoint"):
                run(phase,arm,action)
                acknowledge(phase,arm,action)
        progress(phase,arms[-1],"paired")
        paired(phase)
    progress("stage2","J-G","complete",pause=True)


if __name__=="__main__":
    with (OUT/"supervisor.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run_queue()
        except Exception as exc:
            last=load(STATUS) if STATUS.exists() else {}
            put(STATUS,phase=last.get("phase"),arm=last.get("arm"),action="stopped",
                error=str(exc),traceback=traceback.format_exc()[-1600:])
            raise
