"""Stage-3 one-shot dispatcher; execute on A6000s using the existing primus Python."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BASE = Path("/data2/primus-baseline/loop-v2")
OUT = BASE / "stage2-inductor-retry"
RECEIPTS = BASE / "stage3/R001"
REPO = Path("/home/root123/ddw/primus-baseline")
SRC = REPO / "experiments/loop-v2/stage2"
MIN_FREE = 45 * 1024
LIMIT = 55 * 60
sys.path.insert(0, str(SRC))


def devices():
    rows = subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,uuid",
                                    "--format=csv,noheader,nounits"], text=True,timeout=8)
    return {int(i):(int(mem),uuid.strip()) for i,mem,uuid in (line.split(",") for line in rows.splitlines())}


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(path)


def phase_main(arm, phase, gpu):
    import e1_train as train
    import e1_retry_inductor as retry
    card = devices()[gpu]
    if card[0] < MIN_FREE or card[1] != os.environ["CUDA_VISIBLE_DEVICES"]:
        raise RuntimeError(f"GPU {gpu} no longer eligible: {card}")
    orig = train.STAGE2_ROOT
    # Reuse the deployed retry's original failure-ID and budget identity validation.
    allowance = retry.remaining(json.loads((orig/arm/"budget.json").read_text()),arm)
    train.STAGE2_ROOT = OUT
    train.MAX_WALL = allowance
    train.environment()
    if sum(train.forced_count(i,"train") for i in range(1,3751)) != 4950:
        raise RuntimeError("foreground quota mismatch")
    from torch._inductor import config
    sys.argv = [sys.argv[0],"--arm",arm]
    with train.compile_policy("S1","train"):
        if config.triton.mix_order_reduction:
            raise RuntimeError("mix-order reduction still active")
        if phase == "train":
            train.main()
        elif phase == "align":
            import e1_align
            e1_align.main()
        elif phase == "eval":
            import e1_eval
            e1_eval.main()
        else:
            raise ValueError(phase)


def run_arm(arm,gpu):
    directory=OUT/arm
    directory.mkdir(exist_ok=True)
    phases=("align","train","eval") if arm=="S1c" else ("train","eval")
    receipt=dict(arm=arm,physical_gpu=gpu,cap_seconds=LIMIT,events=[])
    prior_path=directory/"budget.json"
    start=time.monotonic()
    if prior_path.is_file():
        first=json.loads(prior_path.read_text())["events"][0]
        start=first["started_monotonic"]
    deadline = start + LIMIT
    for phase in phases:
        if prior_path.is_file():
            ledger=json.loads(prior_path.read_text())
            event=next((e for e in ledger["events"] if e["phase"]==phase),None)
            if event:
                # The main session started this very attempt. Observe its existing watchdog.
                while event["status"]=="running" and time.monotonic() < deadline:
                    time.sleep(15)
                    ledger=json.loads(prior_path.read_text())
                    event=next(e for e in ledger["events"] if e["phase"]==phase)
                row=dict(phase=phase,status=event["status"],adopted_event=event["id"])
                receipt["events"].append(row)
                if row["status"]=="complete":
                    continue
                break
        if time.monotonic()>=deadline:
            receipt["events"].append(dict(phase=phase,status="deadline"))
            break
        free,uuid=devices()[gpu]
        row=dict(phase=phase,free_mib=free,uuid=uuid,start_epoch=time.time())
        receipt["events"].append(row)
        if free < MIN_FREE:
            row["status"]="blocked_vram"
            break
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CUDA_DEVICE_ORDER="PCI_BUS_ID",PRIMUS_SEED="17",
                 HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",
                 OMP_NUM_THREADS="2",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        env["PATH"]=str(Path(sys.executable).parent)+":"+env.get("PATH","")
        for k,sub in dict(TMPDIR="tmp",HF_HOME="hf",TORCHINDUCTOR_CACHE_DIR="inductor",TRITON_CACHE_DIR="triton",
                          XDG_CACHE_HOME="xdg",MPLCONFIGDIR="mpl",TORCH_HOME="torch",CUDA_CACHE_PATH="cuda",
                          TORCH_EXTENSIONS_DIR="torch_ext",NUMBA_CACHE_DIR="numba").items():
            dest=OUT/"cache"/sub
            dest.mkdir(parents=True,exist_ok=True)
            env[k]=str(dest)
        with (directory/(phase+".log")).open("x") as log:
            row["status"]="running"
            atomic(directory/"dispatch.json",receipt)
            child=subprocess.Popen([sys.executable,"-Bu",__file__,arm,phase,str(gpu)],env=env,cwd=REPO,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                rc=child.wait(timeout=max(.1,deadline-time.monotonic()))
                row.update(status="complete" if rc==0 else "failed",returncode=rc)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
                row["status"]="deadline"
        row["end_epoch"]=time.time()
        if row["status"]!="complete":
            break
    receipt.update(status=receipt["events"][-1]["status"],wall_seconds=time.monotonic()-start)
    atomic(directory/"dispatch.json",receipt)


def main():
    cards=devices()
    eligible=sorted((i for i,(free,_) in cards.items() if free>=MIN_FREE),reverse=True)
    prior=OUT/"S1c/budget.json"
    adopted_gpu=json.loads(prior.read_text())["events"][0]["gpu"] if prior.exists() else None
    if adopted_gpu is None and not eligible:
        print("BLOCKED_VRAM",flush=True)
        return
    OUT.mkdir(exist_ok=True)
    for name in ("locks","e1_sample_stream.json","S0"):
        dest=OUT/name
        target=BASE/"stage2"/name
        if not target.exists():
            raise FileNotFoundError(target)
        if not dest.exists():
            dest.symlink_to(target)
        if dest.resolve()!=target.resolve():
            raise ValueError(dest)
    with (OUT/"one_shot.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if any((OUT/a/"dispatch.json").exists() for a in ("S1c","S1")):
            raise RuntimeError("Existing one-shot attempt")
        print("eligible GPUs",eligible,flush=True)
        primary=adopted_gpu if adopted_gpu is not None else eligible[0]
        other=next((gpu for gpu in eligible if gpu!=primary),None)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            cyclic=pool.submit(run_arm,"S1c",primary)
            if other is None:
                cyclic.result()
                free_now=devices()
                other=max(free_now,key=lambda idx:free_now[idx][0])
            staged=pool.submit(run_arm,"S1",other)
            cyclic.result()
            staged.result()

def await_staged():
    """Wait only for an unstarted S1. Cap passive waiting separately from active experiment time."""
    arm_dir=OUT/"S1"
    receipt_path=arm_dir/"dispatch.json"
    with (OUT/"one_shot.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=json.loads(receipt_path.read_text())
        first_check = json.loads((RECEIPTS/"S1-first-check.json").read_text())
        end_time=first_check["events"][0]["start_epoch"]+LIMIT
        deadline=time.monotonic()+end_time-time.time()
        while time.monotonic()<deadline:
            if (arm_dir/"budget.json").exists():
                print("S1 has an existing experiment event",flush=True)
                return
            if receipt["status"]=="failed":
                failed=arm_dir/"train.log"
                if not failed.is_file() or "BlockingIOError: [Errno 11]" not in failed.read_text():
                    raise RuntimeError("Existing S1 failure requires review")
                failed.rename(arm_dir/f"train-preflight-{time.time_ns()}.log")
                receipt["status"]="waiting_for_gpu_lock"
            if receipt["status"] not in ("blocked_vram","waiting_for_gpu_lock"):
                raise RuntimeError("Unexpected S1 dispatch state")
            snapshot=devices()
            receipt["last_check"]={"epoch":time.time(),"free_mib":{k:v[0] for k,v in snapshot.items()}}
            atomic(receipt_path,receipt)
            for gpu in sorted(snapshot,key=lambda idx:snapshot[idx][0],reverse=True):
                if snapshot[gpu][0]<MIN_FREE:
                    continue
                with (OUT/"locks"/f"gpu{gpu}.lock").open("a") as gpu_lock:
                    try:
                        fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                run_arm("S1",gpu)
                receipt=json.loads(receipt_path.read_text())
                if (arm_dir/"budget.json").exists() or receipt["status"]=="complete":
                    return
                break
            time.sleep(min(30,max(0,deadline-time.monotonic())))
        receipt["window_closed"]=True
        atomic(receipt_path,receipt)


if __name__=="__main__":
    if sys.argv[1:]==["--await-s1"]:
        await_staged()
    elif len(sys.argv)==4:
        phase_main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
    else:
        main()
