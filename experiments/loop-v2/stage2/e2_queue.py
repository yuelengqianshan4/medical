"""Follow the existing E1 matrix, publish its gate, and run eligible E2 work once."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from e2_gate import ROOT, publish, read_if_exists

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
PY=REPO/".conda/envs/primus/bin/python"
STATE=ROOT/"e2_queue.json"


def write(record):
    record["updated_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp=STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n");tmp.replace(STATE)


def free_card(preferred=None):
    output=subprocess.run(["nvidia-smi","--query-gpu=index,uuid,memory.free","--format=csv,noheader,nounits"],
                          capture_output=True,text=True,check=True).stdout
    known=subprocess.run(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],
                         capture_output=True,text=True,check=True).stdout.splitlines()
    cards=[]
    for line in output.splitlines():
        index,uuid,space=[k.strip() for k in line.split(",")]
        if int(index) in (0,1) and (preferred is None or int(index)==preferred) and uuid not in known:
            cards.append((int(space),int(index)))
    return max(cards)[1] if cards else None


def env_for(gpu):
    env=os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=str(gpu),PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PRIMUS_DATA_ROOT=str(ROOT.parents[1]),
               OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",TORCHINDUCTOR_COMPILE_THREADS="8",
               PRIMUS_SEED="17")
    env["PATH"]=str(PY.parent)+os.pathsep+env.get("PATH","")
    for name,child in {"TMPDIR":"tmp","XDG_CACHE_HOME":"xdg","TORCHINDUCTOR_CACHE_DIR":"inductor",
                       "TRITON_CACHE_DIR":"triton","CUDA_CACHE_PATH":"cuda","TORCH_EXTENSIONS_DIR":"torch_ext",
                       "TORCH_HOME":"torch","HF_HOME":"hf","MPLCONFIGDIR":"mpl","NUMBA_CACHE_DIR":"numba"}.items():
        p=ROOT/"E2"/"cache"/child;p.mkdir(parents=True,exist_ok=True);env[name]=str(p)
    for name in ("nnUNet_raw","nnUNet_preprocessed","nnUNet_results"):
        env[name]=str(ROOT.parents[1]/name)
    return env


def run():
    with (ROOT/"e2_queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=read_if_exists(STATE) or {"status":"waiting_for_E1","pid":os.getpid()}
        if status["status"] in ("complete","not_eligible","stopped"):
            return
        status["pid"]=os.getpid();write(status)
        while True:
            matrix=read_if_exists(ROOT/"e1_matrix.json")
            if matrix and matrix["status"] in ("complete","partial","stopped"):
                break
            time.sleep(8)
        publish()
        gate=read_if_exists(ROOT/"e1_decision.json")
        status.update(e1_status=matrix["status"],decision=gate["decision"],trigger_arms=gate["trigger_arms"])
        if not gate["e2_authorized"]:
            status["status"]="not_eligible";write(status);return
        status["status"]="waiting_for_free_gpu";write(status)
        budget=read_if_exists(ROOT/"E2"/"budget.json") or {"events":[]}
        events=budget["events"]
        if any(v["status"]!="complete" for v in events):
            status.update(status="stopped",reason="An existing unsealed E2 phase requires inspection.");write(status);return
        historical_gpu=events[0]["gpu"] if events else None
        # Fresh runs choose an idle card; any resumed handoff preserves the original physical card.
        while True:
            gpu=free_card(historical_gpu)
            if gpu is not None:break
            time.sleep(10)
        env=env_for(gpu)
        status["gpu"]=gpu
        for phase in ("train","eval"):
            if any(v["phase"]==phase and v["status"]=="complete" for v in events):
                continue
            status.update(status="waiting_for_free_gpu",phase=phase);write(status)
            while free_card(gpu) is None:
                time.sleep(10)
            status.update(status="running",phase=phase);write(status)
            with (ROOT/"E2"/(phase+".log")).open("a") as log:
                code=subprocess.run([str(PY),"-Bu",str(HERE/f"e2_{phase}.py")],
                                    env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT).returncode
            if code!=0:
                status.update(status="stopped",returncode=code);write(status);return
        status.update(status="complete");write(status)


if __name__=="__main__":
    run()
