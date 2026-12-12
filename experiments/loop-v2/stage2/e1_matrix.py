"""Run the approved single-card E1 pairs from the existing primus environment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
PYTHON=REPO/".conda/envs/primus/bin/python"
sys.path.insert(0,str(HERE))
from e1_train import STAGE2_ROOT

WAVES=((("S0","S2"),("train","eval")),
       (("S2a","S1c"),("align","train","eval")),
       (("S1","S1f"),("train","eval")))
SCRIPTS={"align":"e1_align.py","train":"e1_train.py","eval":"e1_eval.py"}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def run_child(arm,gpu,phase):
    # Each child obtains this arm's persistent One-Shot and time-budget lock.
    directory=STAGE2_ROOT/arm
    ledger=directory/"budget.json"
    if ledger.is_file():
        previous=json.loads(ledger.read_text())["events"]
        existing=next((event for event in previous if event["phase"]==phase),None)
        if existing and existing["status"]=="complete":
            return {"arm":arm,"phase":phase,"status":"recorded_complete","gpu":gpu}
        if existing or any(event["status"]!="complete" for event in previous):
            return {"arm":arm,"phase":phase,"status":"stopped","reason":"An existing incomplete arm requires review","gpu":gpu}
    directory.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER="PCI_BUS_ID",PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",PRIMUS_SEED="17",PRIMUS_DATA_ROOT=str(STAGE2_ROOT.parents[1]))
    env["PATH"]=str(PYTHON.parent)+os.pathsep+env.get("PATH","")
    cache=STAGE2_ROOT/"cache"
    for key,sub in {"TMPDIR":"tmp","XDG_CACHE_HOME":"xdg","TORCHINDUCTOR_CACHE_DIR":"inductor",
                    "TRITON_CACHE_DIR":"triton","TORCH_EXTENSIONS_DIR":"torch_ext","CUDA_CACHE_PATH":"cuda",
                    "HF_HOME":"hf","TORCH_HOME":"torch","MPLCONFIGDIR":"mpl","NUMBA_CACHE_DIR":"numba"}.items():
        (cache/sub).mkdir(parents=True,exist_ok=True)
        env[key]=str(cache/sub)
    for name in ("nnUNet_raw","nnUNet_preprocessed","nnUNet_results"):
        env[name]=str(STAGE2_ROOT.parents[1]/name)
    cmd=[str(PYTHON),"-Bu",str(HERE/SCRIPTS[phase]),"--arm",arm]
    start=now()
    with (directory/(phase+".log")).open("a") as log:
        result=subprocess.run(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
    return {"arm":arm,"phase":phase,"status":"complete" if result.returncode==0 else "stopped",
            "returncode":result.returncode,"gpu":gpu,"started_utc":start,"ended_utc":now()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",help="Launch E1 after project-owner approval")
    args=parser.parse_args()
    if not args.run:
        print(json.dumps({"waves":WAVES,"arm_active_limit_seconds":3150}))
        return
    if Path(sys.executable).resolve()!=PYTHON.resolve():
        raise RuntimeError("Use the existing primus Python environment")
    folder=STAGE2_ROOT
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"e1_matrix.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=folder/"e1_matrix.json"
        def record():
            tmp=receipt.with_suffix(".tmp")
            tmp.write_text(json.dumps(status,indent=2)+"\n")
            os.replace(tmp,receipt)
        status=json.loads(receipt.read_text()) if receipt.is_file() else {"order":WAVES,"started_utc":now(),"history":[]}
        if status.get("status") in ("complete","partial","stopped"):
            raise RuntimeError(f"Matrix already {status['status']}")
        status["gpu_at_launch"]=subprocess.run(
            ["nvidia-smi","--query-gpu=index,name,uuid,memory.free,utilization.gpu","--format=csv"],
            check=True,capture_output=True,text=True).stdout.splitlines()
        status["status"]="running"
        record()
        from concurrent.futures import as_completed
        stopped=set(status.get("stopped_arms",[]))
        with ThreadPoolExecutor(max_workers=2) as pool:
            for arms,phases in WAVES:
                for phase in phases:
                    # Phase barriers preserve the preregistered paired schedule.
                    status.update(arms=arms,phase=phase);record()
                    futures={pool.submit(run_child,arm,gpu,phase):(arm,gpu)
                             for gpu,arm in enumerate(arms) if arm not in stopped}
                    for future in as_completed(futures):
                        arm,gpu=futures[future]
                        try:
                            outcome=future.result()
                        except Exception as exc:
                            outcome={"arm":arm,"gpu":gpu,"phase":phase,"status":"stopped",
                                     "reason":f"{type(exc).__name__}: {exc}"}
                        if outcome["status"]=="stopped":
                            stopped.add(arm)
                            status["stopped_arms"]=sorted(stopped)
                        status["history"].append(outcome);record()
                        print(json.dumps(outcome),flush=True)
        status.update(status="partial" if stopped else "complete",ended_utc=now());record()
        if stopped:
            raise SystemExit(1)


if __name__=="__main__":
    main()
