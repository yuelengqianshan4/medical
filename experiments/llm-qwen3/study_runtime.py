"""GPU 1 only. This file joins the audited folding modules to the prepared A6000s inputs."""
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path("/data2/primus-baseline/llm_concertina")
OUT = ROOT / "outputs"
DATA = ROOT / "data/packed_seed17"
FOLDS = OUT / "folds"
S0 = OUT / "stage0"
S1 = OUT / "stage1a"
LOCK = ROOT.parent / "loop-v2/locks/global_gpu1.lock"
GIB = 2**30


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def put(path, **obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(dict(utc=now(), **obj), allow_nan=False) + "\n")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def disk():
    free = {k: shutil.disk_usage(k).free/GIB for k in ("/", "/data2")}
    if free["/"] < 30 or free["/data2"] < 270:
        raise RuntimeError(f"Disk floor failed {free}")
    return free


def check_cpu():
    tests = ET.parse(OUT / "preflight/cpu.xml").getroot().findall(".//testcase")
    assert len(tests)==29 and not any(t.find(tag) is not None for t in tests for tag in ("skipped","error","failure"))
    assert load(ROOT/"cpu_checks/results.json")["state"]=="passed"
    d = load(DATA/"summary.json")
    assert d["verification"]["residual_matches"]==0 and d["state"]=="passed" and d["seed"]==17
    assert d["split_stats"]["train"]["windows"]==4096
    assert Path(sys.prefix) == ROOT/"conda_env"
    return len(tests)


def smi(query):
    return subprocess.check_output(["nvidia-smi","-i","1",query,"--format=csv,noheader,nounits"],text=True).strip()


def admission(arm, batch):
    import fcntl
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="1"
    assert os.stat(LOCK).st_ino == os.fstat(9).st_ino
    fcntl.flock(9,fcntl.LOCK_EX | fcntl.LOCK_NB)
    n = check_cpu()
    space = disk()
    fields = "index,uuid,name,pci.bus_id,memory.total,memory.free,memory.used,utilization.gpu"
    data = dict(zip(fields.split(","),map(str.strip,smi("--query-gpu="+fields).split(",")),strict=True))
    pids = smi("--query-compute-apps=pid")
    if data["index"]!="1" or pids or int(data["memory.used"])>=500 or int(data["utilization.gpu"])!=0:
        raise RuntimeError(f"GPU 1 not idle {data} {pids}")
    from qwen3_comfold.trainer import admit
    adm = admit("A6000s", owner_released=True, batch_size=batch, arm=arm)
    import torch
    assert torch.cuda.device_count()==1 and adm.uuid==data["uuid"]
    observed = str(torch.cuda.get_device_properties(0).uuid)
    if observed.removeprefix("GPU-").lower()!=adm.uuid.removeprefix("GPU-").lower():
        raise RuntimeError(f"Wrong CUDA binding {observed}")
    info = dict(device=data, compute_pids=[], mask="1", resolved_uuid=adm.uuid, disk_free_gib=space,
                cpu_tests_passed=n, conda_prefix=sys.prefix, pid=os.getpid(), arm=arm, microbatch=batch)
    print("ADMITTED",info,flush=True)
    put(OUT/"preflight"/f"admission_{sys.argv[1]}_{arm}.json", **info)
    return adm


def teacher():
    import torch
    from transformers import Qwen3ForCausalLM
    from qwen3_comfold.topology import make_spec, verify_schema
    net = Qwen3ForCausalLM.from_pretrained(ROOT/"model",dtype=torch.bfloat16,
                local_files_only=True,attn_implementation="sdpa").requires_grad_(False).eval()
    verify_schema(net,make_spec("T0"),dtype=torch.bfloat16)
    return net


def gpu(net):
    import torch
    net.to("cuda:0")
    net.lm_head.weight=net.model.embed_tokens.weight
    from qwen3_comfold.topology import make_spec,verify_schema
    verify_schema(net,getattr(net,"fold_spec",None) or make_spec("T0"),dtype=torch.bfloat16)
    return net


def windows(split):
    import torch, numpy as np
    ids=torch.from_numpy(np.load(DATA/(split+".npy"),allow_pickle=False)).long()
    assert ids.ndim==2 and ids.shape[1]==1025
    packs=[]
    for p in load(DATA/(split+"_packs.json"))["packs"]:
        assert p["start_window"]==len(packs)
        packs.extend([p["pack_id"]]*p["windows"])
    assert len(packs)==len(ids)
    return ids,packs


def save_torch(path, value):
    import torch
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(".partial")
    torch.save(value,temp)
    temp.replace(path)


def collect():
    adm=admission("L-End-G", 2)  # largest diagnostic layout, 67.072 GiB + 6 GiB
    import torch
    from qwen3_comfold.moments import collect_moments
    start=time.monotonic()
    t=gpu(teacher())
    x,_=windows("calibration")
    def batches():
        for i,ids in enumerate(x[:,:-1].split(1)):
            if i%16==0:
                mem=adm.sample("calibration")
                put(S0/"collection_progress.json",windows=i,elapsed=time.monotonic()-start,memory=mem)
                print(now(),"calibration",i,"/ 256",flush=True)
            yield ids
    grams=collect_moments(t,batches(),expected_rows=262144)
    assert len(grams)==144 and all(h.dtype==torch.float32 and torch.isfinite(h).all() for h in grams.values())
    memory=adm.sample("collection_complete")
    save_torch(OUT/"moments.pt",grams)
    put(S0/"collection.json",status="passed",windows=len(x),inputs=262144,grams=len(grams),
        seconds=time.monotonic()-start,memory=memory,disk_free_gib=disk())
    print(now(),"COLLECTION COMPLETE",flush=True)


def conversion():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    import torch
    from qwen3_comfold.topology import ARMS,make_spec,verify_schema
    from qwen3_comfold.convert import convert
    assert load(S0/"collection.json")["status"]=="passed"
    torch.set_num_threads(16)
    t=teacher()
    grams=torch.load(OUT/"moments.pt",map_location="cpu",mmap=True,weights_only=True)
    for arm in ARMS[1:]:
        file=FOLDS/(arm+".pt")
        audit=S0/arm/"conversion.json"
        if audit.exists() and (file.exists() or (S0/arm/"complete.json").exists()):
            continue
        disk()
        start=time.monotonic()
        print(now(),"CONVERT",arm,flush=True)
        put(S0/"conversion_progress.json",arm=arm,status="running")
        net,info=convert(t,make_spec(arm),grams)
        report=verify_schema(net,net.fold_spec,dtype=torch.bfloat16)
        assert all(torch.isfinite(p).all() for p in net.parameters())
        save_torch(file,dict(spec=net.fold_spec.to_dict(),state_dict=net.state_dict()))
        put(audit,status="passed",ledger=report,seconds=time.monotonic()-start,audit=info)
        del net
        print(now(),"CONVERTED",arm,time.monotonic()-start,flush=True)
    put(S0/"conversion_progress.json",status="complete",arms=list(ARMS[1:]))


if __name__ == "__main__":
    {"collect":collect,"convert":conversion}[sys.argv[1]]()
