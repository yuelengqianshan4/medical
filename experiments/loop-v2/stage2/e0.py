"""One inference pass per E0 checkpoint/depth using a single shared crop manifest."""
import collections
import datetime
import fcntl
import gc
import json
import os
from pathlib import Path
import signal
import sys
import time

START = time.monotonic()
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent/"stage1"),str(HERE.parent),str(HERE.parent/"infra")]
BASE = Path("/data2/primus-baseline/loop-v2")
OUT = BASE/"stage2/E0"
S1 = BASE/"stage1"
BATCH = 8
MODELS = (("CRM_L16",0,16,"official"),("aligned_L8",1,8,"aligned"),("aligned_L10",1,10,"aligned"),
          ("aligned_L16",1,16,"aligned"),("Arm0_L16",0,16,"fine_tuned"),("Arm1_L16",1,16,"fine_tuned"),
          ("Arm2_L8",2,8,"fine_tuned"))


def atomic(path,obj):
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)


def elapsed():
    return time.monotonic()-START


def timeout(signum, frame):
    raise TimeoutError("E0 has reached its 900-second wall budget")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock = (OUT/"run.lock").open("a")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
    dest=OUT/"STAGE2_E0.json"
    if dest.exists():
        raise RuntimeError("An E0 run is already recorded; refuse to repeat it")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="1":
        raise RuntimeError("E0 must run on physical GPU 1 only")
    started=datetime.datetime.now(datetime.timezone.utc).isoformat()
    report={"status":"running","start_utc":started,"wall_limit_s":900,"models":{},"model_order":[v[0] for v in MODELS],
            "protocol":{"seed":17,"fold":0,"patient_partition":{"train":391,"val":98},
              "image":"Native official projector and image AttentionPool1D (768); real inputs encoded once per checkpoint/depth, BF16 AMP / Flash SDPA / torch.compile(default).",
              "clinical":"One tumor-centred crop per training patient. Cyst presence from GT class 3; kits23.json has no dedicated cyst-presence field. ccRCC is clear_cell_rcc versus all other observed subtypes. ISUP 3/4 versus 1/2, NA/unrecorded graded labels excluded per task.",
              "validation":"At most one seeded CT 160-cubed crop per category per patient. Tumor/cyst sampled uniformly from the class coordinate bank, exact GT center checked. Kidney has parenchymal center and zero tumor/cyst in the true crop. Background has GT zero throughout, center equivalent to -35..200 HU, at least 45% in-FOV. Normal kidney also requires 45% in-FOV. All arms reuse exact coordinates.",
              "candidate_search":"Kidney up to 192 deterministic GT centers. Background up to 512 soft-tissue candidates on an eight-voxel lattice. Rank on coarse class coordinates, verify full-resolution GT. No alternative crops searched after the locked candidate set.",
              "fine_tuned_depths":"Final Arm0=L16, elastic Arm1 primary=L16, Arm2=L8. Pre-segmentation aligned encoder is evaluated at all three specified depths."}}
    signal.signal(signal.SIGTERM,timeout)
    signal.signal(signal.SIGALRM,timeout)
    signal.setitimer(signal.ITIMER_REAL,max(.1,900-elapsed()))
    def publish():
        report["elapsed_s"]=elapsed()
        atomic(dest,report)
    publish()
    try:
        import numpy as np
        import torch
        from torch.nn.attention import sdpa_kernel,SDPBackend
        import e0_data
        from e0_scores import encode_prompts,score
        from models import build_model
        from phase_model import load_aligned
        from align import SemanticHead
        from stage0_symbasis import WEIGHTS,REV
        torch.manual_seed(17)
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark=False
        dev=torch.device("cuda",0)
        if torch.cuda.device_count()!=1:
            raise RuntimeError("Unexpected visible accelerator count")
        report["device"]={"physical":1,"name":torch.cuda.get_device_name(dev),"uuid":str(torch.cuda.get_device_properties(dev).uuid)}
        report["foundation"]={"file":str(WEIGHTS),"revision":REV}
        data,bounds,items=e0_data.cohorts()
        report["dataset"]=str(data)
        records,omitted=[],[]
        bank=torch.empty((391+98*4,1,160,160,160),dtype=torch.bfloat16,device=dev)
        for i,(rows,patches,skip) in enumerate(e0_data.produce(data,bounds,items)):
            offset=len(records)
            if patches:
                bank[offset:offset+len(patches),0].copy_(torch.from_numpy(np.stack(patches)))
            records.extend(rows)
            omitted.extend(skip)
            if (i+1)%100==0:
                print(f"Prepared {i+1}/489 cases ({len(records)} crops) in {elapsed():.1f}s",flush=True)
        if sum(x["split"]=="train" for x in records)!=391 or len({x["case"] for x in records if x["split"]=="val"})!=98:
            raise ValueError("Required patient cohorts are incomplete")
        report["crop_manifest"]=records
        report["omitted_crops"]=omitted
        report["cohort_counts"]={s:dict(collections.Counter(x["category"] for x in records if x["split"]==s)) for s in ("train","val")}
        report["clinical_labels"]={name:dict(collections.Counter(str(x["clinical"][name]) for x in records if x["split"]=="train")) for name in ("cyst","ccrcc","isup_high")}
        print("Cohorts",report["cohort_counts"],flush=True);publish()
        with torch.inference_mode():
            text,text_info=encode_prompts(dev)
        report["prompts"]=text_info; publish()
        head=SemanticHead(dev).eval().requires_grad_(False)
        compiled_head=torch.compile(head,mode="default",fullgraph=True,dynamic=False)
        net=None; prev=None
        for name,arm,depth,kind in MODELS:
            t0=time.monotonic()
            source=WEIGHTS if kind=="official" else S1/"arm1_aligned.safetensors" if kind=="aligned" else S1/f"arm{arm}/checkpoint_final.pt"
            if prev!=(arm,str(source)):
                if net is not None:
                    del encoded,net
                    gc.collect()
                net=build_model(arm,"cpu")
                if kind=="aligned":
                    load_aligned(net,source)
                elif kind=="fine_tuned":
                    pack=torch.load(source,mmap=True,map_location="cpu",weights_only=True)
                    net.load_state_dict(pack["model"],strict=True)
                    del pack
                net=net.eval().requires_grad_(False).to(dev)
                encoded=torch.compile(net.encode,mode="default",fullgraph=True,dynamic=False)
                prev=(arm,str(source))
            if arm==1:
                net.set_depth(depth)
            vectors=[]
            print(f"Encoding {name}, {len(records)} crops, elapsed {elapsed():.1f}s",flush=True)
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                for b in range(0,len(records),BATCH):
                    images=bank[b:min(b+BATCH,len(records))]
                    n=len(images)
                    if n<BATCH:
                        images=torch.cat([images,images.new_zeros((BATCH-n,*images.shape[1:]))])
                    tokens=encoded(images)
                    attn,_=compiled_head(tokens)
                    vectors.append(attn[:n].float().cpu())
                    del tokens,attn
            matrix=torch.cat(vectors).numpy()
            if matrix.shape!=(len(records),768) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid pooled image embeddings: {name}")
            output=OUT/(name+".npy")
            with output.with_suffix(".tmp").open("wb") as f:
                np.save(f,matrix,allow_pickle=False)
            os.replace(output.with_suffix(".tmp"),output)
            results=score(matrix,records,text,text_info)
            report["models"][name]={"arm":arm,"depth":depth,"source":str(source),"image_pooler_shape":list(matrix.shape),
                "tensor_cache":str(output),"wall_s":time.monotonic()-t0,**results}
            publish()
            print(f"Scored {name} in {time.monotonic()-t0:.1f}s, total {elapsed():.1f}s",flush=True)
        report["status"]="complete" if text is not None else "partial_missing_official_text_assets"
        report["peak_gpu_allocated_gib"]=torch.cuda.max_memory_allocated(dev)/2**30
        report["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
        publish()
        print(report["status"],f"wall {elapsed():.1f}s",flush=True)
    except BaseException as ex:
        report["status"]="deadline" if isinstance(ex,TimeoutError) else "error"
        report["error"]=f"{type(ex).__name__}: {ex}"
        publish()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":
    main()
