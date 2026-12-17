"""One admitted process per model. Save paired records only on /data2."""
import sys
import time
import gc
from study_runtime import ROOT, OUT, FOLDS, DATA, S0, S1, load, put, now, windows, admission, teacher, gpu, disk

SPLITS={"c4":"c4_report","fineweb":"fineweb_report","dev":"dev","wikitext2":"wikitext2_test"}
PROFILE=("T0","A-G","J-G","J-S","J-B")
BATCH=2


def restore(t,arm,file):
    import torch
    from qwen3_comfold.modeling import build_student
    from qwen3_comfold.topology import FoldSpec,verify_schema
    saved=torch.load(file,weights_only=True,map_location="cpu",mmap=True)
    spec=FoldSpec.from_dict(saved["spec"])
    assert spec.arm==arm
    s=build_student(t,spec)
    s.load_state_dict(saved["state_dict"],strict=True)
    verify_schema(s,spec,dtype=torch.bfloat16)
    return s.eval()


def fidelity(t,s,arm,folder,adm):
    from qwen3_comfold.eval_dist import evaluate,diagnostics
    from qwen3_comfold.trainer import _exclusive
    from qwen3_comfold.convert import preln_cancellation
    summary={}
    splits=dict(SPLITS)
    stage0=folder.parent==S0
    if arm in ("B2","B3","B4"):
        splits["selection"]="c4_selection"
    for key,split in splits.items():
        path=folder/(key+".json")
        if not path.exists():
            _exclusive("1")
            start=time.monotonic()
            ids,packs=windows(split)
            metrics=evaluate(t,s,ids,packs,batch_size=BATCH,tile_rows=128)
            assert metrics["tokens"]==1024*len(ids)
            put(path,**metrics,arm=arm,split=split,seconds=time.monotonic()-start,memory=adm.sample(key))
        row=load(path)
        summary[key]={k:row[k] for k in ("tokens","kl","nll","ppl","seconds")}
        print(now(),arm,key,summary[key],flush=True)
    if stage0 and arm!="T0":
        path=folder/"diagnostics.json"
        if not path.exists():
            _exclusive("1")
            ids,_=windows("c4_report")
            report=diagnostics(t,s,ids,batch_size=BATCH)
            assert len(report["fixed_windows"])==18 and report["tokens"]==65536
            if arm=="I-S":
                report["preln_cancellation"]=preln_cancellation(t,s,ids[:,:-1].split(BATCH))
            put(path,arm=arm,**report,memory=adm.sample("diagnostics"))
        summary["max_fixed_nmse"]=load(path)["max_fixed_nmse"]
    return summary


def evaluate_arm(arm,endpoint):
    adm=admission(arm,BATCH)
    import torch
    from study_benchmarks import score
    assert load(OUT/"preflight/offline_tasks.json")["passed"]
    folder=(S1 if endpoint else S0)/arm
    t=teacher()
    if arm=="T0":
        s=t
    else:
        s=restore(t,arm,folder/"endpoint.pt" if endpoint else FOLDS/(arm+".pt"))
    gpu(t)
    if s is not t:
        gpu(s)
    summary=fidelity(t,s,arm,folder,adm)
    del t
    gc.collect()
    torch.cuda.empty_cache()
    base=folder/"base7.json"
    if not base.exists():
        result=score(s,folder,adm)
        put(base,**result)
    result=load(base)
    expected=load(DATA/"summary.json")["base7"]
    assert {k:len(v["items"]) for k,v in result["tasks"].items()}==expected
    summary["base7"]=dict(macro=result["macro"],tasks={k:{m:v[m] for m in ("acc","acc_norm") if m in v}
                            for k,v in result["tasks"].items()})
    put(folder/"complete.json",arm=arm,stage=int(endpoint),status="passed",summary=summary,
        memory=adm.sample("scoring_complete"),disk_free_gib=disk())
    print(now(),"SCORED",arm,summary,flush=True)


def systems(arm):
    assert arm in PROFILE
    adm=admission(arm,4)
    import torch
    from qwen3_comfold import profile_systems as bench
    from qwen3_comfold.modeling import set_d0
    t=teacher()
    net=t if arm=="T0" else restore(t,arm,FOLDS/(arm+".pt"))
    del t
    gpu(net)
    net.eval()
    tokens=windows("calibration")[0][:16,:-1].reshape(4,4096).contiguous()
    out=S0/"profile"
    if arm=="T0" and not (out/"tolerance.json").exists():
        # Measure BF16 SDPA drift on the same fixed workloads before any student timing.
        values=[]
        for b,n in [(1,n) for n in bench.PREFILL_LENGTHS]+[(4,512)]:
            row=bench.check_parity(net,tokens[:b,:n].to(net.device),rtol=0.05)
            values.extend(row[k]["cache"]["relative_l2"] for k in ("prefill","decode"))
        put(out/"tolerance.json",teacher_max=max(values),rtol=min(.05,max(.02,2*max(values))),
            d0_rtol=.02,greedy_match_required=True)
    tol=load(out/"tolerance.json")
    for d0 in ([False,True] if arm in ("J-S","J-B") else [False]):
        label=arm+("-D0" if d0 else "")
        path=out/(label+".json")
        if path.exists():
            continue
        if arm!="T0":
            set_d0(net,d0)
        print(now(),"PROFILE",label,flush=True)
        report=bench.profile(net,tokens,repetitions=30,warmup=3,decode_length=128,
                             parity_rtol=tol["rtol"],d0_rtol=tol["d0_rtol"])
        assert len(report["prefill"])==7 and len(report["decode"])==2
        put(path,**report,memory=adm.sample("profile"),implementation=label)


def pilot(arm):
    assert arm in ("J-G","A-G")
    gate=load(S0/"H1.json")
    assert gate["passed"] and gate["complete"]
    adm=admission(arm,BATCH)
    import torch
    from qwen3_comfold.trainer import train
    from qwen3_comfold.eval_dist import evaluate
    t=teacher()
    s=restore(t,arm,FOLDS/(arm+".pt"))
    gpu(t)
    gpu(s)
    folder=S1/arm
    restart=folder/"restart.pt"
    x,packs=windows("dev")
    def dev(model,update):
        disk()
        record=evaluate(t,model,x,packs,batch_size=BATCH,tile_rows=128)
        print(now(),arm,"DEV",update,record["kl"],record["nll"],flush=True)
        put(folder/f"dev_{update}.json",update=update,**record)
        return record
    ids,_=windows("train")
    assert tuple(ids.shape)==(4096,1025)
    run=train(s,t,ids,arm=arm,stage=1,output_dir=folder,dev=dev,batch_size=BATCH,
              stream_id="packed_seed17/"+load(DATA/"summary.json")["utc"],
              admission=adm,resume=restart if restart.exists() else None)
    assert run["update"]==256 and run["post_warmup_20_targets_s"]>0
    put(folder/"train.json",**run,targets=4194304,memory=adm.sample("pilot_end"))


if __name__=="__main__":
    mode,arm=sys.argv[1:]
    if mode in ("score","endpoint"):
        evaluate_arm(arm,mode=="endpoint")
    elif mode=="profile":
        systems(arm)
    elif mode=="pilot":
        pilot(arm)
    else:
        raise ValueError(mode)
