"""Independent cold-start E2 gap12/gap8 and frozen S0@6 gates on locked training-fold windows."""
from pathlib import Path
import gc
import hashlib
import json
import math
import os
import time

import numpy as np

E2_SHA="9f5208582f75b1579526334f219628efc3fb12317fdf6e5956a23f7bee1ee710"
S0_SHA="e0afe2974491bafc7d2dacdcd2d59a962c7afa62b2d8a1fadb848d3b9286f439"
STREAM="0da8c29a1c5d7c4ebfc4f80f4aad0844fb8f840d3763d03dd76686043e91c96d"
WIDTH=(8000,864)
WINDOW_BATCH=8
FIT_BATCH=16
FITS={"E2":("gap12","gap8"),"S0":("skip",)}


def digest_tensor(t):
    import torch
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def endpoint(arm,device):
    import torch
    from wave3_eval import load_model
    net, source=load_model("E2_V2_150ep" if arm=="E2" else "Frozen_S0_150ep")
    if source["sha256"] != {"E2":E2_SHA,"S0":S0_SHA}[arm]:
        raise RuntimeError("Frozen endpoint does not match locked digest")
    if arm=="E2":
        saved=torch.load(source["path"],map_location="cpu",weights_only=True,mmap=True)
        if saved["sample_stream_sha256"]!=STREAM or saved["steps"]!=18750:
            raise RuntimeError("E2 long-training stream or step mismatch")
        if len([k for k in saved["model"] if not k.startswith("gate.")])!=186:
            raise RuntimeError("Unexpected E2 non-gate tensor count")
    else:
        if len(net.eva.blocks)!=16 or net.register_tokens is not None or net.eva.patch_drop is not None:
            raise RuntimeError("Unexpected Frozen S0 register/drop/layer structure")
    return net.to(device).eval().requires_grad_(False), source


def s0_prefix(net,ct):
    from clean_models import positioned
    h,rope,grid=positioned(net.eva,net.down_projection(ct))
    for i in range(6):
        h=net.eva.blocks[i](h,rope=rope)
    return h,rope,grid


def s0_finish(net,h,rope,grid):
    for i in range(6,16):
        h=net.eva.blocks[i](h,rope=rope)
    h=net.eva.norm(h)
    return net.up_projection(h.transpose(1,2).reshape(h.shape[0],h.shape[2],*grid))


def compiled_prefix(net,arm):
    """Gate sampling and evaluation use identical compiled prefixes and real batch sizes."""
    import torch
    original=net.prefix if arm=="E2" else lambda x:s0_prefix(net,x)
    compiled=torch.compile(original,dynamic=True,fullgraph=True,options={"triton.cudagraphs":False})
    def prefix(x):
        for d in range(1,x.ndim): torch._dynamo.mark_static(x,d)
        return compiled(x)
    if arm=="E2": net.prefix=prefix
    else: net.reaudit_prefix=prefix
    return prefix


def frozen_proof(net,src):
    import torch
    base=torch.load(src["path"],map_location="cpu",weights_only=True,mmap=True)["model"]
    current={k:v for k,v in net.state_dict().items() if not k.startswith("gate.")}
    keys={k for k in base if not k.startswith("gate.")}
    if set(current)!=keys or len(keys)!=186:
        raise ValueError("Frozen backbone key set differs")
    proof={}
    for key in sorted(keys):
        before=digest_tensor(base[key]); after=digest_tensor(current[key])
        if before!=after: raise RuntimeError(f"Frozen E2 tensor changed: {key}")
        proof[key]=before
    return proof


def atomic_model(path,payload):
    import torch
    tmp=path.with_suffix(".partial")
    torch.save(payload,tmp)
    os.replace(tmp,path)


def get_shard(net,arm,source,case,data,cache,manifest_key,training,device):
    import blosc2
    import torch
    from blackwell_opt import _targets
    import fast_val as fv
    from gate_fit_iter2 import gate_window_loss
    from voronoi_150ep import Grid,window_targets
    from reaudit_runtime import atomic_json
    binfile=cache/(case+".bin"); manifest=cache/(case+".json")
    stats=[[suffix,(data/(case+suffix)).stat().st_size,(data/(case+suffix)).stat().st_mtime_ns] for suffix in (".b2nd","_seg.b2nd",".pkl")]
    if manifest.exists() and binfile.exists():
        old=json.loads(manifest.read_text())
        if (old.get("manifest_key")==manifest_key and old.get("inputs")==stats and old.get("fit_split")==training
                and binfile.stat().st_size==old["bytes"]==len(old["coords"])*math.prod(WIDTH)*2):
            return old
    _,_,image,_,_=fv.read_case(data,case,True)
    volume,coords,revert=fv.pad_and_steps(image,device)
    raw=np.ascontiguousarray(blosc2.open(str(data/(case+"_seg.b2nd")),mode="r")[:])
    if raw.shape!=tuple(image.shape) or raw.min() < -1 or raw.max()>3:
        raise ValueError("Incompatible KiTS truth")
    seg,seg_coords,seg_revert=fv.pad_and_steps(torch.from_numpy(raw),torch.device("cpu"))
    if seg_coords!=coords or seg_revert!=revert: raise ValueError("Segmentation and CT grids differ")
    grid=Grid.build(coords,volume.shape[1:],revert)
    targets={k:v.tolist() for k,v in window_targets(seg[0].numpy(),grid).items()}
    info=dict(case=case,coords=coords,inputs=stats,manifest_key=manifest_key,source_sha256=source["sha256"],
              dtype="bfloat16",feature_shape=list(WIDTH),protected=grid.protected.tolist(),fit_split=training,**targets)
    tmp=binfile.with_suffix(".partial")
    gaps={"gap8":[],"gap12":[]}
    with tmp.open("wb") as f:
        for i in range(0,len(coords),WINDOW_BATCH):
            regs=[fv.region(c) for c in coords[i:i+WINDOW_BATCH]]
            x=torch.stack([volume[r] for r in regs])
            if arm=="S0":
                h,_,_=net.reaudit_prefix(x)
            else:
                states,rope,shape=net.cycle_states(x)
                h=states[0]
                target=_targets(torch.stack([seg[r] for r in regs]).to(device))
                losses=[gate_window_loss(net.decode(net.exit_tokens(z,rope),shape),target) for z in states]
                diffs=torch.stack([losses[0]-losses[2],losses[1]-losses[2]]).float().cpu().numpy()
                if not np.isfinite(diffs).all(): raise ValueError("Nonfinite frozen risk gap")
                for d,key in enumerate(gaps): gaps[key].extend(diffs[d].tolist())
                del states,losses,target
            if tuple(h.shape[1:])!=WIDTH: raise ValueError(f"Unexpected h6 shape {tuple(h.shape)}")
            h.to(device="cpu",dtype=torch.bfloat16).contiguous().view(torch.uint8).numpy().tofile(f)
            del h,x
    info.update(gaps if arm=="E2" else {})
    info["bytes"]=len(coords)*math.prod(WIDTH)*2
    if tmp.stat().st_size!=info["bytes"]: raise IOError("Truncated cold feature shard")
    os.replace(tmp,binfile)
    atomic_json(manifest,info)
    return info


def fit(shards,cache,keys,device):
    import torch
    from torch.nn import functional as F
    from models_iter2 import PreCodaGateV2
    from gate_fit_iter2 import gate_preload
    def stack(key): return np.concatenate([x[key] for x in shards])
    fg=stack("voronoi_fg")>0; mass=stack("voronoi_mass")>0
    n=len(fg)
    assert n==6172 and mass.any() and fg.any() and not (mass&~fg).any()
    target=torch.tensor(np.stack([fg,mass]),device=device,dtype=torch.float32)
    models={}; opts={}; schedules={}; cutoffs={}; hard={}
    for k in keys:
        torch.manual_seed(17)
        gate=PreCodaGateV2().to(device).train()
        if sum(p.numel() for p in gate.parameters())!=58371: raise ValueError("Wrong native gate capacity")
        models[k]=gate
        opts[k]=torch.optim.AdamW(gate.parameters(),lr=.002,weight_decay=.01,fused=True)
        schedules[k]=torch.optim.lr_scheduler.CosineAnnealingLR(opts[k],6*math.ceil(n/FIT_BATCH))
        if k!="skip":
            gaps=stack(k)
            cutoffs[k]=float(np.median(gaps[fg]))
            hard[k]=torch.tensor(gaps>cutoffs[k],dtype=torch.float32,device=device)
    host=gate_preload(shards,cache,n,WIDTH,torch.bfloat16,math.prod(WIDTH)*2,lambda *_:None)
    staging=torch.empty((FIT_BATCH,*WIDTH),dtype=torch.bfloat16,pin_memory=True)
    devicebuf=torch.empty_like(staging,device=device)
    bank=None
    if torch.cuda.mem_get_info(device)[0] > host.nbytes+(9<<30):
        try: bank=torch.empty_like(host,device=device)
        except torch.cuda.OutOfMemoryError: bank=None
    if bank is not None:
        for i in range(0,n,FIT_BATCH):
            view=host[i:i+FIT_BATCH]
            staging[:len(view)].copy_(view)
            bank[i:i+len(view)].copy_(staging[:len(view)])
        del host
    order=np.random.default_rng(17); epochs=[]
    for epoch in range(6):
        indices=torch.from_numpy(order.permutation(n)); total={k:torch.zeros((),device=device) for k in keys}
        for i in range(0,n,FIT_BATCH):
            sub=indices[i:i+FIT_BATCH]; ids=sub.to(device); x=devicebuf[:len(sub)]
            if bank is None:
                torch.index_select(host,0,sub,out=staging[:len(sub)])
                x.copy_(staging[:len(sub)])
            else: torch.index_select(bank,0,ids,out=x)
            f,m=target.index_select(1,ids)
            for k,gate in models.items():
                opt=opts[k];opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16): pred=gate(x).float()
                loss=F.binary_cross_entropy_with_logits(pred[:,0],f,weight=1+3*m)+F.binary_cross_entropy_with_logits(pred[:,1],m)
                if k in hard:
                    term=F.binary_cross_entropy_with_logits(pred[:,2],hard[k][ids],reduction="none")
                    loss=loss+(term*f).sum()/f.sum().clamp_min(1)
                torch._assert_async(torch.isfinite(loss),"Nonfinite fitted gate loss")
                loss.backward();opt.step();schedules[k].step()
                total[k]+=loss.detach()*len(ids)
        epochs.append({k:float(value/n) for k,value in total.items()})
    for gate in models.values(): gate.eval().requires_grad_(False)
    return models,dict(windows=n,fg=int(fg.sum()),mass=int(mass.sum()),gap_medians=cutoffs,epochs=epochs,
                       lr=.002,batch=FIT_BATCH,seed=17,gate_parameters=58371,
                       objective="Voronoi fg BCE weighted 1+3*mass + mass BCE + E2-only fg-conditional hard BCE",
                       feature_bank="cuda" if bank is not None else "host_bfloat16")


def calibration_scores(models,shards,cache,device):
    import torch
    from models_iter2 import route_scores
    output={k:[] for k in models}
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        for sh in shards:
            count=len(sh["coords"])
            native=torch.from_file(str(cache/(sh["case"]+".bin")),shared=False,size=count*math.prod(WIDTH),dtype=torch.bfloat16).view(count,*WIDTH)
            for chunk in native.split(WINDOW_BATCH):
                h=chunk.to(device)
                for k,gate in models.items():
                    raw=gate(h).float()
                    fg,mass,hard=raw.sigmoid().unbind(1); keep,deep=route_scores(raw)
                    output[k].append(torch.stack((keep,deep,fg,mass,hard),dim=1).cpu().numpy())
    return {k:np.concatenate(rows) for k,rows in output.items()}


def summarize_calibration(scores,shards):
    from models_iter2 import select_thresholds
    from sklearn.metrics import roc_auc_score
    n=len(scores)
    if n!=2868: raise ValueError("Calibration must use 2,868 locked training-fold windows")
    items=[(r,i) for r in shards for i in range(len(r["coords"]))]
    def stack(key): return np.concatenate([x[key] for x in shards])
    p,deep,_,_,hard_prob=scores.T
    protected=stack("protected").astype(bool)
    values={}
    for key in ("whole","core","voronoi"):
        fg=stack(key+"_fg")>0; mass=stack(key+"_mass")>0
        if key=="voronoi":
            # Shells always stay. Allocate the empirical percentile budget only among redundant windows.
            free=~protected
            tau=select_thresholds(p[free],fg[free],mass[free])
        else: tau=select_thresholds(p,fg,mass,core=key=="core")
        tentative=p<tau
        skipped=tentative & ~protected
        empty=~(stack("whole_fg")>0)
        recall_fg,recall_mass=(990,992) if key=="core" else (995,998)
        pool=~protected if key=="voronoi" else np.ones(n,dtype=bool)
        bounds={}
        for target,truth,recall in (("fg",fg,recall_fg),("mass",mass,recall_mass)):
            selected=p[truth&pool]
            allowed=int(len(selected))*(1000-recall)//1000
            ordered=np.sort(selected)
            bounds[target]=dict(recall_target=recall/1000,positive_windows=len(selected),
                                  allowed_misses=allowed,order_statistic_1based=allowed+1,
                                  bound=float(ordered[allowed]),ties_at_bound=int(np.sum(selected==ordered[allowed])))
            if int(np.sum(skipped&truth&pool))>allowed:
                raise AssertionError("Fitted calibration fails its prespecified recall bound")
        def lowest(mask,limit):
            ids=np.flatnonzero(mask)
            stable=ids[np.argsort(p[ids],kind="stable")[:limit]]
            return [dict(case_id=items[i][0]["case"],coord_start=items[i][0]["coords"][items[i][1]],p_non_bg=float(p[i]),
                         ties=int(np.count_nonzero(p[mask]==p[i])),protected=bool(protected[i]),skipped=bool(skipped[i]),
                         whole_fg_voxels=int(items[i][0]["whole_fg"][items[i][1]]),whole_mass_voxels=int(items[i][0]["whole_mass"][items[i][1]]),
                         voronoi_fg_voxels=int(items[i][0]["voronoi_fg"][items[i][1]]),voronoi_mass_voxels=int(items[i][0]["voronoi_mass"][items[i][1]])) for i in stable]
        values[key]=dict(tau_bg=tau,positive_windows=int(fg.sum()),masses_windows=int(mass.sum()),
                         fg_misses=int((fg&skipped).sum()),mass_misses=int((mass&skipped).sum()),
                         raw_pre_shell_fg_misses=int((fg&tentative).sum()),raw_pre_shell_mass_misses=int((mass&tentative).sum()),
                         order_bounds=bounds,empty_window_skip_recall_selected_definition=float(skipped[~fg].mean()),
                         skipped=int(skipped.sum()),raw_skips_before_shell=int(tentative.sum()),shell_saves=int((tentative&protected).sum()),
                         shell_windows=int(protected.sum()),empty_window_skip_recall=float(skipped[empty].mean()),
                         fg_auroc=float(roc_auc_score(fg,p)),mass_auroc=float(roc_auc_score(mass,p)),
                         lowest_15_fg=lowest(fg,15),lowest_10_mass=lowest(mass,10))
    fg=stack("voronoi_fg")>0
    values["tau_deep"]=float(np.quantile(deep[fg],.55))
    values["deep_selection"]="55th percentile of deep score on GT Voronoi foreground, same across E2 calibration arms"
    return values


def run():
    import torch
    import fast_val as fv
    from gate_fit_iter2 import gate_data
    from reaudit_runtime import ROOT,atomic_json,file_sha,utc
    from sklearn.metrics import roc_auc_score
    start=time.monotonic();torch.set_num_threads(2);torch.manual_seed(17)
    device=torch.device("cuda",0)
    if torch.cuda.device_count()!=1: raise RuntimeError("Require one admitted CUDA device")
    torch.cuda.set_device(device)
    data,splits=gate_data(fv)
    unit=json.loads((ROOT/"unit_tests_reaudit.json").read_text())
    if unit["status"]!="complete" or unit["split"]!=splits: raise RuntimeError("Real geometry admission missing")
    source_files={Path(__file__).name:file_sha(__file__),"voronoi_150ep.py":file_sha(Path(__file__).with_name("voronoi_150ep.py"))}
    report=dict(status="running",started_utc=utc(),splits=splits,source_files=source_files,fit={})
    thresholds={}
    for arm in FITS:
        net,source=endpoint(arm,device)
        with torch.inference_mode(),fv.sdpa_scope("flash"),torch.autocast("cuda",dtype=torch.bfloat16):
            _,_,ref_image,_,_=fv.read_case(data,splits["gate_train"][0],True)
            ref_vol,ref_coords,_=fv.pad_and_steps(ref_image,device)
            example=torch.stack([ref_vol[fv.region(c)] for c in ref_coords[:2]])
            if arm=="E2":
                full=net.fixed(example,16)
                alternate,ids=net.route(example,tau_bg=0.,tau_deep=-float("inf"),shallow_depth=12)
                assert ids.eq(2).all()
            else:
                full=net(example)
                alternate=s0_finish(net,*s0_prefix(net,example))
            max_diff=float((full.float()-alternate.float()).abs().max())
            if max_diff!=0.: raise RuntimeError(f"{arm} full-path equality failed: max abs diff {max_diff}")
            del example,ref_image,ref_vol,full,alternate
        compiled_prefix(net,arm)
        key=hashlib.sha256(json.dumps({"sources":source_files,"arm":arm,"endpoint":source["sha256"],"split":unit["hash_split"]},sort_keys=True).encode()).hexdigest()
        cache=ROOT/"gate_cache"/(arm+"-"+source["sha256"]+"-"+key[:16]);cache.mkdir(parents=True,exist_ok=True)
        rows={}
        with torch.inference_mode(),fv.sdpa_scope("flash"),torch.autocast("cuda",dtype=torch.bfloat16):
            for group in ("gate_train","gate_calibration"):
                rows[group]=[]
                for case in splits[group]:
                    sh=get_shard(net,arm,source,case,data,cache,key,group=="gate_train",device)
                    rows[group].append(sh)
                    atomic_json(ROOT/"gate_fit_150ep.progress.json",dict(arm=arm,stage=group,patients=len(rows[group]),total=len(splits[group]),elapsed_s=time.monotonic()-start))
        train,cal=rows["gate_train"],rows["gate_calibration"]
        gates,train_report=fit(train,cache,FITS[arm],device)
        post_fit_diff=None
        if arm=="E2":
            from models_iter2 import route_scores
            with torch.inference_mode(),fv.sdpa_scope("flash"),torch.autocast("cuda",dtype=torch.bfloat16):
                _,_,image,_,_=fv.read_case(data,splits["gate_train"][0],True)
                vol,coordinates,_=fv.pad_and_steps(image,device)
                ct=torch.stack([vol[fv.region(c)] for c in coordinates[:2]])
                state=net.prefix(ct)
                p_non_bg,difficulty=route_scores(gates["gap12"](state[0].to(torch.bfloat16)))
                force=(p_non_bg>=0.).long()*(1+(difficulty>=-float("inf")).long())
                assert force.eq(2).all()
                routed=net.route_state(state,force,shallow_depth=12)
                fixed=net.fixed(ct,16)
                post_fit_diff=float((fixed.float()-routed.float()).abs().amax())
                if post_fit_diff!=0.:raise ValueError("Fitted all-L16 real-window logits differ")
                del image,vol,ct,state,fixed,routed
        cal_scores=calibration_scores(gates,cal,cache,device)
        thresholds[arm]={k:summarize_calibration(sc,cal) for k,sc in cal_scores.items()}
        if arm=="E2":
            mask=np.concatenate([r["voronoi_fg"] for r in cal])>0
            calibration_gap={k:np.concatenate([r[k] for r in cal])[mask] for k in ("gap8","gap12")}
            for k,sc in cal_scores.items():
                thresholds[arm][k]["hard_ranking_auroc"]={g:float(roc_auc_score(gap>train_report["gap_medians"][g],sc[mask,4])) for g,gap in calibration_gap.items()}
            proof=frozen_proof(net,source)
            atomic_json(ROOT/"backbone_186_sha256.json",proof)
        weight_path=ROOT/("gates_150ep_"+arm+".pt")
        atomic_model(weight_path,{k:{n:v.detach().cpu() for n,v in m.state_dict().items()} for k,m in gates.items()})
        report["fit"][arm]=dict(checkpoint=source,full_path_max_abs_difference=max_diff,full_path_test_case=splits["gate_train"][0],
                                cache=str(cache),immutable_cache_key=key,optimization=train_report,
                                weights_path=str(weight_path),weights_sha256=file_sha(weight_path),cal_windows=sum(len(s["coords"]) for s in cal),
                                calibration_scores_sha256={k:hashlib.sha256(sc.tobytes()).hexdigest() for k,sc in cal_scores.items()})
        if arm=="E2":report["fit"][arm].update(unchanged_non_gate_tensors=len(proof),per_tensor_sha256=file_sha(ROOT/"backbone_186_sha256.json"),
                                               fitted_gate_all_L16_real_window_max_abs_diff=post_fit_diff)
        # Export scores without patient text. Each row shares the same score for all three label definitions.
        for k,scores in cal_scores.items():
            out=[]
            for (sh,i),sc in zip(((r,i) for r in cal for i in range(len(r["coords"]))),scores):
                out.append([sh["case"],sh["coords"][i],*map(float,sc),bool(sh["protected"][i]),
                            *[int(sh[j][i]) for j in ("whole_fg","whole_mass","core_fg","core_mass","voronoi_fg","voronoi_mass")]])
            atomic_json(ROOT/("cal_scores_"+arm+"_"+k+".json"),dict(columns=["case_id","coord_start","p_non_bg","p_deep","p_fg","p_mass","p_hard","protected","whole_fg","whole_mass","core_fg","core_mass","voronoi_fg","voronoi_mass"],rows=out))
        del net,gates,train,cal,rows,cal_scores
        gc.collect();torch.cuda.empty_cache()
    stats=ROOT/"calibration_order_statistics.json"
    atomic_json(stats,dict(status="complete",cases=splits["gate_calibration"],windows=2868,seed=17,results=thresholds))
    report.update(status="complete",ended_utc=utc(),elapsed_s=time.monotonic()-start,calibration=thresholds,
                  calibration_order_statistics_sha256=file_sha(stats))
    atomic_json(ROOT/"gate_fit_150ep.json",report)


if __name__=="__main__":
    from reaudit_runtime import bootstrap
    bootstrap()
    from bench_clean import compile_policy
    with compile_policy():
        run()
