"""Frozen 150-epoch interleaved evaluation and separately attestable route-matched timing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import threading
import time

import numpy as np

POLICIES=("S0_Fixed_L16","S0_L6_Gate_Skip","E2_Fixed_L16","E2_Fixed_L12","E2_Fixed_L8",
          "E2_Skip_Only","E2_Depth_Only","E2_Three_Tier_Voronoi","E2_Equal_Budget_Random","E2_Three_Tier_Whole")
PRIMARY="E2_Three_Tier_Voronoi"
RANDOM="E2_Equal_Budget_Random"
FIXED="E2_Fixed_L16"
BATCH=8
SEED=17


class Hardware:
    def __init__(self,uuid):
        self.uuid=uuid.lower().removeprefix("gpu-")
        self.pid=os.getpid();self.pgid=os.getpgrp();self.stop=threading.Event();self.lock=threading.Lock()
        self.samples=0;self.seen=set();self.owned=set();self.failures=[];self.transitions=[]
    def sample(self):
        try:
            out=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits"],
                                        text=True,timeout=5)
            observed={int(pid.strip()) for line in out.splitlines() if line.strip()
                      for guid,pid in [line.split(",",1)] if guid.strip().lower().removeprefix("gpu-")==self.uuid}
            owned=set()
            for pid in observed:
                try:
                    if pid==self.pid or os.getpgid(pid)==self.pgid:owned.add(pid)
                except (ProcessLookupError,PermissionError):
                    pass  # An observed short-lived or inaccessible PID remains external.
            pids=sorted(observed-owned)
            with self.lock:
                self.samples+=1;self.seen.update(pids);self.owned.update(owned)
                if not self.transitions or self.transitions[-1]["other_compute_pids"]!=pids:
                    self.transitions.append(dict(monotonic=time.monotonic(),other_compute_pids=pids))
        except Exception as exc:
            with self.lock:self.failures.append(type(exc).__name__)
    def loop(self):
        while not self.stop.wait(.45):self.sample()
    def __enter__(self):
        self.sample();self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
        return self
    def __exit__(self,*a):
        self.stop.set();self.thread.join();self.sample()
    def evidence(self):
        with self.lock:return dict(uuid=self.uuid,own_pid=self.pid,own_process_group=self.pgid,owned_compute_pids=sorted(self.owned),
                                    other_compute_pids=sorted(self.seen),
                                    polls=self.samples,transitions=list(self.transitions),errors=list(self.failures))
    def verify(self):
        state=self.evidence()
        if state["other_compute_pids"] or state["errors"]: raise RuntimeError("Exclusive timing lost; see hardware trace")


def eqbudget(primary,case_index):
    primary=np.asarray(primary,dtype=np.uint8)
    rng=np.random.default_rng([SEED,case_index])
    positive=np.flatnonzero(primary)
    out=primary.copy();out[positive]=rng.permutation(primary[positive])
    assert np.array_equal(out==0,primary==0) and np.array_equal(np.bincount(out,minlength=3),np.bincount(primary,minlength=3))
    return out


def tier_ids(name,keep,deep,shell,calibration):
    """No validation labels enter routing. Shell protection applies to every skip-capable arm."""
    import torch
    source="whole" if name=="E2_Three_Tier_Whole" else "voronoi"
    kept=(keep>=calibration[source]["tau_bg"])|shell
    if name in ("E2_Skip_Only","S0_L6_Gate_Skip"): return kept.long()*2
    if name=="E2_Depth_Only": return 1+(deep>=calibration["tau_deep"]).long()
    return kept.long()*(1+(deep>=calibration["tau_deep"]).long())


class Paths:
    def __init__(self,device,gate_report):
        import torch
        from gate_fit_150ep import endpoint,s0_finish,compiled_prefix
        from models_iter2 import PreCodaGateV2
        from reaudit_runtime import file_sha
        self.nets={};self.gates={};self.prefix={};self.ends={}
        for arm,key in (("E2","gap12"),("S0","skip")):
            net,source=endpoint(arm,device)
            row=gate_report["fit"][arm]
            if source["sha256"]!=row["checkpoint"]["sha256"] or file_sha(row["weights_path"])!=row["weights_sha256"]:
                raise ValueError("Endpoint/gate provenance differs from the locked calibration")
            gate=PreCodaGateV2()
            gate.load_state_dict(torch.load(row["weights_path"],map_location="cpu",weights_only=True)[key],strict=True)
            self.gates[arm]=gate.to(device).eval().requires_grad_(False)
            self.nets[arm]=net
            self.prefix[arm]=compiled_prefix(net,arm)
            self.ends[arm]={}
            for depth in ((8,12,16) if arm=="E2" else (16,)):
                fn=partial(net.finish,depth=depth) if arm=="E2" else partial(s0_finish,net)
                self.ends[arm][depth]=torch.compile(fn,dynamic=True,fullgraph=True,options={"triton.cudagraphs":False})
        self.cal={a:gate_report["calibration"][a][k] for a,k in (("E2","gap12"),("S0","skip"))}
    def finish(self,arm,st,depth):
        import torch
        x,rope,grid=st
        for dim in range(1,x.ndim):torch._dynamo.mark_static(x,dim)
        if rope is not None:torch._dynamo.mark_static(rope)
        return self.ends[arm][depth](x,rope,grid)
    def split(self,arm,st,ids):
        import torch
        from clean_models import subset_rope
        h,rope,grid=st
        out=None
        for tier,depth in ((1,12),(2,16)):
            idx=(ids==tier).nonzero(as_tuple=True)[0]
            if not len(idx):continue
            if len(idx)==len(h):return self.finish(arm,st,depth)
            z=self.finish(arm,(h.index_select(0,idx),subset_rope(rope,idx,len(h)),grid),depth)
            if out is None:out=z.new_full((len(h),3,*z.shape[2:]),-8.)
            out.index_copy_(0,idx,z)
        return out if out is not None else h.new_full((len(h),3,*(8*s for s in grid)),-8.)
    def predict(self,name,x,shell,random_ids=None):
        import torch
        from models_iter2 import route_scores
        arm="S0" if name.startswith("S0") else "E2"
        st=self.prefix[arm](x)
        if "_Fixed_L" in name:
            depth=int(name.rsplit("L",1)[1])
            return self.finish(arm,st,depth),torch.full((len(x),),2 if depth==16 else 1,device=x.device,dtype=torch.long)
        p,d=route_scores(self.gates[arm](st[0].to(torch.bfloat16)))
        ids=tier_ids(name,p,d,shell,self.cal[arm])
        if name==RANDOM:
            if random_ids is None:raise ValueError("Per-case budget missing")
            torch._assert_async(((random_ids==0)==(ids==0)).all(),"Random skip mask differs from real learned decisions")
            ids=random_ids
        return self.split(arm,st,ids),ids


def warm(paths,fv,dev):
    import torch
    out=[]
    for n in range(1,BATCH+1):
        begin=time.monotonic();x=torch.zeros(n,1,*fv.PATCH,device=dev)
        for arm in ("S0","E2"):
            st=paths.prefix[arm](x);paths.gates[arm](st[0].to(torch.bfloat16))
            for d in paths.ends[arm]:paths.finish(arm,st,d)
            if n>1:
                for code in ((1,2) if arm=="E2" else (2,)):
                    ids=torch.full((n,),code,device=dev,dtype=torch.long);ids[-1]=0
                    paths.split(arm,st,ids)
            if arm=="E2" and n==2:
                fixed=paths.finish(arm,st,16)
                all_deep=paths.split(arm,st,torch.full((n,),2,device=dev,dtype=torch.long))
                if not torch.equal(fixed,all_deep):raise AssertionError("Compiled all-L16 path changed predictions")
        torch.cuda.synchronize(dev);out.append(dict(batch=n,seconds=time.monotonic()-begin))
    return out


def random_reference(paths,case,idx,data,fv,dev,grid):
    import torch
    from models_iter2 import route_scores
    _,_,image,_,_=fv.read_case(data,case,True)
    v,coords,_=fv.pad_and_steps(image,dev)
    if tuple(coords)!=grid.coords:raise ValueError("Prepass window list changed")
    sh=torch.as_tensor(grid.protected,device=dev);ids=[]
    for i in range(0,len(coords),BATCH):
        x=torch.stack([v[fv.region(c)] for c in coords[i:i+BATCH]])
        h,_,_=paths.prefix["E2"](x)
        p,d=route_scores(paths.gates["E2"](h.to(torch.bfloat16)))
        ids.append(tier_ids(PRIMARY,p,d,sh[i:i+len(x)],paths.cal["E2"]))
    primary=torch.cat(ids).cpu().numpy().astype(np.uint8)
    return primary,eqbudget(primary,idx)


def run_case(paths,name,case,data,fv,dev,gauss,geometry,transfer,grid,random_ids,sentinel=False):
    import torch
    from bench_clean import blend_window
    from e1_eval import seconds,event
    began=time.perf_counter()
    _,props,image,_,read_s=fv.read_case(data,case,True)
    volume,coords,revert=fv.pad_and_steps(image,dev)
    if tuple(coords)!=grid.coords:raise RuntimeError("Interleaved physical coordinate list differs")
    begin=event(torch)
    shape=volume.shape[1:]
    canvas=torch.zeros((3,*shape),dtype=gauss.dtype,device=dev);counts=torch.zeros(shape,dtype=gauss.dtype,device=dev)
    sh=torch.as_tensor(grid.protected,device=dev)
    random_gpu=torch.as_tensor(random_ids,dtype=torch.long,device=dev) if name==RANDOM else None
    ids=[]
    for i in range(0,len(coords),BATCH):
        part=coords[i:i+BATCH]
        ct=torch.stack([volume[fv.region(c)] for c in part])
        z,route=paths.predict(name,ct,sh[i:i+len(part)],None if random_gpu is None else random_gpu[i:i+len(part)])
        if tuple(z.shape)!=(len(part),3,*fv.PATCH):raise ValueError("Bad inference tensor shape")
        ids.append(route)
        for j,c in enumerate(part):blend_window(canvas,counts,fv.region(c),z[j],gauss)
    logits=canvas.div_(counts)[(slice(None),*revert)];end=event(torch)
    restored=fv.copy_for_export(logits,props,geometry,dev,transfer,"gpu")
    host,_,ready=restored["native"];ready.synchronize()
    wall=time.perf_counter()-began
    return host,props,torch.cat(ids).cpu().numpy().astype(np.uint8),dict(infer_and_restore_wall_s=wall,gpu_model_s=seconds((begin,end)),
             data_read_s=read_s,restore_gpu_s=seconds(restored["restore_events"])),(logits.cpu().numpy() if sentinel else None)


def sentinel_stats(logits,seg,grid,case,props,geometry):
    import torch
    import pilot_runner as pilot
    from reaudit_step2_safety import tumor_points
    pre=seg[tuple(slice(a,b) for a,b in grid.valid)]
    ref,_,_=pilot._native_label(pilot.DROOT/"kits23/dataset"/case/"segmentation.nii.gz")
    geo=pilot.native_restore_geometry(*geometry[:3],props)
    native_axes=[pilot._native_coordinates(n,m,d==geo["separate_axis"],torch.device("cpu"))
                 for d,(n,m) in enumerate(zip(pre.shape,geo["target_shape"]))]
    def desc(array):
        return [dict(channel=c,region=("kidney_and_masses","masses","tumor")[c],mean=float(a.mean(dtype=np.float64)),
                     q01_q10_q50_q90_q99=np.quantile(a.astype(np.float32),[.01,.1,.5,.9,.99]).tolist())
                for c,a in enumerate(array)]
    result={}
    for label,name in ((2,"GT_tumor"),(3,"GT_cyst")):
        points,_=tumor_points(ref==label)
        orig=points[:,np.argsort(geo["transpose_backward"])]-np.asarray(geo["bbox"])[:,0]
        valid=np.all((orig>=0)&(orig<np.asarray(geo["target_shape"])),axis=1);dest=orig[valid]
        vals=np.zeros((3,len(dest)),np.float64)
        for comb in itertools.product(*native_axes):
            idx=tuple(i.numpy()[dest[:,d]] for d,(i,_) in enumerate(comb))
            term=logits[(slice(None),*idx)].astype(np.float64)
            for d,(_,w) in enumerate(comb):
                if w is not None:term*=w.numpy()[dest[:,d]]
            vals+=term
        # Native _native_score_slab accumulates FP64, then casts to FP32 and back to the blended input's FP16.
        vals=vals.astype(np.float32).astype(logits.dtype)
        result[name]=dict(preprocessed_n=int((pre==label).sum()),native_n=len(points),outside_native_crop=int((~valid).sum()),
                          input_logit_dtype=str(logits.dtype),native_logit_dtype=str(vals.dtype),
                          preprocessed_channels=desc(logits[:,pre==label]),native_channels=desc(vals))
    return result


def paired(rows,names):
    from scipy.stats import wilcoxon
    result={}
    for name in names:
        for other in (FIXED,RANDOM,"S0_Fixed_L16"):
            if other==name:continue
            entry={}
            for label in ("mean_fg_dice","tumor"):
                def val(k):
                    return np.asarray([r[k]["metrics"]["mean_fg_dice"] if label=="mean_fg_dice"
                                       else r[k]["metrics"]["regions"]["tumor"]["dice"] for r in rows])
                delta=100*(val(name)-val(other))
                rng=np.random.default_rng(SEED); boots=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
                entry[label]=dict(mean_pp=float(delta.mean()),median_pp=float(np.median(delta)),ci95_pp=np.quantile(boots,[.025,.975]).tolist(),
                                  wins=int(np.sum(delta>0)),ties=int(np.sum(delta==0)),losses=int(np.sum(delta<0)),
                                  wilcoxon_p=float(wilcoxon(delta).pvalue) if np.any(delta!=0) else 1.)
            result[name+"_minus_"+other]=entry
    return result


def aggregate(cases):
    import pilot_runner as pilot
    from e1_eval import aggregate_background
    summaries={}
    for name in POLICIES:
        r={c:x["policies"][name] for c,x in cases.items()};clinical=pilot.aggregate_case_metrics({c:x["metrics"] for c,x in r.items()})
        totals={k:sum(x["timing"][k] for x in r.values()) for k in next(iter(r.values()))["timing"]}
        stats={}
        for space in ("preprocessed","native"):
            keys=("gt_tumor_voxels","gt_tumor_voxels_uncovered","gt_tumor_gaussian_retained","gt_tumor_gaussian_full","valid_voxels","kept_covered_voxels")
            stats[space]={k:sum(x["safety"][space][k] for x in r.values()) for k in keys}
            st=stats[space];st["tumor_gaussian_retention_ratio"]=st["gt_tumor_gaussian_retained"]/st["gt_tumor_gaussian_full"]
            st["kept_voxel_fraction"]=st["kept_covered_voxels"]/st["valid_voxels"]
            worst=[(x["safety"][space]["worst_tumor_cc"]["ratio"],c,x["safety"][space]["worst_tumor_cc"]) for c,x in r.items() if x["safety"][space]["worst_tumor_cc"]]
            if worst:
                _,c,v=min(worst,key=lambda x:(x[0],x[1]));st["worst_tumor_cc"]=dict(case_id=c,**v)
        all_g=sum(x["safety"]["physical_all_gaussian"] for x in r.values())
        stats["overall_valid_gaussian_retention_ratio"]=sum(x["safety"]["physical_kept_gaussian"] for x in r.values())/all_g
        counts={k:sum(x["window_counts"][k] for x in r.values()) for k in ("skip","L8","L12","L16","total")}
        if counts["total"]!=9949 or counts["total"]!=sum(v for k,v in counts.items() if k!="total"):raise ValueError("Window count mismatch")
        zero=int(clinical["zero_overlap_tumor_cases"]);low=sum(x["metrics"]["regions"]["tumor"]["dice"]<.1 for x in r.values())
        summaries[name]=dict(clinical=clinical,background=aggregate_background(r),timing=totals,safety=stats,window_counts=counts,
                              mean_fg_dice=clinical["mean_fg_dice"],tumor_dice=clinical["regions"]["tumor"]["dice"],
                              zero_overlap_tumor_cases=zero,below_10pct_tumor_cases=low,
                              passes_safety=zero<=3 and low<=4 and all(stats[d]["gt_tumor_voxels_uncovered"]==0 for d in ("preprocessed","native")))
    return summaries


def compressed_native(directory,name,host):
    import blosc2
    pred=host.numpy()
    p=directory/(name+".labels.blosc")
    tmp=p.with_suffix(".partial")
    packed=blosc2.compress2(pred,codec=blosc2.Codec.ZSTD,clevel=1,typesize=1,nthreads=1)
    tmp.write_bytes(packed);os.replace(tmp,p)


def run(timing):
    import torch
    import blosc2
    import fast_val as fv
    import evaluate as historic
    import pilot_runner as pilot
    from bench_clean import score
    from gate_fit_iter2 import gate_data
    from reaudit_runtime import ROOT,GLOBAL_PAUSE,atomic_json,file_sha,utc
    from reaudit_step2_safety import Safety,array_sha
    from voronoi_150ep import Grid
    from torch._dynamo.utils import counters
    if torch.cuda.device_count()!=1:raise RuntimeError("Benchmark needs one admitted physical GPU")
    dev=torch.device("cuda",0);torch.cuda.set_device(dev)
    torch.manual_seed(SEED);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=False
    if hasattr(torch._dynamo.config,"recompile_limit"):torch._dynamo.config.recompile_limit=max(128,torch._dynamo.config.recompile_limit)
    if timing and not GLOBAL_PAUSE.is_file():raise RuntimeError("Pure timing requires the global I/O pause")
    gate_path=ROOT/"gate_fit_150ep.json";unit_path=ROOT/"unit_tests_reaudit.json"
    gate=json.loads(gate_path.read_text());unit=json.loads(unit_path.read_text())
    data,split=gate_data(fv)
    if gate["status"]!="complete" or unit["status"]!="complete" or split!=gate["splits"] or split!=unit["split"]:
        raise RuntimeError("Incomplete or mismatched frozen calibration/geometry")
    order=fv.workload_order(split["validation"],data); names=list(POLICIES);random.Random(SEED).shuffle(names)
    if len(order)!=98 or set(order)!=set(split["validation"]):raise RuntimeError("Wrong held-out cohort")
    parent=Path(__file__).parent
    protocol=dict(policies=list(POLICIES),rotation=names,order=order,seed=SEED,batch=BATCH,views=1,step=.5,
                  gate_sha256=file_sha(gate_path),unit_sha256=file_sha(unit_path),checkpoint_sha256={k:r["checkpoint"]["sha256"] for k,r in gate["fit"].items()},
                  runner_sha256=file_sha(__file__),safety_sha256=file_sha(parent/"reaudit_step2_safety.py"),
                  gate_code_sha256=file_sha(parent/"gate_fit_150ep.py"),voronoi_sha256=file_sha(parent/"voronoi_150ep.py"),
                  latency="Same physical read -> compaction/gate -> Gaussian blend -> native restoration -> synchronized host prediction; separate CUDA model events",
                  coverage="Union of retained physical footprints on padded valid voxels. Native union uses exactly positive official reconstruction-kernel support, original crop and inverse permutation. Independent Gaussian sums use the real FP16 kernel, accumulated in FP32, and are audited separately from segmentation TP.",
                  predicted_labels="Per-case native predictions are lossless uint8 ZSTD/Blosc; coverage masks are exact rectilinear binary masks on both grids.",
                  random_permutation="Locked per-case primary skip mask and counts, numpy default_rng([17, case_index]); independent untimed prepass in both runs")
    if gate["source_files"]["gate_fit_150ep.py"]!=protocol["gate_code_sha256"] or gate["source_files"]["voronoi_150ep.py"]!=protocol["voronoi_sha256"]:
        raise RuntimeError("Gate/calibration code differs from frozen provenance")
    expected_path=ROOT/"Wave3_150ep_SameCkpt_Bench.json"
    if timing:
        expected=json.loads(expected_path.read_text())
        if expected["status"]!="complete" or expected["protocol"]!=protocol: raise RuntimeError("Pure timing protocol differs from prior same-checkpoint run")
    uuid=str(torch.cuda.get_device_properties(dev).uuid)
    report=dict(status="running",started_utc=utc(),protocol=protocol,exclusive_hardware=False,speed_gate_status="NOT_CERTIFIED_NON_EXCLUSIVE")
    mode="exclusive_timing" if timing else "bench_150ep"
    paths=Paths(dev,gate)
    geom=historic.plans(fv);gauss=fv.gaussian(dev);g_cpu=gauss.float().cpu().numpy()
    stream=torch.cuda.Stream(device=dev)
    cases={};times={k:[] for k in POLICIES}
    if not timing:
        pilot._surface_impl();pilot._diameters()
    hardware=Hardware(uuid)
    progress=ROOT/(mode+".progress.json")
    try:
        with hardware,torch.inference_mode(),fv.sdpa_scope("flash"),torch.autocast("cuda",dtype=torch.bfloat16),ThreadPoolExecutor(max_workers=2) as pool:
            if timing:hardware.verify()
            report["warmup"]=warm(paths,fv,dev)
            before=int(counters["stats"]["unique_graphs"])
            for idx,case in enumerate(order):
                if timing:
                    hardware.verify()
                    if not GLOBAL_PAUSE.exists(): raise RuntimeError("Global I/O pause disappeared")
                rowmeta=unit["cases"][case]
                _,props,_,_,_=fv.read_case(data,case,False)
                coords=list(itertools.product(*rowmeta["axes"]))
                shape=tuple(rowmeta["padded"]);valid=tuple(slice(*ab) for ab in rowmeta["valid"])
                grid=Grid.build(coords,shape,valid)
                primary,random_ids=random_reference(paths,case,idx,data,fv,dev,grid)
                gdir=ROOT/"step2_cases"/case
                if not timing:
                    gdir.mkdir(parents=True,exist_ok=True)
                    raw=np.asarray(blosc2.open(str(data/(case+"_seg.b2nd")),mode="r")[:])
                    seg,seg_coords,seg_rev=fv.pad_and_steps(torch.from_numpy(np.ascontiguousarray(raw)),torch.device("cpu"))
                    if tuple(seg_coords)!=grid.coords or tuple(s.indices(p) for s,p in zip(seg_rev,shape))!=tuple(s.indices(p) for s,p in zip(valid,shape)):
                        raise ValueError("Scoring grid differs from the locked geometry")
                    seg=seg[0].numpy();safe=Safety(grid,seg,props,geom,case,g_cpu);maps={}
                prior=json.loads((gdir/"case.json").read_text()) if timing else None
                rotate=names[idx%len(names):]+names[:idx%len(names)]
                jobs={};records={};clock={}
                for name in rotate:
                    is_sentinel=case=="case_00417" and name in ("E2_Fixed_L8","E2_Fixed_L12","E2_Fixed_L16") and not timing
                    host,props,ids,elapsed,logits=run_case(paths,name,case,data,fv,dev,gauss,geom,stream,grid,random_ids,is_sentinel)
                    if name==PRIMARY and not np.array_equal(ids,primary): raise AssertionError("Primary prepass and actual route differ")
                    if name==RANDOM and not np.array_equal(ids,random_ids):raise AssertionError("Actual random assignment changed")
                    if np.any((ids==0)&grid.protected):raise AssertionError("Single-covered physical shell skipped")
                    pred_sha=array_sha(host.numpy());route_sha=array_sha(ids)
                    if timing:
                        anchor=prior["policies"][name]
                        if pred_sha!=anchor["native_prediction_sha256"] or route_sha!=anchor["route_sha256"]:
                            raise RuntimeError(f"Timing predictions or routes changed: {case} {name}")
                        clock[name]=dict(timing=elapsed,native_prediction_sha256=pred_sha,route_sha256=route_sha)
                    else:
                        s,lossless=safe.scan(ids)
                        mask_key=hashlib.sha256((ids!=0).tobytes()).hexdigest()
                        maps[mask_key]=lossless
                        counts=dict(total=len(ids),skip=int((ids==0).sum()),L8=int((ids==1).sum()) if name=="E2_Fixed_L8" else 0,
                                    L12=int((ids==1).sum()) if name!="E2_Fixed_L8" else 0,L16=int((ids==2).sum()))
                        details=dict(timing=elapsed,safety=s,window_counts=counts,route_ids=ids.tolist(),route_sha256=route_sha,
                                     native_prediction_sha256=pred_sha,native_prediction_shape=list(host.shape),native_prediction_file=name+".labels.blosc",
                                     native_prediction_dtype="uint8",coverage_mask_key=mask_key)
                        def work(k,m,properties,record,patient,output_dir):
                            compressed_native(output_dir,k,m)
                            return score(patient,m,properties,record)
                        jobs[name]=pool.submit(work,name,host,props,details,case,gdir)
                        if len(jobs)>=2:
                            oldest=next(iter(jobs));records[oldest]=jobs.pop(oldest).result()
                        if is_sentinel:
                            sentfile=ROOT/"case_00417_per_exit_forensics.json"
                            desc=json.loads(sentfile.read_text()) if sentfile.exists() else {}
                            desc[name]=sentinel_stats(logits,seg,grid,case,props,geom);desc["checkpoint_sha256"]=protocol["checkpoint_sha256"]["E2"]
                            atomic_json(sentfile,desc)
                    times[name].append(elapsed)
                    del host,logits
                if not timing:
                    for name,job in jobs.items():records[name]=job.result()
                    entry=dict(case=case,policy_order=rotate,coordinates=grid.coords,policies=records)
                    atomic_json(gdir/"coverage_masks.json",dict(encoding="C-order packed coarse rectilinear cells; cuts are exact integer coordinate boundaries",masks=maps))
                    atomic_json(gdir/"case.json",entry);cases[case]=entry
                    del safe,raw,seg,maps
                else:cases[case]=dict(case=case,policy_order=rotate,policies=clock)
                atomic_json(progress,dict(status="running",complete_cases=idx+1,window_count=int(sum(unit["cases"][k]["windows"] for k in order[:idx+1])),
                                          hardware=hardware.evidence(),new_compiled_graphs=int(counters["stats"]["unique_graphs"])-before))
            graphs=int(counters["stats"]["unique_graphs"])-before
            if timing:
                hardware.verify()
                if graphs:raise RuntimeError(f"New graph count during pure timing: {graphs}")
        report["hardware"]=hardware.evidence()
        report["other_compute_pids"]=report["hardware"]["other_compute_pids"]
        if timing:
            hardware.verify()
            report.update(route_and_native_prediction_hash_matches=98*len(POLICIES),cases=cases)
        else:
            policies=aggregate(cases);pairs=paired([cases[c]["policies"] for c in order],POLICIES)
            pf=pairs[PRIMARY+"_minus_"+FIXED];pr=pairs[PRIMARY+"_minus_"+RANDOM];p=policies[PRIMARY]
            report.update(policies=policies,paired_bootstrap_B10000=pairs,case_directory=str(ROOT/"step2_cases"),
             audits=dict(fg_drop_at_most_0p50_pp=pf["mean_fg_dice"]["mean_pp"]>=-.50,
                         tumor_drop_at_most_0p75_pp=pf["tumor"]["mean_pp"]>=-.75,passes_dual_grid_clinical_safety=p["passes_safety"],
                         difficulty_ranking=pr["tumor"]["mean_pp"]>=.40 and pr["tumor"]["ci95_pp"][0]>0))
        timing_totals={k:{m:sum(r[m] for r in vals) for m in vals[0]} for k,vals in times.items()}
        p=timing_totals[PRIMARY];s0=timing_totals["S0_Fixed_L16"];skip=timing_totals["E2_Skip_Only"]
        report.update(status="complete",ended_utc=utc(),cases_complete=98,total_physical_windows=9949,interleaved_policy_count=10,
                      new_compiled_graphs_during_timing=graphs,timing=timing_totals,internally_clean_timing=timing and not graphs,
                      measured_speed_ratios=dict(gpu_vs_S0=s0["gpu_model_s"]/p["gpu_model_s"],e2e_vs_S0=s0["infer_and_restore_wall_s"]/p["infer_and_restore_wall_s"],
                                                 skip_only_e2e_vs_three_tier=skip["infer_and_restore_wall_s"]/p["infer_and_restore_wall_s"]))
        atomic_json(ROOT/("exclusive_timing.json" if timing else "Wave3_150ep_SameCkpt_Bench.json"),report)
    except Exception as exc:
        atomic_json(ROOT/(mode+".error.json"),dict(status="failed",error=str(exc),hardware=hardware.evidence(),completed_cases=len(cases)))
        raise


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--timing-only",action="store_true")
    opt=cli.parse_args()
    from reaudit_runtime import bootstrap
    bootstrap()
    from bench_clean import compile_policy
    with compile_policy():run(opt.timing_only)
