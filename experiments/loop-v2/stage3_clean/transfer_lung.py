"""Train on seeded Task06 patches, then score 13 complete held-out scans in native geometry."""
import hashlib
import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from clean_models import build_clean
from e1_models import build
from pilot_runner import _surface_impl
from safetensors.torch import load_file
from train_clean import gate_objective
from transfer_data import BASE, CACHE, OUT, SEED, bounds, patch, patient_split, plan, prepare, volume, windows, write_json

WIDTH = 160
UPDATES = 1500
BATCH = 4
NSD_MM = 2.


def model_for(arm):
    torch.manual_seed(SEED)
    if arm=="E2":
        path=OUT.parent/"E2_Clean/aligned.safetensors"
        net=build_clean(bridges=False)
        net.load_state_dict(load_file(str(path)),strict=True)
    else:
        net=build(arm,"cpu",initialization=(arm=="S2a"))
        path=BASE/"stage2/S2a/aligned.safetensors" if arm=="S2a" else BASE.parent/"weights/model.safetensors"
    # All arms use the same freshly initialized segmentation head.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        for child in net.up_projection.modules():
            if hasattr(child,"reset_parameters"):
                child.reset_parameters()
    decoder=hashlib.sha256()
    for tensor in net.up_projection.state_dict().values():
        decoder.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return net.cuda(),str(path),decoder.hexdigest()


def read_batch(rows):
    inputs=np.empty((len(rows),1,WIDTH,WIDTH,WIDTH),dtype=np.float16)
    labels=np.empty(inputs.shape,dtype=np.uint8)
    for i,(case,start,forced,flips) in enumerate(rows):
        orient=tuple(slice(None,None,-1 if f else 1) for f in flips)
        inputs[i,0]=patch(volume(case,"ct"),start,WIDTH,-1)[orient]
        labels[i,0]=patch(volume(case,"mask"),start,WIDTH,0)[orient]
        if forced and not labels[i,0].any():
            raise ValueError(f"Forced foreground missing in {case} at {start}")
    return torch.from_numpy(inputs),torch.from_numpy(labels)


def batches(rows):
    with ThreadPoolExecutor(max_workers=2) as pool:
        offsets=iter(range(0,len(rows),BATCH))
        work=deque(pool.submit(read_batch,rows[o:o+BATCH]) for o in [next(offsets),next(offsets)])
        while work:
            item=work.popleft().result()
            nxt=next(offsets,None)
            if nxt is not None:
                work.append(pool.submit(read_batch,rows[nxt:nxt+BATCH]))
            yield item


def objective(logits, target):
    logits=logits.float()
    truth=target.float()
    p=logits.sigmoid()
    dice=(2*(p*truth).sum()+1e-5)/(p.sum()+truth.sum()+1e-5)
    return F.binary_cross_entropy_with_logits(logits,truth)-dice


def train(net,arm,rows,report,directory):
    net.train()
    opt=torch.optim.AdamW(net.parameters(), lr=1e-4, betas=(.9,.98), weight_decay=.05,fused=True)
    def forward(ct):
        if arm=="E2":
            shallow,deep,_,gate=net.joint(ct)
            return deep[:,:1],shallow[:,:1],gate
        return net(ct)[:,:1]
    forward_fn=torch.compile(forward,dynamic=False)
    loss_fn=torch.compile(objective,dynamic=False)
    gate_fn=torch.compile(gate_objective,dynamic=False) if arm=="E2" else None
    delta=torch.zeros((),device="cuda")
    fg_steps=torch.zeros((),device="cuda",dtype=torch.long)
    cumulative=torch.zeros((),device="cuda")
    for step,(ct,truth) in enumerate(batches(rows),1):
        ct=ct.cuda().to(torch.bfloat16)
        truth=truth.cuda()
        lr_scale = step/150 if step<=150 else ((UPDATES-step+1)/(UPDATES-150+1))**.9
        lr = 1.e-4*math.sqrt(2)*lr_scale
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(SEED+step)
        torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast("cuda",dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            if arm=="E2":
                deep,shallow,gate=forward_fn(ct)
                gate_loss,delta,fg_steps=gate_fn(gate,shallow,truth,delta,fg_steps)
                loss=loss_fn(deep,truth)+.5*loss_fn(shallow,truth)+.2*gate_loss
            else:
                loss=loss_fn(forward_fn(ct),truth)
        loss.backward()
        if arm=="E2":
            torch._foreach_div_([p.grad for p in net.core.parameters() if p.grad is not None],3.)
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        torch._assert_async(torch.isfinite(loss) & torch.isfinite(norm), "Nonfinite Task06 training")
        opt.step()
        cumulative+=loss.detach()
        if step%100==0:
            report["intervals"].append(dict(step=step,loss=float(cumulative/100),lr=lr))
            cumulative.zero_()
            write_json(directory/"train.progress.json",report)
            print(arm,report["intervals"][-1],flush=True)
    tmp=directory/".checkpoint_final.tmp"
    torch.save(dict(model=net.state_dict(),arm=arm,steps=UPDATES,stream_sha256=report["stream_sha256"],
                    seed=SEED,init=report["initialization"]),tmp)
    os.replace(tmp,directory/"checkpoint_final.pt")


def inference_ct(image, starts):
    cubes=np.stack([patch(image,start,WIDTH,-1) for start in starts])
    return torch.from_numpy(cubes).unsqueeze(1).to("cuda",dtype=torch.bfloat16)


@torch.inference_mode()
def calibrate(net,train_ids):
    cases=np.random.default_rng(SEED).permutation(train_ids)[:32].tolist()
    fg, hard, labels=[],[],[]
    with torch.autocast("cuda",dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for case in cases:
            image,mask=volume(case,"ct"),volume(case,"mask")
            starts=windows(image.shape)
            for k in range(0,len(starts),BATCH):
                origins=starts[k:k+BATCH]
                h6,_,_=net.prefix(inference_ct(image,origins))
                probs=net.gate(h6).float().sigmoid().cpu().numpy()
                fg.extend(probs[:,0]);hard.extend(probs[:,1])
                labels.extend(bool(mask[bounds(mask.shape,s,WIDTH)[0]].any()) for s in origins)
    data=np.asarray(fg)[labels]
    if not len(data):
        raise RuntimeError("Calibration lacks foreground windows")
    tau_bg=float(min(.15,np.sort(data)[len(data)*5//1000]))
    tau_deep=float(np.quantile(np.asarray(hard)[labels],.5))
    return dict(train_cases=cases,n_windows=len(labels),foreground_windows=len(data),tau_bg=tau_bg,tau_deep=tau_deep,
                deep_quantile=.5,training_window_recall=float(np.mean(data>=tau_bg)))


def gaussian():
    coord=(torch.arange(WIDTH,device="cuda",dtype=torch.float32)-(WIDTH-1)/2)/(WIDTH/8)
    one=torch.exp(-.5*coord.square())
    return (one[:,None,None]*one[None,:,None]*one[None,None,:]).clamp_min(1e-7)


@torch.inference_mode()
def predict(net,arm,cal,case,gauss,policy):
    image=volume(case,"ct")
    starts=windows(image.shape)
    torch.cuda.synchronize()
    t=time.monotonic()
    logits=torch.zeros(image.shape,dtype=torch.float32,device="cuda")
    denom=torch.zeros_like(logits)
    counts=torch.zeros(3,dtype=torch.long,device="cuda")
    with torch.autocast("cuda",dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for k in range(0,len(starts),BATCH):
            origins=starts[k:k+BATCH]
            inp=inference_ct(image,origins)
            if policy=="routed":
                y,tier=net.route(inp,cal["tau_bg"],cal["tau_deep"])
                counts+=torch.stack([(tier==i).sum() for i in range(3)])
            elif arm=="E2":
                y=net.fixed(inp,16)
            else:
                y=net(inp)
            for i,origin in enumerate(origins):
                dst,src=bounds(image.shape,origin,WIDTH)
                logits[dst]+=y[i,0][src].float()*gauss[src]
                denom[dst]+=gauss[src]
    if not bool(torch.all(denom>0)):
        raise RuntimeError(f"Uncovered full-volume voxels in {case}")
    mask=(logits/denom>0).cpu().numpy()
    torch.cuda.synchronize()
    seconds=time.monotonic()-t
    return mask,dict(seconds=seconds,windows=len(starts),tier_counts=counts.tolist() if policy=="routed" else None)


def native_score(case,pred):
    import nibabel as nib
    from nibabel.processing import resample_from_to
    meta=json.loads((CACHE/case/"geometry.json").read_text())
    original=nib.as_closest_canonical(nib.load(meta["native_mask_file"]))
    native=nib.Nifti1Image(pred.astype(np.uint8),np.array(meta["affine"]))
    p=np.asarray(resample_from_to(native,(original.shape,original.affine),order=0).dataobj).astype(bool)
    y=np.asarray(original.dataobj)>0
    tp,total=int((p & y).sum()),int(p.sum()+y.sum())
    dice=2*tp/total if total else 1.
    distance,nsd_at=_surface_impl()
    if not p.any() or not y.any():
        nsd=float(total==0)
    else:
        nsd=float(nsd_at(distance(y,p,meta["native_spacing_mm"]),NSD_MM))
    return dict(dice=dice,nsd=nsd,nsd_tolerance_mm=NSD_MM,pred_voxels=int(p.sum()),
                true_voxels=int(y.sum()),true_positive_voxels=tp)


def evaluate(net,arm,train_ids,val):
    net.eval()
    cal=calibrate(net,train_ids) if arm=="E2" else None
    modes=["fixed","routed"] if arm=="E2" else ["fixed"]
    cases={m:{} for m in modes}
    g=gaussian()
    # Warm all fixed input batch sizes and all possible compact exit batch sizes.
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for b in range(1,BATCH+1):
            warm=torch.zeros(b,1,WIDTH,WIDTH,WIDTH,device="cuda",dtype=torch.bfloat16)
            if arm=="E2":
                state=net.prefix(warm)
                for depth in (8,16):
                    net.finish(*state,depth)
                net.route(warm,cal["tau_bg"],cal["tau_deep"])
            else:
                net(warm)
    for i,case in enumerate(val):
        for mode in modes[::1 if i%2==0 else -1]:
            mask,record=predict(net,arm,cal,case,g,mode)
            record.update(native_score(case,mask))
            cases[mode][case]=record
    metrics={}
    for mode,by_case in cases.items():
        rows=list(by_case.values())
        metrics[mode]=dict(dice=float(np.mean([r["dice"] for r in rows])),
                           nsd=float(np.mean([r["nsd"] for r in rows])),
                           seconds=sum(r["seconds"] for r in rows),windows=sum(r["windows"] for r in rows))
    if arm=="E2":
        metrics["three_tier_speedup_vs_same_model_fixed_L16"]=metrics["fixed"]["seconds"]/metrics["routed"]["seconds"]
    return dict(cases=cases,means=metrics,calibration=cal,nsd_tolerance_mm=NSD_MM,
                eval_grid="Full prediction returned to native RAS geometry with nearest-neighbor interpolation",
                timing="Synchronized total sliding-window latency including extraction, H2D, inference, Gaussian logit blending, threshold and D2H; paired alternating policy order")


def run(arm):
    t=time.monotonic()
    files,train_ids,val=patient_split()
    prepare(files)
    directory=OUT/f"Lung_{arm}"
    directory.mkdir(parents=True,exist_ok=True)
    rows=plan(train_ids)
    signature=hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()
    net,init,head_sha=model_for(arm)
    if len(rows)!=6000 or sum(int(r[2]) for r in rows)!=1980:
        raise ValueError("Incorrect matched stream")
    report=dict(status="training",arm=arm,initialization=init,seed=SEED,updates=UPDATES,batch=BATCH,patch_size=WIDTH,
                gpu_uuid=str(torch.cuda.get_device_properties(0).uuid), gpu_name=torch.cuda.get_device_name(0),
                labeled_cases=len(files),train_cases=train_ids,val_cases=val,sample_count=len(rows),
                oversample_foreground_percent=.33,forced_foreground=1980,stream_sha256=signature,
                decoder_init_sha256=head_sha,channels="Tumor logit, first channel of matched native PatchDecode",
                normalization="Native RAS+ CT resampled at 2mm, HU clipped [-1000,1000] / 1000",
                intervals=[])
    write_json(directory/"train.progress.json",report)
    train(net,arm,rows,report,directory)
    report["status"]="evaluating"
    report["train_wall_s"]=time.monotonic()-t
    write_json(directory/"train.progress.json",report)
    report["evaluation"]=evaluate(net,arm,train_ids,val)
    report.update(status="complete",wall_s=time.monotonic()-t,checkpoint=str(directory/"checkpoint_final.pt"))
    write_json(OUT/f"Lung_{arm}.json",report)
