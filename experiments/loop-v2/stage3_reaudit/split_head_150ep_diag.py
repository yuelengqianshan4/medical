"""Matched continuation of the frozen KiTS23 endpoint with shared or exit-specific final convolutions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

from reaudit_runtime import DATA, ROOT, atomic_json, bootstrap, file_sha, utc

if __name__ == "__main__":
    bootstrap()

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SOURCE_SHA = "9f5208582f75b1579526334f219628efc3fb12317fdf6e5956a23f7bee1ee710"
STREAM_SHA = "4805a64579aaa25ad4df5b27d178f18b30595f14a95830e890cffa9a556e6fc0"
RUN = ROOT/"split_head"
DEPTHS = (16, 12, 8)
SENTINELS = ["case_"+s for s in ("00180","00417","00424","00463","00484","00563")]
ARMS = ("shared", "split")
STEPS = 1000


def read(p):
    return json.loads(p.read_text())


def method_digest(symbols, dependencies, protocol):
    data={"methods":{item.__name__:inspect.getsource(item) for item in symbols},
          "dependencies":{name:file_sha(importlib.util.find_spec(name).origin) for name in dependencies},
          "protocol":protocol,"torch":str(torch.__version__)}
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def training_digest():
    return method_digest((Continuation, make_pair, continuation_stream, cos_lr, equality, training_pair_check,
                          verify_first_gradients, verify_first_adamw_step,
                          save_resume, restore_resume, train_pair),
                         ("align","augmentation","blackwell_opt","clean_models","data_stage","e1_models",
                          "e1_train","models_iter2","train","train_stream","wave3_eval"),
                         [SOURCE_SHA,STREAM_SHA,STEPS,list(ARMS),list(DEPTHS)])


def training_identity(data):
    teacher_sha=file_sha(DATA/"weights/model.safetensors")
    if teacher_sha!=read(ROOT/"ctrate_smoke.json")["checkpoint_sha256"]:
        raise ValueError("Frozen CRM teacher differs from the verified Official_CRM")
    return {"training_method_sha256":training_digest(),"source_sha256":SOURCE_SHA,"crop_suffix_sha256":STREAM_SHA,
            "teacher_sha256":teacher_sha,"inventory_sha256":data["source_inventory_sha256"],
            "fold_manifest_sha256":data["manifest_sha256"]}


class Continuation(nn.Module):
    def __init__(self, backbone, split):
        super().__init__()
        self.backbone = backbone
        last = backbone.up_projection.decode[-1]
        if (not isinstance(last, nn.ConvTranspose3d) or last.in_channels!=32 or last.out_channels!=3
                or last.kernel_size!=(2,2,2) or last.stride!=(2,2,2)
                or sum(p.numel() for p in last.parameters())!=771):
            raise ValueError("Unexpected patch decoder")
        self.exit_heads = nn.ModuleDict({str(d):copy.deepcopy(last) for d in (8,12)} if split else {})
        count = sum(p.numel() for p in self.parameters())
        if count != (73_558_404 if split else 73_556_862):
            raise ValueError(f"Unexpected v2 continuation capacity {count}")

    def decode_exit(self, tokens, grid, depth):
        decoder=self.backbone.up_projection.decode
        x=tokens.transpose(1,2).reshape(tokens.size(0),self.backbone.norms.width,*grid)
        x=decoder[1](decoder[0](x))
        if str(depth) in self.exit_heads:
            return self.exit_heads[str(depth)](x)
        return decoder[2](x)

    def exits(self, x):
        b=self.backbone
        (h6,h10,h14),rope,grid=b.cycle_states(x)
        z16=b.exit_tokens(h14,rope)
        return (self.decode_exit(z16,grid,16),self.decode_exit(b.exit_tokens(h10,rope),grid,12),
                self.decode_exit(b.exit_tokens(h6,rope),grid,8)),z16

    def forward(self, x):
        # The L16 terminal head is the original decoder in both arms.
        return self.backbone.fixed(x,16)


def make_pair():
    from wave3_eval import load_model
    model, source = load_model("E2_V2_150ep")
    if source["sha256"]!=SOURCE_SHA or source["steps"]!=18750:
        raise ValueError("Wrong 150-epoch source")
    pair={"split":Continuation(copy.deepcopy(model), True),"shared":Continuation(model,False)}
    for arm in ARMS:
        obj=pair[arm]
        obj.requires_grad_(True)
        obj.backbone.gate.requires_grad_(False)
    for name,p in pair["shared"].state_dict().items():
        if not torch.equal(p,pair["split"].state_dict()[name]):
            raise ValueError(f"Step-zero mismatch: {name}")
    return pair,source


def continuation_stream(workers,data=None):
    from data_stage import make_crop_loader, stage_status
    import e1_train as e1
    from train_stream import LONG_PLAN_SHA, LONG_STEPS, SEED, assign_training_origins
    if data is None:
        data=stage_status()
    if not data.get("staged"):
        raise RuntimeError("KiTS23 fold-0 training data unavailable")
    loader=make_crop_loader(batch_size=4,num_workers=workers,n_batches=LONG_STEPS+STEPS,seed=SEED,
                            split="train",data_dir=Path(data["data_dir"]),rank=0,world_size=1,
                            prefetch_factor=2,pin_memory=True)
    plan=loader.dataset.plan
    assign_training_origins(plan, e1.STAGE1_ROOT/"fg_atomic_v1")
    if e1.signature(plan[:LONG_STEPS*4])!=LONG_PLAN_SHA:
        raise ValueError("The first 75,000 planned crops must reproduce the archived Wave-3 stream")
    loader.dataset.plan = plan[LONG_STEPS*4:]
    if len(loader.dataset.plan)!=STEPS*4:
        raise ValueError("Incorrect continuation length")
    if e1.signature(loader.dataset.plan)!=STREAM_SHA:
        raise ValueError("The 4,000 continuation crops differ from the independently locked suffix")
    return loader, STREAM_SHA


def cos_lr(step):
    return 2.e-6+.5*(2.e-5-2.e-6)*(1+math.cos(math.pi*(step-1)/(STEPS-1)))


@torch.no_grad()
def equality(pair,x):
    for m in pair.values():
        m.eval()
    a,_=pair["shared"].exits(x)
    b,_=pair["split"].exits(x)
    differences={}
    for d,shared,split in zip(DEPTHS,a,b):
        native=pair["shared"].backbone.fixed(x,d)
        differences[f"L{d}"]=float((shared.float()-split.float()).abs().max())
        differences[f"native_L{d}"]=float((shared.float()-native.float()).abs().max())
    if any(v!=0. for v in differences.values()):
        raise ValueError(f"Cloned terminal heads disagree at step 0: {differences}")
    return differences


def cpu_head_gradient_check(pair, x):
    import align
    import blackwell_opt as ops
    import e1_models
    from clean_models import positioned
    reference=align.SemanticHead(torch.device("cpu")).float().eval().requires_grad_(False)
    teacher=e1_models.build("S0","cpu",initialization=False).eval().requires_grad_(False)
    with torch.no_grad():
        eva=teacher.net.eva
        tokens,rope,_=positioned(eva,teacher.net.down_projection(x))
        for block in eva.blocks:
            tokens=block(tokens,rope=rope)
        anchor=reference(eva.norm(tokens))[0]
    del teacher
    criterion,_=ops._region_loss()
    seg=torch.zeros_like(x,dtype=torch.long)
    seg[...,18:42,16:40,20:44]=1
    seg[...,25:34,24:32,28:36]=2
    seg[...,34:38,32:37,30:35]=3
    truth=ops._targets(seg)
    gradients={}
    for arm in ARMS:
        model=pair[arm].eval()
        outputs,z=model.exits(x)
        terms=[criterion(y,truth) for y in outputs]
        loss=terms[0]+.25*terms[1]+.20*terms[2]+.10*(1-F.cosine_similarity(reference(z)[0],anchor,dim=-1)).mean()
        loss.backward()
        heads=[model.backbone.up_projection.decode[2], *model.exit_heads.values()]
        gradients[arm]=[torch.cat([h.weight.grad.flatten(),h.bias.grad.flatten()]).clone() for h in heads]
        if any(p.grad is not None for p in model.backbone.gate.parameters()):
            raise RuntimeError("Frozen gate received a continuation gradient")
        if not all(torch.isfinite(g).all() and g.abs().sum()>0 for g in gradients[arm]):
            raise RuntimeError("A terminal head has a zero or nonfinite gradient")
        model.zero_grad(set_to_none=True)
    reference_gradient=gradients["shared"][0]
    summed=torch.stack(gradients["split"]).sum(dim=0)
    torch.testing.assert_close(summed,reference_gradient,rtol=2e-5,atol=2e-6)
    def forward(net):
        def run(image):
            outputs,tokens=net.exits(image)
            return outputs,reference(tokens)[0]
        return run
    for net in pair.values():
        net.train()
        net.backbone.gate.eval()
    dropcheck=training_pair_check({arm:forward(pair[arm]) for arm in ARMS},x,17+18751)
    if not dropcheck["passed"]:
        raise RuntimeError("Actual CPU training outputs differ under the locked step-1 stochastic-depth seed")
    return dict(criterion="same three segmentation terms and frozen CRM attention anchor as continuation",
                shared_equals_sum_of_split_max_abs=float((summed-reference_gradient).abs().max()),
                split_gradient_norms=[float(g.norm()) for g in gradients["split"]], frozen_gate_no_grad=True,
                training_mode_stochastic_depth=dropcheck)


def training_pair_check(forwards, x, seed):
    snapshots={}
    rng={}
    for arm in ARMS:
        torch.manual_seed(seed)
        outputs,attention=forwards[arm](x)
        snapshots[arm]=tuple(t.detach().clone() for t in (*outputs,attention))
        rng[arm]=torch.cuda.get_rng_state(x.device) if x.is_cuda else torch.get_rng_state()
        del outputs,attention
    differences={name:float((a.float()-b.float()).abs().max())
                 for name,a,b in zip(("L16","L12","L8","anchor16"),snapshots["shared"],snapshots["split"])}
    same_state=torch.equal(rng["shared"],rng["split"])
    return dict(max_abs_diff=differences,post_forward_rng_equal=same_state,
                passed=same_state and all(diff==0 for diff in differences.values()))


def verify_first_gradients(parameters):
    active=[p for p in parameters if p.grad is not None]
    if len(active)!=len(parameters):
        raise RuntimeError(f"First backward reached {len(active)} of {len(parameters)} trainable tensors")
    finite=torch.stack([torch.isfinite(p.grad).all() for p in active]).all().item()
    if not finite:
        raise FloatingPointError("Nonfinite first-update gradient")
    return dict(trainable_parameter_tensors=len(parameters),updated_parameter_tensors=len(active),
                trainable_parameter_elements=sum(p.numel() for p in parameters),
                updated_parameter_elements=sum(p.numel() for p in active),all_gradients_finite=True)


def verify_first_adamw_step(parameters, optimizer, audit):
    states=[optimizer.state.get(p,{}) for p in parameters]
    if any("step" not in state for state in states):
        raise RuntimeError("First AdamW update omitted a trainable parameter")
    count=int(torch.stack([state["step"] for state in states]).eq(1).sum().item())
    if count!=len(parameters):
        raise RuntimeError(f"First AdamW update advanced {count} of {len(parameters)} trainable tensors")
    audit.update(adamw_step_one_tensors=count,adamw_step_one_elements=sum(p.numel() for p in parameters))


def cpu_first_step_autocast_regression():
    def trial(separate):
        torch.manual_seed(17)
        layer=nn.Linear(9,7)
        offset=nn.Parameter(torch.zeros(7))
        parameters=[layer.weight,layer.bias,offset]
        optimizer=torch.optim.AdamW(parameters,lr=2e-5,betas=(.9,.98))
        x=torch.randn(4,9)
        if separate:
            with torch.autocast("cpu",dtype=torch.bfloat16),torch.no_grad():
                layer(x)
            with torch.autocast("cpu",dtype=torch.bfloat16):
                layer(x)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            if not separate:
                with torch.no_grad():
                    layer(x)
            (layer(x).float()+offset).square().mean().backward()
        gradients=[p.grad is not None for p in parameters]
        if not separate:
            return gradients,{}
        audit=verify_first_gradients(parameters)
        optimizer.step()
        verify_first_adamw_step(parameters,optimizer,audit)
        return gradients,audit
    with torch.random.fork_rng(devices=[]),torch.enable_grad():
        before,_=trial(False)
        after,audit=trial(True)
    if before!=[False,False,True] or after!=[True,True,True]:
        raise AssertionError("CPU BF16 preflight cache regression did not distinguish the two lifetimes")
    return dict(passed=True,parameter_order=["linear.weight","linear.bias","uncast_offset"],
                shared_autocast_gradient_present=before,separate_autocast_gradient_present=after,
                first_update=audit)


def save_resume(path, identity, pair, optimizers, report, observed, targets, device):
    tmp=path.with_suffix(".partial")
    saved={"schema":1,"identity":identity,"models":{a:pair[a].state_dict() for a in ARMS},
           "optimizers":{a:optimizers[a].state_dict() for a in ARMS},"report":report,"observed":observed,
           "targets":torch.from_numpy(np.frombuffer(targets,dtype=np.uint8).copy()),
           "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(device) if device.type=="cuda" else None}
    torch.save(saved,tmp)
    os.replace(tmp,path)


def restore_resume(path, identity, pair, optimizers, device):
    saved=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    if saved.get("schema")!=1 or saved["identity"]!=identity:
        raise ValueError("Continuation checkpoint protocol differs")
    report=saved["report"]
    step=report["step"]
    if step<=0 or step>STEPS or step%100 or saved["observed"]["patches"]!=4*step:
        raise ValueError("Invalid paired continuation cursor")
    if saved["targets"].numel()!=4*768*4*step or report["rng_matched_steps"]!=step:
        raise ValueError("Incomplete paired target or stochastic-depth history")
    for arm in ARMS:
        pair[arm].load_state_dict(saved["models"][arm],strict=True)
        optimizers[arm].load_state_dict(saved["optimizers"][arm])
    torch.set_rng_state(saved["cpu_rng"])
    if device.type=="cuda":
        torch.cuda.set_rng_state(saved["cuda_rng"],device)
    return report,saved["observed"],bytearray(saved["targets"].numpy().tobytes())


def cpu_resume_check():
    device=torch.device("cpu")
    def make():
        nets={a:nn.Linear(3,1) for a in ARMS}
        opts={a:torch.optim.AdamW(nets[a].parameters(),lr=.002,betas=(.9,.98)) for a in ARMS}
        return nets,opts
    def update(nets,opts,i):
        x=torch.tensor([[i*.001,-.2,.7]])
        for arm in ARMS:
            opts[arm].zero_grad(set_to_none=True)
            nets[arm](x).square().sum().backward()
            opts[arm].step()
    nets,opts=make()
    for i in range(1,101):
        update(nets,opts,i)
    targets=bytearray(100*4*768*4)
    with tempfile.TemporaryDirectory(dir=RUN) as work:
        path=Path(work)/"cpu.resume.pt"
        save_resume(path,"cpu_fixture",nets,opts,{"step":100,"rng_matched_steps":100},{"patches":400},targets,device)
        expected_draw=torch.rand(3)
        update(nets,opts,101)
        copied,new_opts=make()
        report,observed,restored_targets=restore_resume(path,"cpu_fixture",copied,new_opts,device)
        if not torch.equal(expected_draw,torch.rand(3)) or restored_targets!=targets or observed["patches"]!=400:
            raise AssertionError("Paired checkpoint failed RNG, target, or input-cursor replay")
        update(copied,new_opts,101)
        for arm in ARMS:
            for a,b in zip(nets[arm].parameters(),copied[arm].parameters()):
                if not torch.equal(a,b):
                    raise AssertionError("Restored AdamW update differs")
                for key,value in opts[arm].state[a].items():
                    if not torch.equal(value,new_opts[arm].state[b][key]):
                        raise AssertionError("Restored AdamW state differs")
    return dict(checkpoint_step=report["step"],next_step=101,both_parameter_sets_bit_equal=True,
                both_adamw_states_bit_equal=True,stream_and_teacher_prefix_verified=True)


def train_pair(pair,source,device,workers,data,identity):
    entered=time.monotonic()
    import align
    import augmentation
    import blackwell_opt as ops
    import e1_models
    import train as stage1
    from torch._dynamo.exc import BackendCompilerFailed, Unsupported
    torch.manual_seed(17)
    loader,stream_sha=continuation_stream(workers,data)
    reference=align.SemanticHead(device).eval().requires_grad_(False)
    teacher=e1_models.build("S0","cpu",initialization=False).to(device).eval().requires_grad_(False)
    def eager_teacher(x):
        return reference(e1_models.encoder_tokens(teacher,x))[0]
    teacher_forward=torch.compile(eager_teacher,dynamic=False,options={"triton.cudagraphs":False})
    def joint_call(net):
        def forward(x):
            ys,z=net.exits(x)
            return ys,reference(z)[0]
        return forward
    funcs,eager,optimizers,params = {},{},{},{}
    for arm in ARMS:
        model=pair[arm].to(device)
        params[arm]=[p for p in model.parameters() if p.requires_grad]
        optimizers[arm]=torch.optim.AdamW(params[arm],lr=cos_lr(1),betas=(.9,.98),weight_decay=.05,fused=True)
        if optimizers[arm].state:
            raise RuntimeError("Fresh AdamW state required")
        eager[arm]=joint_call(model)
        funcs[arm]=torch.compile(eager[arm],dynamic=False,options={"triton.cudagraphs":False,"fallback_random":True})
    criterion,_=ops._region_loss()
    criterion=criterion.to(device)
    obs=stage1.empty_observation()
    resume=RUN/("continuation-"+identity["training_method_sha256"][:16]+".resume.pt")
    report=dict(status="training",source=source,started_utc=utc(),seed=17,batch=4,updates=STEPS,
                stream_sha256=stream_sha,canonical_global_steps=[18751,19750],optimizer="fresh AdamW (.9,.98) wd=.05 clip=1",
                lr_endpoints=[cos_lr(1),cos_lr(STEPS)],loss_weights={"L16":1,"L12":.25,"L8":.20,"anchor16":.1},
                target="Same single frozen CRM attention tensor per minibatch for both arms",
                params={k:sum(p.numel() for p in m.parameters()) for k,m in pair.items()},intervals=[],
                training_identity=identity,step=0,rng_matched_steps=0,forward_mode="compiled_native_rng",
                teacher_forward_mode="compiled",resume_events=[])
    targets=bytearray()
    if resume.is_file():
        report,obs,targets=restore_resume(resume,identity,pair,optimizers,device)
        del loader.dataset.plan[:4*report["step"]]
        report["resume_events"].append(dict(after_step=report["step"],utc=utc()))
        if report["forward_mode"]=="eager_matched":
            funcs=eager
        if report["teacher_forward_mode"]=="eager":
            teacher_forward=eager_teacher
        atomic_json(RUN/"train.progress.json",report)
    previous_elapsed=report.get("active_train_seconds",0.)
    interval_start=entered
    for net in pair.values():
        net.train()
        net.backbone.gate.eval()
    it=stage1.checked_stream(loader,obs)
    records={key:torch.zeros(6,dtype=torch.float64,device=device) for key in ARMS}
    count=0
    for step in range(report["step"]+1,STEPS+1):
        global_step=18_750+step
        ct,seg=stage1.gpu_batch(next(it),4,device)
        with torch.no_grad():
            ct,seg=augmentation.augment(ct,seg,global_step,0,base_seed=17)
        truth=ops._targets(seg)
        torch.compiler.cudagraph_mark_step_begin()
        if step==1:
            # In this PyTorch build no-grad BF16 weight casts can survive within
            # an autocast scope. Close each preflight scope before real backward.
            with ops.sdpa_context("FLASH_ATTENTION"), torch.autocast("cuda",dtype=torch.bfloat16):
                report["step0_max_abs_diff"]=equality(pair,ct)
            for net in pair.values():
                net.train()
                net.backbone.gate.eval()
            with ops.sdpa_context("FLASH_ATTENTION"), torch.autocast("cuda",dtype=torch.bfloat16):
                try:
                    check=training_pair_check(funcs,ct,17+global_step)
                except (BackendCompilerFailed,Unsupported) as err:
                    check=dict(passed=False,compiler_error=type(err).__name__,message=str(err)[:1000])
                report["step0_compiled_training_pair"]=check
                if not check["passed"]:
                    funcs=eager
                    report["forward_mode"]="eager_matched"
                    check=training_pair_check(funcs,ct,17+global_step)
                    report["step0_eager_training_pair"]=check
                    if not check["passed"]:
                        raise RuntimeError(f"Paired stochastic-depth paths disagree at initialization: {check}")
            report["first_update"]={}
        with ops.sdpa_context("FLASH_ATTENTION"), torch.autocast("cuda",dtype=torch.bfloat16):
            with torch.no_grad():
                try:
                    attention_target=teacher_forward(ct).detach().float()
                except (BackendCompilerFailed,Unsupported) as err:
                    if step!=1 or report["teacher_forward_mode"]=="eager":
                        raise
                    report["teacher_compile_error"]=dict(kind=type(err).__name__,message=str(err)[:1000])
                    report["teacher_forward_mode"]="eager"
                    teacher_forward=eager_teacher
                    attention_target=teacher_forward(ct).detach().float()
            if tuple(attention_target.shape)!=(4,768):
                raise ValueError("Unexpected teacher attention shape")
            batch_target=attention_target.cpu().contiguous().numpy().tobytes()
            rng={}
            for arm in ARMS:
                torch.manual_seed(17+global_step)
                opt=optimizers[arm]
                opt.param_groups[0]["lr"]=cos_lr(step)
                opt.zero_grad(set_to_none=True)
                outputs,attention=funcs[arm](ct)
                rng[arm]=torch.cuda.get_rng_state(device)
                terms=[criterion(y,truth) for y in outputs]
                anchor=(1-F.cosine_similarity(attention.float(),attention_target,dim=-1)).mean()
                loss=terms[0]+.25*terms[1]+.2*terms[2]+.1*anchor
                loss.backward()
                if step==1:
                    report["first_update"][arm]=verify_first_gradients(params[arm])
                norm=nn.utils.clip_grad_norm_(params[arm],1.,foreach=True)
                torch._assert_async(torch.isfinite(loss.detach())&torch.isfinite(norm), "Nonfinite continuation update")
                records[arm]+=torch.stack([loss.detach(),*(t.detach() for t in terms),anchor.detach(),norm]).double()
                del loss,terms,anchor,attention,outputs
            if not torch.equal(rng["shared"],rng["split"]):
                raise RuntimeError(f"Paired stochastic-depth RNG consumption differs at step {step}")
            for opt in optimizers.values():
                opt.step()
            if step==1:
                for arm in ARMS:
                    verify_first_adamw_step(params[arm],optimizers[arm],report["first_update"][arm])
            targets.extend(batch_target)
            report["rng_matched_steps"]+=1
        count+=1
        if step==1 or step%25==0:
            values={a:dict(zip(("loss","seg16","seg12","seg8","anchor16","preclip_norm"),
                                   (records[a]/count).tolist())) for a in ARMS}
            now=time.monotonic()
            interval_s=now-interval_start
            report["active_train_seconds"]=previous_elapsed+now-entered
            report["intervals"].append(dict(step=step,lr=cos_lr(step),arms=values,interval_seconds=interval_s,
                                            seconds_per_paired_update=interval_s/count,utc=utc()))
            interval_start=now
            report["step"]=step
            for v in records.values():
                v.zero_()
            count=0
            atomic_json(RUN/"train.progress.json",report)
            print("paired continuation",step,values,flush=True)
        if step%100==0:
            save_resume(resume,identity,pair,optimizers,report,obs,targets,device)
    if obs["patches"]!=4000 or report["rng_matched_steps"]!=STEPS or len(targets)!=STEPS*4*768*4:
        raise RuntimeError("Incomplete continuation stream, targets, or RNG audit")
    report.update(status="complete",observed=obs,teacher_targets_sha256=hashlib.sha256(targets).hexdigest(),checkpoints={})
    for arm in ARMS:
        path=RUN/f"{arm}.pt"
        temp=path.with_suffix(".pt.partial")
        torch.save({k:v.cpu() for k,v in pair[arm].state_dict().items()},temp)
        os.replace(temp,path)
        report["checkpoints"][arm]={"path":str(path),"sha256":file_sha(path)}
    report.update(finished_utc=utc(),code_sha256=file_sha(__file__))
    atomic_json(RUN/"train.json",report)
    resume.unlink(missing_ok=True)
    return report


def evaluate(pair,train,device):
    import evaluate as historical
    import fast_val as fv
    import pilot_runner as pilot
    from data_stage import resolve_data_dir
    from bench_clean import Policy, forward_volume
    import e1_eval
    data,val=fv.check_data(SimpleNamespace(data_dir=resolve_data_dir(),mode="fast_1view",
                                           calibration_cases=False,cases=None,limit=None))
    order=fv.workload_order(val,data)
    if len(order)!=98 or len(set(order))!=98:
        raise RuntimeError("Wrong KiTS23 holdout")
    geometry_proof=read(ROOT/"unit_tests_reaudit.json")
    eval_sha=method_digest((evaluate,Continuation.forward),("bench_clean","fast_val","evaluate","e1_eval","pilot_runner"),
                           {"case_order":order,"geometry_code":geometry_proof["geometry_sha256"],
                            "case_grids":{c:geometry_proof["cases"][c] for c in order},
                            "mode":"fast_1view","batch":8,"overlap":.5})
    laws={}
    for arm in ARMS:
        net=pair[arm].eval().requires_grad_(False).to(device)
        run=torch.compile(net,dynamic=True,fullgraph=True,options={"triton.cudagraphs":False})
        def predict(x,forward=run):
            for axis in range(1,x.ndim):
                torch._dynamo.mark_static(x,axis)
            return historical.logits(forward(x))
        laws[arm]=Policy(arm,predict,depth=16)
    geometry=historical.plans(fv)
    gauss=fv.gaussian(device)
    transfer=torch.cuda.Stream(device=device)
    pilot._surface_impl()
    pilot._diameters()
    def measure(case,props,bundle):
        host,_,ready=bundle["native"]
        ready.synchronize()
        return pilot.native_case_metrics(case,host.numpy(),props)
    ckpts={a:train["checkpoints"][a]["sha256"] for a in ARMS}
    cases={}
    with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16), fv.sdpa_scope("flash"), \
            ThreadPoolExecutor(max_workers=2) as pool:
        for i,case in enumerate(order):
            path=RUN/"cases"/(case+".json")
            inputs={}
            for f in (data/(case+".b2nd"),data/(case+".pkl"),pilot.DROOT/"kits23/dataset"/case/"segmentation.nii.gz"):
                stat=f.stat()
                inputs[str(f)]=[stat.st_size,stat.st_mtime_ns]
            if path.exists():
                row=read(path)
                if (row.get("checkpoints")==ckpts and row.get("status")=="complete"
                        and row.get("evaluation_sha256")==eval_sha and row.get("inputs")==inputs):
                    cases[case]=row
                    continue
            _,props,image,_,_=fv.read_case(data,case,True)
            pending={}
            # Alternate which arm runs first without changing case or sliding-window order.
            for arm in (ARMS if i%2==0 else tuple(reversed(ARMS))):
                logits,coords,_,_=forward_volume(laws[arm],image,fv,device,gauss)
                bundle=fv.copy_for_export(logits,props,geometry,device,transfer,"gpu")
                pending[arm]=pool.submit(measure,case,props,bundle)
                del logits,bundle
            cases[case]=dict(status="complete",case_id=case,windows=len(coords),checkpoints=ckpts,
                             evaluation_sha256=eval_sha,inputs=inputs,
                             arms={a:pending[a].result() for a in ARMS})
            atomic_json(path,cases[case])
            if len(cases)%10==0:
                print("fixed L16 continuation evaluation",len(cases),"/98",flush=True)
    if sum(v["windows"] for v in cases.values())!=9949:
        raise ValueError("Unexpected holdout window count")
    summaries={}
    for arm in ARMS:
        rows={c:cases[c]["arms"][arm] for c in order}
        clinical=pilot.aggregate_case_metrics(rows)
        mass=sum(m["tumor_gt_voxels"] for m in rows.values())
        drift=sum(m["tumor_to_cyst_voxels"] for m in rows.values())
        c=rows["case_00417"]
        pooled=drift/mass
        sentinel=c["tumor_to_cyst_voxels"]/c["tumor_gt_voxels"]
        dice_by_case={}
        for cid,row in rows.items():
            value=row["regions"]["tumor"]["dice"]
            dice_by_case[cid]=float(value)
        zero=sum(v==0 for v in dice_by_case.values())
        weak=sum(v<.10 for v in dice_by_case.values())
        summaries[arm]=dict(mean_fg_dice=clinical["mean_fg_dice"],tumor_dice=clinical["regions"]["tumor"]["dice"],
                            native_tumor_to_cyst={"voxels":drift,"total":mass,"fraction":pooled},
                            case_00417_fraction=sentinel,zero_overlap_cases=zero,tumor_dice_below_010_cases=weak,
                            sentinels={cid:rows[cid] for cid in SENTINELS},clinical=clinical,
                            clinical_gates={"case_00417_T_to_C_lt_25pct":sentinel<.25,
                             "pooled_T_to_C_le_1pct":pooled<=.01,"zero_overlap_le_3":zero<=3,
                             "below_10pct_le_4":weak<=4})
    rng=np.random.default_rng(17)
    draws=rng.integers(0,len(order),size=(10000,len(order)))
    delta={}
    for key, func in (("mean_fg_dice",lambda r:r["mean_fg_dice"]),("tumor_dice",lambda r:r["regions"]["tumor"]["dice"])):
        dx=np.asarray([func(cases[c]["arms"]["split"])-func(cases[c]["arms"]["shared"]) for c in order])
        delta[key]={"mean_pp":float(100*dx.mean()),"ci95_pp":(100*np.quantile(dx[draws].mean(1),[.025,.975])).tolist()}
    return dict(status="complete",trained=train,protocol="fixed L16, fast_1view B8 overlap=.5, native-grid",
                case_order=order,spatial_windows=9949,cases=cases,arms=summaries,split_minus_shared=delta,
                finished_utc=utc(),source_sha256=SOURCE_SHA,evaluation_sha256=eval_sha)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-check",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(2)
    RUN.mkdir(parents=True,exist_ok=True)
    pair,source=make_pair()
    if args.cpu_check:
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
            raise ValueError("CPU structural audit requires hidden CUDA")
        gen=torch.Generator().manual_seed(17)
        x=torch.randn(1,1,64,64,64,generator=gen)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            diff=equality(pair,x)
        gradients=cpu_head_gradient_check(pair,x)
        resume_test=cpu_resume_check()
        autocast_test=cpu_first_step_autocast_regression()
        receipt=dict(status="complete",source=source,test_shape=list(x.shape),step0_max_abs_diff=diff,
                     parameters={a:sum(p.numel() for p in v.parameters()) for a,v in pair.items()},
                     difference=1542, gradients=gradients,paired_checkpoint_resume=resume_test,
                     first_step_autocast_regression=autocast_test,
                     training_method_sha256=training_digest(),mix_order_reduction=False,
                     code_sha256=file_sha(__file__),checked_utc=utc())
        atomic_json(RUN/"cpu_check.json",receipt)
        print(receipt,flush=True)
        return
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Exactly one leased card required")
    device=torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    from data_stage import stage_status
    data=stage_status()
    identity=training_identity(data)
    cpu=read(RUN/"cpu_check.json")
    stream=read(RUN/"stream_cpu.json")
    if (cpu.get("training_method_sha256")!=identity["training_method_sha256"] or cpu["source"]["sha256"]!=SOURCE_SHA
            or not cpu["gradients"]["training_mode_stochastic_depth"]["passed"]
            or not cpu["paired_checkpoint_resume"]["both_adamw_states_bit_equal"]
            or not cpu.get("first_step_autocast_regression",{}).get("passed")
            or stream.get("continuation_plan_sha256")!=STREAM_SHA or stream.get("crops")!=4000
            or stream.get("original_prefix_verified") is not True):
        raise RuntimeError("Continuation preflight does not match the locked two-arm training method")
    old=read(RUN/"train.json") if (RUN/"train.json").is_file() else {}
    if (old.get("training_identity")==identity and old.get("status")=="complete"
            and old["rng_matched_steps"]==old["step"]==STEPS):
        for arm in ARMS:
            item=old["checkpoints"][arm]
            if file_sha(item["path"])!=item["sha256"]:
                raise ValueError("Continuation checkpoint changed")
            pair[arm].load_state_dict(torch.load(item["path"],map_location="cpu",mmap=True,weights_only=True))
        train=old
    else:
        train=train_pair(pair,source,device,args.workers,data,identity)
    torch.cuda.empty_cache()
    atomic_json(ROOT/"SplitHead_150ep_Diagnostic.json",evaluate(pair,train,device))


if __name__=="__main__":
    main()
