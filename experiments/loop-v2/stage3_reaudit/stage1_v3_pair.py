"""Matched image-only Stage-I v3 alignment and independent held-out warning."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from reaudit_runtime import CODE, bootstrap, utc
from stage1_v3_data import (CropStream, DATA, OUT, ROOT, SLOTS, atomic, compact_sha,
                            digest, leakage, local_patients, pause_io, read, train_manifest_sha)


STEPS, GLOBAL, MICRO, ACCUM, INTERVAL = 1000, 16, 4, 4, 25
ARMS = ("S2a_v3_aligned", "StageI_v3")
TARGET_NAMES = ("h14_teacher", "terminal_tokens", "attention_pool", "projector_mean")
OFFICIAL = DATA/"weights/model.safetensors"
RECEIPT = ROOT/"StageI_v3_pair.json"
CHECKPOINT = OUT/"restart.pt"
BUDGET_SECONDS = 90 * 60


def validate_plan(plan, source):
    if (plan["status"] != "complete" or source["status"] != "complete"
            or source["patient_manifest_sha256"] != compact_sha(source["rows"])
            or plan["patient_manifest_sha256"] != source["patient_manifest_sha256"]
            or plan["input_crop_stream_sha256"] != compact_sha(plan["samples"])
            or len(plan["samples"]) != SLOTS or plan["shape"] != [160]*3):
        raise ValueError("Locked training schedule or source manifest has changed")
    current = {(r["patient_id"], r["path"],r["bytes"],r["mtime_ns"]) for r in local_patients()}
    stored = {(r["patient_id"], r["path"],r["bytes"],r["mtime_ns"]) for r in source["rows"]}
    train = {r["patient_id"]: r["sha256"] for r in source["rows"] if r["split"] == "train"}
    counts = Counter(s[1] for s in plan["samples"])
    if (current != stored or set(counts)!=set(train) or set(plan["images"])!=set(train)
            or set(counts.values())!={23,24} or len(train)!=683):
        raise ValueError("Patient membership, raw files or sampling quotas changed")
    for case, image in plan["images"].items():
        p = Path(image["path"])
        if image["source_sha256"]!=train[case] or not p.is_file() or not p.resolve().is_relative_to(ROOT):
            raise ValueError(f"Image cache provenance mismatch for {case}")
    for index, (slot, case, origin, flips) in enumerate(plan["samples"]):
        if (slot!=index or len(origin)!=3 or len(flips)!=3 or any(f not in (0,1) for f in flips)
                or not all(0<=o+80<n for o,n in zip(origin,plan["images"][case]["shape"]))):
            raise ValueError(f"Invalid fixed training crop at {index}")
    return set(train)


def validate_fixture(train_ids):
    folder=OUT/"validation"
    fixture=read(folder/"manifest.json")
    labels=Counter((r["patient_id"],r["label"]) for r in fixture["rows"])
    held={case for case,_ in labels}
    if (fixture["status"]!="complete" or held & train_ids or len(held)!=13
            or labels!=Counter((case,label) for case in held for label in (0,1))):
        raise ValueError("Locked held-out warning set has invalid patient membership")
    for name in ("val26.npy","prompts.npy"):
        if fixture[name]["path"] != str(folder/name) or fixture[name]["sha256"] != digest(folder/name):
            raise ValueError(f"Held-out warning fixture changed: {name}")
    return fixture


def check_sanity():
    from run_reaudit_queue import cpu_gate
    if not cpu_gate():
        raise RuntimeError("The current source-bound formal CPU gate has not passed")
    smoke=read(ROOT/"ctrate_smoke.json")
    if not (smoke.get("status")=="complete" and smoke.get("passed") is True
            and smoke.get("n_volumes")==64 and smoke.get("axis_order")=="RAS"
            and smoke.get("threshold")==.73 and smoke["macro_auroc_16"]>=.73):
        raise RuntimeError("Official 64-volume RAS short-prompt sanity gate is closed")
    return {"cpu_receipt_sha256":digest(ROOT/"unit_tests_reaudit.json"),
            "smoke_receipt_sha256":digest(ROOT/"ctrate_smoke.json")}


def tensor_bytes_sha256(named_values):
    import torch
    h=hashlib.sha256()
    for name, value in named_values:
        host=value.detach().contiguous().cpu()
        header=json.dumps([name,str(host.dtype),list(host.shape)],separators=(",",":")).encode()
        h.update(len(header).to_bytes(4,"big"))
        h.update(header)
        h.update(memoryview(host.view(torch.uint8).numpy()).cast("B"))
    return h.digest()


def advance(previous, micro_sha):
    return hashlib.sha256(bytes.fromhex(previous) + micro_sha).hexdigest()


def make_objective(student, head, arm):
    import torch
    from torch import nn
    from torch.nn import functional as F

    weights=(1.,) if arm==ARMS[0] else (.2,.3,1.)
    divisor=sum(weights)
    eps=student.net.eva.norm.eps if arm==ARMS[0] else student.norms.eps

    class Objective(nn.Module):
        def __init__(self):
            super().__init__()
            self.student,self.head=student,head

        def forward(self, image, references):
            h14, z_ref, a_ref, p_ref = references
            hidden, exits = self.student.alignment(image)
            shape=(hidden.shape[-1],)
            midpoint=F.mse_loss(F.layer_norm(hidden.float(),shape,eps=eps),
                                F.layer_norm(h14.float(),shape,eps=eps))
            terms=[]
            total=.2*midpoint
            for weight,z in zip(weights, exits):
                a,p=self.head(z)
                cos_z=F.cosine_similarity(z.float(),z_ref.float(),dim=-1).mean()
                cos_a=F.cosine_similarity(a.float(),a_ref.float(),dim=-1).mean()
                cos_p=F.cosine_similarity(p.float(),p_ref.float(),dim=-1).mean()
                loss=(1-cos_z)+(1-cos_a)+(1-cos_p)
                total=total+(weight/divisor)*loss
                terms.extend((loss,cos_z,cos_a,cos_p))
            return total, torch.stack((total,midpoint,*terms)).detach()
    return Objective()


def cpu_protocol():
    import torch
    from align import SemanticHead
    from stage1_v3_model import build_v3, parameter_table
    from stage1_v3_flops import cpu_test
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("Use CUDA_VISIBLE_DEVICES='' for CPU verification")
    torch.set_num_threads(2)
    head=SemanticHead("cpu")
    report={"status":"complete","official_weights":str(OFFICIAL),"teacher_checkpoint_sha256":digest(OFFICIAL),
            "cuda_visible_devices":"","tested":{}}
    with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        x=torch.rand((MICRO,1,24,24,24)) * 2 - 1
        targets=(torch.randn(MICRO,27,864),torch.randn(MICRO,27,864),
                 torch.randn(MICRO,768),torch.randn(MICRO,768))
        for arm in ARMS:
            model=build_v3(arm).train()
            table=parameter_table(model,arm)
            atomic(OUT/(arm+".parameters.json"), table)
            objective=make_objective(model,head,arm)
            with torch.autocast("cpu",dtype=torch.bfloat16):
                torch.manual_seed(17)
                loss,terms=objective(x,targets)
                traced=torch.compile(objective,backend="eager",fullgraph=True,dynamic=False)
                torch.manual_seed(17)
                traced_loss,traced_terms=traced(x,targets)
            torch.testing.assert_close(traced_terms,terms,atol=2e-5,rtol=0.)
            torch.testing.assert_close(traced_loss,loss,atol=2e-5,rtol=0.)
            del traced,traced_loss,traced_terms
            loss.backward()
            if (not torch.isfinite(terms).all() or not torch.isfinite(loss) or not loss.requires_grad
                    or any(p.grad is not None for p in head.parameters())
                    or any(p.grad is not None for p in model.up_projection.parameters())):
                raise ValueError(f"Frozen modules or alignment gradients incorrect in {arm}")
            for name,param in model.named_parameters():
                if param.requires_grad and (param.grad is None or not torch.isfinite(param.grad).all()):
                    raise ValueError(f"Missing or nonfinite trainable gradient: {arm}/{name}")
            if arm==ARMS[1]:
                for name,param in model.coda_norms.named_parameters():
                    if not all(param.grad[i].abs().sum()>0 for i in range(3)):
                        raise ValueError(f"One exit has no gradient into {name}")
            weights=[1.] if arm==ARMS[0] else [.2,.3,1.]
            reconstructed=.2*terms[1]+sum(w*t for w,t in zip(weights,terms[2::4]))/sum(weights)
            torch.testing.assert_close(reconstructed,loss,atol=2e-6,rtol=0.)
            stochastic_depth=[float(m.drop_prob) for m in model.modules()
                              if getattr(m,"drop_prob",0)>0 and m.training]
            report["tested"][arm]={"parameters":table["total"], "trainable":table["trainable_encoder"],
                "training_mode":True,"tested_microbatch":MICRO,"nonzero_drop_path_modules":len(stochastic_depth),
                "maximum_drop_path_probability":max(stochastic_depth,default=0.),
                "gradient_test_tokens":27,"fullgraph_cpu_capture":"passed", "loss":float(loss.detach()),"components":terms.tolist(),
                "parameter_table_sha256":digest(OUT/(arm+".parameters.json"))}
            del objective,model
    report["compiled_flops_cpu_test"]=cpu_test()
    report["source_sha256"]={name:digest(CODE/name) for name in
        ("stage1_v3_pair.py","stage1_v3_model.py","stage1_v3_data.py","stage1_v3_flops.py")}
    atomic(OUT/"protocol_cpu.json",report)
    print("Stage-I objectives, all encoder gradients and official checkpoint digest verified on CPU",flush=True)


def training_profile(run):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as counter:
        result=run()
    ops={str(k):int(v) for k,v in counter.get_flop_counts()["Global"].items()}
    if not ops or not any("mm" in k for k in ops) or not any("attention" in k for k in ops):
        raise RuntimeError(f"Operator accounting missed matrix products or attention: {ops}")
    return result,{"total":int(counter.get_total_flops()), "by_operator":ops}


def metric_row(arm, vector):
    names=["loss","midpoint_ln_mse"]
    for depth in ((8,) if arm==ARMS[0] else (8,12,16)):
        names.extend([f"l{depth}",f"cos_tokens_l{depth}",f"cos_attn_l{depth}",f"cos_proj_l{depth}"])
    numbers=vector.tolist()
    if len(numbers)!=len(names) or not all(map(math.isfinite,numbers)):
        raise FloatingPointError(f"Invalid {arm} alignment metrics")
    return dict(zip(names,numbers))


def validate(models,head,fixture,device):
    import torch
    from sklearn.metrics import roc_auc_score
    from torch.nn import functional as F
    start=time.monotonic()
    images=np.load(fixture["val26.npy"]["path"],mmap_mode="r",allow_pickle=False)
    texts=F.normalize(torch.from_numpy(np.load(fixture["prompts.npy"]["path"])).to(device).float(),dim=1)
    labels=[r["label"] for r in fixture["rows"]]
    if images.shape!=(26,1,192,192,192) or texts.shape!=(6,768):
        raise ValueError("Expected exactly 26 held-out image crops and 3 locked prompt pairs")
    scores={arm:{} for arm in ARMS}
    with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
        for arm in ARMS:
            model=models[arm].eval()
            for i in range(0,26,2):
                image=torch.from_numpy(np.array(images[i:i+2])).to(device)
                for depth,z in model.tokens(image, None).items():
                    a,_=head(z)
                    with torch.autocast("cuda",enabled=False):
                        cosine=F.normalize(a.float(),dim=1) @ texts.T
                        diff=(cosine[:,::2]-cosine[:,1::2]).mean(dim=1)
                    scores[arm].setdefault(str(depth),[]).extend(diff.cpu().tolist())
    roc={arm:{d:float(roc_auc_score(labels,s)) for d,s in scores[arm].items()} for arm in ARMS}
    delta=roc[ARMS[1]]["16"]-roc[ARMS[0]]["8"]
    return {"status":"complete","purpose":"internal degradation warning","n_patients":13,"n_crops":26,
            "metric":"AUROC; mean of three locked positive-minus-negative cosine contrasts",
            "roc_auc":roc,"labels":labels,"scores":scores,"delta_v3_l16_minus_shallow":delta,
            "warning":bool(delta<-.01), "warning_threshold":-.01,"wall_seconds":time.monotonic()-start,
            "fixture_manifest_sha256":digest(OUT/"validation/manifest.json")}


def train():
    import torch
    from align import SemanticHead, Teacher
    from safetensors.torch import save_file
    from stage1_v3_model import build_v3, e1_models, parameter_table
    from stage1_v3_flops import compile_counted, executed_flops
    from torch.nn.attention import sdpa_kernel, SDPBackend

    began=time.monotonic()
    gates=check_sanity()
    protocol=read(OUT/"protocol_cpu.json")
    if (protocol["status"]!="complete" or protocol["teacher_checkpoint_sha256"]!=digest(OFFICIAL)
            or any(value!=digest(CODE/name) for name,value in protocol["source_sha256"].items())):
        raise ValueError("Official weights or v3 sources differ from CPU verification")
    source=read(OUT/"source_inventory.json")
    plan=read(OUT/"crop_plan.json")
    train_ids=validate_plan(plan,source)
    leakage_report=leakage(source)
    physical=read(OUT/"physical_hu.json")
    train_sha=train_manifest_sha(source["rows"])
    if (physical["status"]!="complete" or physical["verified_image_payloads"]!=683 or
            physical["verified_eligible_centers"]!=SLOTS or physical["audit_source_sha256"]!=digest(CODE/"stage1_v3_data.py") or
            physical["patient_manifest_sha256"]!=train_sha or physical["input_crop_stream_sha256"]!=plan["input_crop_stream_sha256"]):
        raise ValueError("Real physical-HU image verification differs from the locked training stream")
    for row in physical["rows"]:
        info=plan["images"][row["patient_id"]]
        s=Path(info["path"]).stat()
        if (s.st_size,s.st_mtime_ns,info["file_sha256"])!=(row["image_bytes"],row["image_mtime_ns"],row["image_sha256"]):
            raise ValueError(f"Image cache changed after CPU verification: {row['patient_id']}")
    fixture=validate_fixture(train_ids)
    common=dict(patient_manifest_sha256=train_sha, all_source_entries_sha256=source["patient_manifest_sha256"],
        input_crop_stream_sha256=plan["input_crop_stream_sha256"],
        teacher_checkpoint_sha256=protocol["teacher_checkpoint_sha256"],
        ctrate_catalog_sha256=leakage_report["ctrate_catalog_sha256"], protocol_sha256=digest(OUT/"protocol_cpu.json"))
    if RECEIPT.is_file() and read(RECEIPT).get("status")=="complete":
        old=read(RECEIPT)
        if (all(old.get(k)==v for k,v in common.items()) and
                all(digest(OUT/(arm+".safetensors"))==old["arms"][arm]["checkpoint_sha256"] for arm in ARMS)):
            return
        raise RuntimeError("A completed Stage-I run exists with different inputs or outputs")
    if not torch.cuda.is_available():
        raise RuntimeError("The governor must assign Stage-I a CUDA device")
    device=torch.device("cuda",0)
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark=False
    head=SemanticHead(device)

    class Targets(Teacher):
        def forward(self,image):
            return super().forward(image)[2:]
    teacher=Targets(e1_models.official().to(device,dtype=torch.bfloat16),head)
    models={arm:build_v3(arm).to(device).train() for arm in ARMS}
    objectives={arm:make_objective(models[arm],head,arm) for arm in ARMS}
    params={arm:[p for p in models[arm].parameters() if p.requires_grad] for arm in ARMS}
    optim={arm:torch.optim.AdamW(params[arm],lr=1e-4,betas=(.9,.98),weight_decay=.05,fused=True) for arm in ARMS}
    for arm in ARMS:
        if parameter_table(models[arm],arm)!=read(OUT/(arm+".parameters.json")):
            raise ValueError(f"Live {arm} parameter ownership differs from CPU export")
    compiled_graphs={name:{} for name in ("teacher",*ARMS)}
    compiled_teacher=compile_counted(teacher,compiled_graphs["teacher"])
    compiled={arm:compile_counted(objectives[arm],compiled_graphs[arm]) for arm in ARMS}
    init=bytes(32).hex()
    report=dict(status="running",started_utc=utc(),optimizer_step=0,target_steps=STEPS,
        seed=17,global_batch=GLOBAL,microbatch=MICRO,accumulation=ACCUM,
        optimizer={"name":"AdamW","lr":1e-4,"betas":[.9,.98],"weight_decay":.05,"grad_clip_norm":1.},
        execution="Both students consume each identical image and frozen target before advancing; one teacher forward per microbatch.",
        student_rng="Reset before each arm to 17 + 4*(one-based optimizer step - 1) + zero-based microbatch. Architecture-specific stochastic-depth draws cannot shift the other arm's stream.",
        digest_encoding="SHA256(prev32 || SHA256(each named tensor header length+JSON+contiguous native bytes)); initial chain is 32 zero bytes.",
        flops_method="First real microbatch eagerly counted by PyTorch FlopCounterMode. For every subsequent call, count registered operators in the actual Inductor AOT forward/backward partitions, including recomputed work, weighted by their executed call counts. Counts matrix, attention and convolution FLOPs; optimizer, elementwise operations and hardware utilization excluded.",
        training_sources=physical["cohorts"],training_patient_ids=len(train_ids),
        unique_training_raw_sha256=source["unique_training_raw_sha256"],
        within_training_byte_identical_images=source["within_training_byte_identical_images"],
        leakage_checks=leakage_report["checks"],identity_scope=leakage_report["identity_scope"],gates=gates,
        arms={arm:{"input_payload_sha256":init,"teacher_targets_sha256":init,
                   "parameters":str(OUT/(arm+".parameters.json"))} for arm in ARMS},
        profile={},history=[],**common)
    start_step=0
    previous_seconds=0.
    if CHECKPOINT.is_file():
        state=torch.load(CHECKPOINT,map_location="cpu",weights_only=True,mmap=True)
        if state["common"]!=common:
            raise ValueError("Training restart has incompatible crop, teacher or source identity")
        for arm in ARMS:
            models[arm].load_state_dict(state["models"][arm],strict=True)
            optim[arm].load_state_dict(state["optim"][arm])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"],device)
        report=state["report"]
        start_step=report["optimizer_step"]
        previous_seconds=report["training_wall_seconds"]
        del state
    atomic(RECEIPT,report)
    stream=CropStream(plan)
    sums={arm:None for arm in ARMS}
    elapsed_events={name:[] for name in ("teacher",*ARMS)}
    def batch(start):
        original=torch.from_numpy(np.stack([stream[i] for i in range(start,start+MICRO)]))
        return original.to(torch.bfloat16).pin_memory()
    def seconds():
        return previous_seconds+time.monotonic()-began
    with ThreadPoolExecutor(max_workers=1) as feeder, ThreadPoolExecutor(max_workers=1) as hashing, sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        future=feeder.submit(batch,start_step*GLOBAL) if start_step<STEPS else None
        for step in range(start_step+1,STEPS+1):
            if seconds()>=BUDGET_SECONDS:
                raise TimeoutError("Stage-I paired 90-minute budget exhausted")
            for arm in ARMS:
                optim[arm].zero_grad(set_to_none=True)
            for micro in range(ACCUM):
                pause_io()
                host=future.result()
                following=(step-1)*GLOBAL + (micro+1)*MICRO
                if following<SLOTS:
                    future=feeder.submit(batch,following)
                image=host.to(device,non_blocking=True)
                first=(step==1 and micro==0)
                teacher_begin=torch.cuda.Event(enable_timing=True)
                teacher_begin.record()
                def teacher_forward():
                    with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
                        return (teacher if first else compiled_teacher)(image)
                if first:
                    refs,report["profile"]["teacher"]=training_profile(teacher_forward)
                else:
                    refs=teacher_forward()
                def hash_micro(host_image, targets):
                    return (tensor_bytes_sha256([("image",host_image)]),
                            tensor_bytes_sha256(zip(TARGET_NAMES,targets)))
                # Explicit event orders D2H on the hashing thread after the teacher producer.
                produced=torch.cuda.Event()
                produced.record()
                teacher_end=torch.cuda.Event(enable_timing=True)
                teacher_end.record()
                elapsed_events["teacher"].append((teacher_begin,teacher_end))
                def hash_after(event,host_image,targets):
                    event.synchronize()
                    return hash_micro(host_image,targets)
                digests=hashing.submit(hash_after,produced,host,refs)
                for arm in ARMS:
                    torch.manual_seed(17+(step-1)*ACCUM+micro)
                    arm_begin=torch.cuda.Event(enable_timing=True)
                    arm_begin.record()
                    def backward():
                        with torch.autocast("cuda",dtype=torch.bfloat16):
                            loss,parts=(objectives[arm] if first else compiled[arm])(image,refs)
                        (loss/ACCUM).backward()
                        return parts
                    if first:
                        parts,report["profile"][arm]=training_profile(backward)
                    else:
                        parts=backward()
                    sums[arm]=parts.double() if sums[arm] is None else sums[arm]+parts
                    arm_end=torch.cuda.Event(enable_timing=True)
                    arm_end.record()
                    elapsed_events[arm].append((arm_begin,arm_end))
                got_image,got_targets=digests.result()
                for arm in ARMS:
                    a=report["arms"][arm]
                    a["input_payload_sha256"]=advance(a["input_payload_sha256"],got_image)
                    a["teacher_targets_sha256"]=advance(a["teacher_targets_sha256"],got_targets)
                del refs,digests,parts,host,image
            for arm in ARMS:
                torch.nn.utils.clip_grad_norm_(params[arm],1.,error_if_nonfinite=True,foreach=True)
                optim[arm].step()
            if step%INTERVAL==0:
                torch.cuda.synchronize(device)
                report["compiled_profile"]=compiled_graphs
                row={"step":step,"wall_seconds":seconds(),"crops_consumed":step*GLOBAL,
                    "eager_microbatches_executed":1,"compiled_microbatches_executed":step*ACCUM-1,
                    "teacher_forward_flops_cumulative":executed_flops(report["profile"]["teacher"],
                        compiled_graphs["teacher"],step*ACCUM,("forward",))}
                previous_wall=report["history"][-1]["wall_seconds"] if report["history"] else 0.
                row["interval_wall_seconds"]=row["wall_seconds"]-previous_wall
                row["interval_cuda_stream_seconds"]={name:sum(a.elapsed_time(b) for a,b in events)/1000
                                                      for name,events in elapsed_events.items()}
                elapsed_events={name:[] for name in elapsed_events}
                for arm in ARMS:
                    row[arm]=metric_row(arm,sums[arm]/(ACCUM*INTERVAL))
                    total_flops=executed_flops(report["profile"][arm],compiled_graphs[arm],step*ACCUM,("forward","backward"))
                    previous_flops=report["history"][-1][arm]["training_flops_cumulative"] if report["history"] else 0
                    row[arm]["training_flops_cumulative"]=total_flops
                    row[arm]["training_flops_this_interval"]=total_flops-previous_flops
                    row[arm]["teacher_targets_sha256"]=report["arms"][arm]["teacher_targets_sha256"]
                    sums[arm]=None
                report["history"].append(row)
                report.update(optimizer_step=step,training_wall_seconds=seconds())
                atomic(RECEIPT,report)
                print(f"PAIRED_ALIGNMENT {step}/{STEPS} elapsed={seconds():.1f}",flush=True)
            if step%100==0:
                partial=CHECKPOINT.with_suffix(".partial")
                torch.save(dict(common=common,report=report,
                    models={a:models[a].state_dict() for a in ARMS},
                    optim={a:optim[a].state_dict() for a in ARMS},cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(device)),partial)
                os.replace(partial,CHECKPOINT)
    for k in ("teacher_targets_sha256","input_payload_sha256"):
        if report["arms"][ARMS[0]][k]!=report["arms"][ARMS[1]][k]:
            raise ValueError(f"Student {k} mismatch")
        report[k]=report["arms"][ARMS[0]][k]
    if len(report["history"])!=40 or report["optimizer_step"]!=STEPS:
        raise ValueError("Missing 25-step intervals or incomplete optimizer steps")
    for arm in ARMS:
        final=OUT/(arm+".safetensors")
        partial=final.with_suffix(".partial")
        save_file({n:t.detach().contiguous().cpu() for n,t in models[arm].state_dict().items()},str(partial),
                  metadata={"arm":arm,"steps":str(STEPS),"teacher_targets_sha256":report["teacher_targets_sha256"]})
        os.replace(partial,final)
        report["arms"][arm].update(checkpoint=str(final),checkpoint_sha256=digest(final),
            optimizer_steps=STEPS,crops=SLOTS,training_flops=report["history"][-1][arm]["training_flops_cumulative"])
    report["task06_val26"]=validate(models,head,fixture,device)
    if seconds()>BUDGET_SECONDS:
        raise TimeoutError("Stage-I validation and checkpoint publication exceeded the paired budget")
    report.update(status="complete",finished_utc=utc(),wall_seconds=seconds())
    atomic(RECEIPT,report)
    CHECKPOINT.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-protocol",action="store_true")
    args=parser.parse_args()
    bootstrap()
    import torch
    if args.cpu_protocol:
        cpu_protocol()
        return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"train.lock").open("a+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            with torch.inference_mode(False), torch.enable_grad():
                train()
        except Exception as exc:
            if RECEIPT.exists() and read(RECEIPT).get("status")=="running":
                d=read(RECEIPT)
                d.update(status="failed",error=f"{type(exc).__name__}: {exc}",stopped_utc=utc())
                atomic(RECEIPT,d)
            raise


if __name__=="__main__":
    main()
