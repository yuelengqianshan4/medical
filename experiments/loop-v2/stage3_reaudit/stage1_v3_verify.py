"""Independent CPU replay of Stage-I inputs and final results."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np

from stage1_v3_data import (COUNTS, CropStream, DATA, OUT, ROOT, atomic, compact_sha,
                            digest, pause_io, read, train_manifest_sha)


def active_contract(result, receipt_path):
    """Reconcile the Round-2 active-time authorization with the retained original worker evidence."""
    from datetime import datetime
    from reaudit_runtime import CODE
    from stage1_v3_shared_budget import shared_contract

    receipt = read(receipt_path)
    prior = read(OUT / "incomplete_result_audit.json")
    checkpoint = prior["restart_checkpoint"]
    saved = OUT / "round1" / "StageI_v3_pair.json"
    protocol = read(OUT / "protocol_cpu.json")
    shared_contract(result)
    restart_sha = "dd4ad56d4340a67b556e9dba03be679a7e156c688ca69002552e6fd785c143f8"
    if (receipt["status"] != "complete" or receipt["start_step"] != 800
            or receipt["budget_seconds"] != 7200 or checkpoint["paired_optimizer_steps"] != 800
            or checkpoint["next_zero_based_crop_slot"] != 12800 or checkpoint["sha256"] != restart_sha
            or receipt["restart_sha256"] != restart_sha or digest(OUT / "restart.pt") != restart_sha):
        raise ValueError("Resumption checkpoint or authorized Round-2 budget differs")
    if (not receipt["prior_progress_sha256"] == prior["last_progress"]["sha256"] == digest(saved)
            or not receipt["cpu_protocol_sha256"] == prior["cpu_protocol_sha256"] == digest(OUT / "protocol_cpu.json")
            or not receipt["training_entry_sha256"] == prior["training_entry_sha256"] == digest(CODE / "stage1_v3_pair.py")
            or receipt["result_sha256"] != digest(ROOT / "StageI_v3_pair.json")
            or any(digest(CODE / name) != value for name, value in protocol["source_sha256"].items())):
        raise ValueError("Round-1 ledger, source or Round-2 receipt identity differs")
    old = read(saved)
    if (old["optimizer_step"] != 875 or len(old["history"]) != 35
            or old["history"][:32] != result["history"][:32] or old["started_utc"] != result["started_utc"]):
        raise ValueError("Published history does not retain the Step 800 checkpoint prefix")
    for arm, chain in checkpoint["per_arm_chains"].items():
        if chain["teacher_targets_sha256"] != result["history"][31][arm]["teacher_targets_sha256"]:
            raise ValueError(f"Teacher target chain differs at checkpoint for {arm}")
    def stamp(value):
        return datetime.fromisoformat(value).timestamp()
    resumed = stamp(receipt["resumed_utc"])
    ended = stamp(receipt["finished_utc"])
    pause = resumed - stamp(prior["worker_finished_utc"])
    old_worker = stamp(prior["worker_finished_utc"]) - stamp(prior["worker_started_utc"])
    cumulative = old_worker + receipt["resumed_wall_seconds"]
    if (not 0 < receipt["resumed_wall_seconds"] <= 1500 or pause < 0
            or abs(receipt["previous_worker_seconds"] - old_worker) > .01
            or abs(receipt["pause_seconds"] - pause) > .1
            or abs(ended - resumed - receipt["resumed_wall_seconds"]) > 1.
            or abs(cumulative - receipt["cumulative_active_seconds"]) > .1
            or not 0 < cumulative <= 7200 or not 0 < receipt["cumulative_active_seconds"] <= 7200):
        raise ValueError("Round-2 inactive pause or total active worker duration disagrees")
    ckpt_seconds = receipt["checkpoint_active_seconds"]
    if (not old["history"][31]["wall_seconds"] <= ckpt_seconds < old["history"][32]["wall_seconds"]
            or not resumed <= stamp(result["finished_utc"]) <= ended + 1.
            or receipt["training_wall_seconds"] != result["training_wall_seconds"]
            or not ckpt_seconds < result["training_wall_seconds"] <= result["wall_seconds"] <= 7200
            or result["wall_seconds"] - ckpt_seconds > receipt["resumed_wall_seconds"] + 1.):
        raise ValueError("Round-2 training and export times do not fit the active worker interval")
    return dict(budget_seconds=7200, basis="Round-2 Finalization Addendum, R2-A active worker time",
                prior_worker_seconds=old_worker, pause_seconds=pause, resumed_wall_seconds=receipt["resumed_wall_seconds"],
                cumulative_active_seconds=cumulative, checkpoint_active_seconds=ckpt_seconds,
                training_wall_seconds=result["training_wall_seconds"], checkpoint_sha256=restart_sha,
                prior_progress_sha256=digest(saved), resumption_receipt_sha256=digest(receipt_path),
                retained_intervals=32, resumed_intervals=8, repeated_steps_from_interrupted_worker=75)


def verify_interval_ledger(result):
    history = result["history"]
    if [row["step"] for row in history] != list(range(25, 1001, 25)):
        raise ValueError("Incomplete 25-step training ledger")
    for key in ("teacher_targets_sha256", "input_payload_sha256"):
        if len(bytes.fromhex(result[key])) != 32 or int(result[key], 16) == 0:
            raise ValueError(f"Invalid matched digest for {key}")
    previous = 0.
    teacher_eager = sum(result["profile"]["teacher"]["by_operator"].values())
    teacher_compiled = sum(result["compiled_profile"]["teacher"]["forward"]["by_operator"].values())
    for row in history:
        step = row["step"]
        targets = row["S2a_v3_aligned"]["teacher_targets_sha256"]
        if (targets != row["StageI_v3"]["teacher_targets_sha256"] or len(bytes.fromhex(targets)) != 32
                or step == 1000 and targets != result["teacher_targets_sha256"]):
            raise ValueError(f"Teacher target digest disagreement at step {step}")
        if (not previous < row["wall_seconds"] <= result["training_wall_seconds"]
                or abs(row["wall_seconds"] - previous - row["interval_wall_seconds"]) > .01
                or row["crops_consumed"] != 16 * step or row["eager_microbatches_executed"] != 1
                or row["compiled_microbatches_executed"] != 4 * step - 1
                or row["teacher_forward_flops_cumulative"] != teacher_eager + (step * 4 - 1) * teacher_compiled):
            raise ValueError(f"Time, batch or teacher operator accounting mismatch at step {step}")
        previous = row["wall_seconds"]


def verify_results():
    from datetime import datetime
    from reaudit_runtime import setup_paths,utc
    from stage1_v3_shared_budget import CERT,shared_contract
    setup_paths()
    from safetensors import safe_open
    from sklearn.metrics import roc_auc_score
    result=read(ROOT/"StageI_v3_pair.json")
    budget_seconds=5400
    wall_contract={"budget_seconds":budget_seconds}
    resume=OUT/"resumption_receipt.json"
    if resume.is_file():
        wall_contract=active_contract(result,resume)
        budget_seconds=wall_contract["budget_seconds"]
    elif CERT.is_file():
        cert=shared_contract(result)
        budget_seconds=7200
        finished=datetime.fromisoformat(result["finished_utc"]).timestamp()
        physical_seconds=finished-cert["phase_begin_epoch"]
        if not (0 < physical_seconds <= budget_seconds and finished <= cert["deadline_epoch"]):
            raise ValueError("Final Stage-I publication exceeds the original absolute shared-window deadline")
        wall_contract={"budget_seconds":budget_seconds,"first_attempt":cert["first_attempt"],
                       "physical_phase_seconds":physical_seconds,"phase_begin_epoch":cert["phase_begin_epoch"],
                       "deadline_epoch":cert["deadline_epoch"],"authorization_sha256":digest(CERT)}
    if result["status"]!="complete" or result["optimizer_step"]!=1000 or not 0 < result["training_wall_seconds"] <= result["wall_seconds"] <= budget_seconds:
        raise ValueError("Missing complete matched update budget")
    ready=read(OUT/"readiness.json")
    if any(result[k]!=ready[k] for k in ("patient_manifest_sha256","input_crop_stream_sha256")):
        raise ValueError("Completed training input identity differs from CPU replay")
    verify_interval_ledger(result)
    verified={}
    for arm,weights in (("S2a_v3_aligned",[1.]),("StageI_v3",[.2,.3,1.])):
        a=result["arms"][arm]
        if (a["input_payload_sha256"]!=result["input_payload_sha256"] or
                a["teacher_targets_sha256"]!=result["teacher_targets_sha256"] or
                a["optimizer_steps"]!=1000 or a["crops"]!=16000):
            raise ValueError(f"Matched input or target digest mismatch in {arm}")
        checkpoint=OUT/(arm+".safetensors")
        if str(checkpoint)!=a["checkpoint"] or digest(checkpoint)!=a["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint digest mismatch in {arm}")
        table=read(OUT/(arm+".parameters.json"))
        with safe_open(str(checkpoint),framework="numpy") as f:
            meta=f.metadata()
            if (meta["steps"]!="1000" or meta["arm"]!=arm or meta["teacher_targets_sha256"]!=result["teacher_targets_sha256"]):
                raise ValueError(f"Checkpoint metadata mismatch in {arm}")
            for par in table["parameters"]:
                if f.get_slice(par["name"]).get_shape()!=par["shape"]:
                    raise ValueError(f"Checkpoint shape mismatch for {arm}/{par['name']}")
        previous_flops=0
        for entry in result["history"]:
            n=entry["step"]*4
            e=entry[arm]
            eager=sum(result["profile"][arm]["by_operator"].values())
            partitions=result["compiled_profile"][arm]
            compiled=sum(sum(p["by_operator"].values()) for p in partitions.values())
            total=eager+(n-1)*compiled
            if (set(partitions)!={"forward","backward"} or total!=e["training_flops_cumulative"]
                    or total-previous_flops!=e["training_flops_this_interval"]):
                raise ValueError(f"FLOP ledger mismatch at {arm} step {entry['step']}")
            depths=(8,) if len(weights)==1 else (8,12,16)
            for d in depths:
                loss=sum(1.-e[f"cos_{k}_l{d}"] for k in ("tokens","attn","proj"))
                if abs(loss-e[f"l{d}"])>1.e-5:
                    raise ValueError(f"Cosine loss components do not close for {arm} L{d}")
            combined=.2*e["midpoint_ln_mse"]+sum(w*e[f"l{d}"] for w,d in zip(weights,depths))/sum(weights)
            if abs(combined-e["loss"])>1.e-5 or not np.isfinite(combined):
                raise ValueError(f"Weighted alignment objective does not close for {arm}")
            previous_flops=total
        if a["training_flops"]!=previous_flops:
            raise ValueError(f"Final training FLOPs mismatch for {arm}")
        verified[arm]={"checkpoint_sha256":a["checkpoint_sha256"],"parameters":table["total"],
                       "registered_model_flops":previous_flops,"intervals":40}
    val=result["task06_val26"]
    fixture=read(OUT/"validation/manifest.json")
    y=[r["label"] for r in fixture["rows"]]
    if y!=val["labels"] or len(y)!=26 or len({r["patient_id"] for r in fixture["rows"]})!=13:
        raise ValueError("Held-out warning membership mismatch")
    if val["fixture_manifest_sha256"]!=digest(OUT/"validation/manifest.json") or val["status"]!="complete":
        raise ValueError("Unexpected held-out validation fixture provenance")
    if {arm:set(depths) for arm,depths in val["scores"].items()} != {"S2a_v3_aligned":{"8"}, "StageI_v3":{"8","12","16"}}:
        raise ValueError("Expected all four held-out exit scores")
    for arm,depths in val["scores"].items():
        for depth,scores in depths.items():
            if abs(roc_auc_score(y,scores)-val["roc_auc"][arm][depth])>1e-12:
                raise ValueError(f"Independent held-out AUROC mismatch for {arm} L{depth}")
    delta=val["roc_auc"]["StageI_v3"]["16"]-val["roc_auc"]["S2a_v3_aligned"]["8"]
    if val["warning"]!=(delta<-.01) or abs(delta-val["delta_v3_l16_minus_shallow"])>1e-12:
        raise ValueError("Held-out warning threshold mismatch")
    atomic(OUT/"result_audit.json",dict(status="complete",utc=utc(),verified=verified,wall_seconds=result["wall_seconds"],wall_contract=wall_contract,
           training_wall_seconds=result["training_wall_seconds"],intervals_verified=len(result["history"]),
           verifier_sha256=digest(Path(__file__)), matched_payload_and_teacher_digests=True,
           patient_manifest_sha256=result["patient_manifest_sha256"],input_payload_sha256=result["input_payload_sha256"],
           teacher_targets_sha256=result["teacher_targets_sha256"],val26_delta=delta,val26_warning=val["warning"],
           source_receipt_sha256=digest(ROOT/"StageI_v3_pair.json")))
    print("Independent matched training and held-out results audit passed",flush=True)


def wait_for_result():
    queue=ROOT/"queue_status.json"
    final=ROOT/"StageI_v3_pair.json"
    while True:
        if final.is_file() and read(final).get("status")=="complete":
            verify_results()
            return
        state=read(queue)
        if state.get("terminal") or time.time()>state["hard_deadline_epoch"]+180:
            print("Queue ended without two completed Stage-I arms",flush=True)
            return
        time.sleep(45)


def replay():
    from reaudit_runtime import CODE, bootstrap, utc
    bootstrap()
    import nibabel as nib
    from nibabel.processing import resample_from_to
    from stage1_v3_pair import check_sanity, validate_fixture, validate_plan
    source=read(OUT/"source_inventory.json")
    plan=read(OUT/"crop_plan.json")
    qa=read(OUT/"physical_hu.json")
    protocol=read(OUT/"protocol_cpu.json")
    if (qa["status"]!="complete" or qa["audit_source_sha256"]!=digest(CODE/"stage1_v3_data.py")
            or protocol["status"]!="complete" or any(digest(CODE/k)!=v for k,v in protocol["source_sha256"].items())):
        raise RuntimeError("Required CPU source-bound preflights have not passed")
    patients=validate_plan(plan,source)
    val=validate_fixture(patients)
    gates=check_sanity()
    rows=[r for r in source["rows"] if r["split"]=="train"]
    train_sha=train_manifest_sha(rows)
    manifest=sorted((r["task"],r["patient_id"],r["sha256"]) for r in rows)
    atomic(OUT/"training_patient_manifest.json",dict(status="complete",rows=manifest,
           columns=["dataset","source_patient_id","raw_compressed_nifti_sha256"],sha256=train_sha,
           distinct_source_patient_ids=683,distinct_raw_image_hashes=len({r[2] for r in manifest})))
    rng=np.random.default_rng(17)
    permutations=np.concatenate([rng.permutation(len(rows)) for _ in range(24)])[:16000]
    if [r[1] for r in plan["samples"]]!=[rows[i]["patient_id"] for i in permutations]:
        raise ValueError("Independent regeneration of the 16,000-patient schedule disagrees")
    allowed_raw={str(Path(r["path"])) for r in rows}
    opened=Counter()
    actual_raw=set()
    def image_access(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes)):
            return
        p=Path(os.fsdecode(args[0]))
        if not p.is_relative_to(DATA):
            return
        if p.name.endswith((".nii",".nii.gz")):
            if str(p) not in allowed_raw:
                raise ValueError(f"Unexpected raw input during independent physical replay: {p}")
            actual_raw.add(str(p))
            opened["training_image_nifti_opens"]+=1
        if p.name.endswith((".npy",".npz")):
            if p.name!="ct.npy" or not p.is_relative_to(ROOT/"cache/stage1_v3_ct/images"):
                raise ValueError(f"Unexpected volume array during independent physical replay: {p}")
            opened["training_physical_ct_cache_opens"]+=1
        if p.name=="vlm.json" or any(k in p.parts for k in ("labelsTr","labelsTs","labels")):
            raise ValueError(f"Annotation input attempted during independent physical replay: {p}")
    sys.addaudithook(image_access)
    probes=[]
    for task in COUNTS:
        pause_io()
        row=min((r for r in rows if r["task"]==task),
                key=lambda r:hashlib.sha256(("Stage-I-v3-replay:"+r["patient_id"]).encode()).digest())
        case=row["patient_id"]
        raw=Path(row["path"])
        if digest(raw)!=row["sha256"]:
            raise ValueError(f"Raw NIfTI digest changed for {case}")
        source_img=nib.as_closest_canonical(nib.load(raw))
        hu=source_img.get_fdata(dtype=np.float32)
        B=source_img.affine[:3,:3]
        sp=np.linalg.norm(B,axis=0)
        basis=2.*B/sp
        first_edge=nib.affines.apply_affine(source_img.affine,[-.5,-.5,-.5])
        aff=np.eye(4)
        aff[:3,:3]=basis
        aff[:3,3]=first_edge+basis@np.full(3,.5)
        shape=tuple(int(np.ceil(n*s/2.)) for n,s in zip(hu.shape,sp))
        hu2=np.asarray(resample_from_to(nib.Nifti1Image(hu,source_img.affine),
                         (shape,aff),order=1,cval=-1000.).dataobj)
        expected=np.clip(hu2,-1000.,1000.)/1000.
        cached=np.load(plan["images"][case]["path"],mmap_mode="r",allow_pickle=False)
        if not np.array_equal(expected.astype(np.float16),cached):
            raise ValueError(f"Raw-HU replay differs from the physical CT cache for {case}")
        qualified=np.flatnonzero(hu2> -900.)
        records=[r for r in plan["samples"] if r[1]==case]
        for slot,_,start,flips in records:
            single=np.random.default_rng([17,slot])
            chosen=qualified[single.integers(qualified.size)]
            center=np.asarray(np.unravel_index(chosen,hu2.shape))
            if (start!=(center-80).tolist() or flips!=single.integers(0,2,3).tolist()):
                raise ValueError(f"Uniform physical-HU center or flip replay differs at {slot}")
        slot,_,start,flips=records[0]
        origin=np.asarray(start); high=origin+160
        bounded=cached[tuple(slice(max(0,int(a)),min(int(b),n)) for a,b,n in zip(origin,high,cached.shape))]
        padded=np.pad(bounded,[(max(0,int(-a)),max(0,int(b-n))) for a,b,n in zip(origin,high,cached.shape)],
                      constant_values=cached.min())
        tile=np.ascontiguousarray(np.flip(padded,axis=tuple(i for i,f in enumerate(flips) if f)))
        if not np.array_equal(CropStream(plan)[slot][0],tile):
            raise ValueError(f"Padded and flipped physical tile replay differs at {slot}")
        probes.append(dict(dataset=task,patient_id=case,checked_slots=len(records),raw_sha256=row["sha256"],
                           physical_cache_shape=list(cached.shape),raw_min_max_hu=[float(hu.min()),float(hu.max())],
                           first_tile_slot=slot,first_tile_sha256=hashlib.sha256(tile).hexdigest()))
    if len(actual_raw)!=3:
        raise RuntimeError("Expected one original raw CT per dataset in the independent replay")
    atomic(OUT/"readiness.json",dict(status="complete",utc=utc(),cpu_only=True,training_patient_ids=len(patients),
        unique_training_raw_sha256=source["unique_training_raw_sha256"],patient_manifest_sha256=train_sha,
        input_crop_stream_sha256=plan["input_crop_stream_sha256"],actual_hu_caches_sha_verified=qa["verified_image_payloads"],
        actual_eligible_centers_verified=qa["verified_eligible_centers"],regenerated_patient_schedule_slots=len(permutations),
        independent_raw_replay=probes,image_open_audit=dict(opened),observed_annotation_opens=0,
        heldout_patients=13,heldout_crops=len(val["rows"]),heldout_training_id_intersection=[],
        validation_identity_scope=read(OUT/"leakage.json")["identity_scope"],
        cpu_source_sha256=protocol["source_sha256"],verification_script_sha256=digest(Path(__file__)),gates=gates))
    print("All actual inputs and locked Stage-I gates ready",flush=True)


if __name__=="__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("Independent input verification is CPU-only")
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--results",action="store_true")
    group.add_argument("--watch-results",action="store_true")
    args=parser.parse_args()
    if args.watch_results:
        wait_for_result()
    elif args.results:
        verify_results()
    else:
        replay()
