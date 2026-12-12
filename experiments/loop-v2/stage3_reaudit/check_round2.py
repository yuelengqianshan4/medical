"""CPU-only independent checks of Round 2 outputs after GPU release."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import math
import os
from pathlib import Path

from reaudit_runtime import CODE, ROOT, GLOBAL_PAUSE, atomic_json, file_sha, setup_paths, utc
from round2_guard import DIR, BENCH, CT, check_frozen, read

S0="S0_Fixed_L16"
E2="E2_Fixed_L16"
MID="E2_Fixed_L12"
FAST="E2_Fixed_L8"
TWO="E2_Two_Tier_Voronoi_L12"
PRIMARY="E2_Three_Tier_Voronoi_L8_L12"
RANDOM="E2_Equal_Budget_Random_L8_L12"
NAMES=(S0,E2,MID,FAST,TWO,PRIMARY,RANDOM)
LP="exploratory_valid_patient_stratified_5fold_cv_lp"


def check_alignment():
    old=read(ROOT/"stage1_v3/round1/StageI_v3_pair.json")
    replay=read(DIR/"replayed_step875.json")
    final=read(ROOT/"StageI_v3_pair.json")
    audit=read(ROOT/"stage1_v3/result_audit.json")
    resume=read(ROOT/"stage1_v3/resumption_receipt.json")
    assert audit["status"]==resume["status"]==final["status"]=="complete"
    assert audit["source_receipt_sha256"]==resume["result_sha256"]==file_sha(ROOT/"StageI_v3_pair.json")
    assert resume["cumulative_active_seconds"]<=7200 and len(final["history"])==40
    assert old["history"][:32]==final["history"][:32] and replay["history"]==final["history"][:35]
    delta={}
    for arm in final["arms"]:
        for key in ("input_payload_sha256","teacher_targets_sha256"):
            assert old["arms"][arm][key]==replay["arms"][arm][key]
            assert final["arms"][arm][key]==final[key]
        delta[arm]=[b[arm]["loss"]-a[arm]["loss"] for a,b in zip(old["history"][32:],replay["history"][32:])]
        assert len(delta[arm])==3
    return dict(replayed_801_875_input_and_teacher_match=True,
                mean_loss_delta_by_interval_825_850_875=delta, result_sha256=resume["result_sha256"])


def check_ct():
    p=read(CT)
    assert p["status"]=="complete" and len(p["model_rows"])==11 and p["acquisitions"]==1564 and p["patients"]==1304
    assert p["round2"]["paired_result_sha256"]==file_sha(ROOT/"StageI_v3_pair.json")
    cv=p["nested_cv_protocol"]
    patients=list(itertools.chain.from_iterable(cv["outer_test_patients"]))
    assert len(patients)==len(set(patients))==1304 and len(cv["outer_test_patients"])==5
    old=read(ROOT/"CTRATE_PARTIAL_MISSING_ALIGNED_PAIR.json")["model_rows"]
    gallery=p["retrieval_protocol"]["primary_gallery"]
    for k,m in p["model_rows"].items():
        assert m[LP]["status"]=="complete" and len(m[LP]["folds"])==5
        assert len(m["retrieval_sensitivities"])==5
        assert m["retrieval"]["report_to_ct"]["n"]==gallery["n_unique_findings"]
        assert m["retrieval"]["ct_to_report"]["n"]==gallery["n_images"]
        if k in old:
            assert old[k][LP]==m[LP] and old[k]["features"]==m["features"]
        for prompt in ("short","period"):
            scores=m["prompt_scores"][prompt]
            assert len(scores["per_abnormality"])==18
            for n in ("16","18"):
                for metric in ("macro_auroc","macro_auprc"):
                    assert 0<=scores[n][metric]<=1
    boot=p["paired_patient_bootstrap"]
    assert boot["B"]==1000 and len(boot["comparisons"])==4
    for key,result in boot["comparisons"].items():
        a,b=[p["model_rows"][name] for name in key.split(" minus ")]
        for size in ("16","18"):
            score=result["classification"]["short"][size]["macro_auroc"]
            expected=a["prompt_scores"]["short"][size]["macro_auroc"]-b["prompt_scores"]["short"][size]["macro_auroc"]
            assert math.isclose(score["point"],expected,abs_tol=1e-12)
        for direction,stats in result["retrieval"].items():
            for metric in ("R@1","R@5","R@10"):
                expected=a["retrieval"][direction][metric]-b["retrieval"][direction][metric]
                assert math.isclose(stats[metric]["point"],expected,abs_tol=1e-12)
    return dict(historical_rows_verified=len(old),rows=11,outer_patients=len(patients),
                paired_comparisons=len(boot["comparisons"]),result_sha256=file_sha(CT))


def check_bench():
    import numpy as np
    import blosc2
    from voronoi_150ep import Grid
    bench=read(BENCH)
    guard=read(DIR/"bench_guard.json")
    assert bench["status"]==guard["status"]=="complete" and guard["output_sha256"]==file_sha(BENCH)
    assert guard["exclusive_hardware"] and guard["pause_released"] and not guard["other_compute_pids"]
    assert not bench["other_compute_pids"] and not bench["hardware"]["errors"] and not bench["pause_io"]["errors"]
    assert bench["new_compiled_graphs_during_timing"]==0 and bench["entry_sha256"]==file_sha(CODE/"bench_150ep_l8l12.py")
    telemetry=read(DIR/"bench_telemetry.json")
    assert len(telemetry["samples"])==guard["sample_count"]
    assert all(row["physical_device"]==1 and not row["other_compute_pids"] for row in telemetry["samples"])
    data=read(ROOT/"unit_tests_reaudit.json")
    cases=bench["cases"]
    order=bench["protocol"]["order"]
    assert set(order)==set(cases)==set(data["split"]["validation"]) and len(order)==98
    folder=Path(bench["case_directory"])
    def inspect_case(idx):
        patient=order[idx]
        item=cases[patient]
        assert item==read(folder/patient/"case.json")
        row=data["cases"][patient]
        grid=Grid.build(itertools.product(*row["axes"]),tuple(row["padded"]),tuple(slice(*s) for s in row["valid"]))
        assert item["coordinates"]==[list(c) for c in grid.coords]
        assert set(item["policies"])==set(NAMES)
        policies=item["policies"]
        primary=np.asarray(policies[PRIMARY]["route_ids"],dtype=np.uint8)
        positive=primary>0
        expected=primary.copy()
        expected[positive]=np.random.default_rng([17,idx]).permutation(primary[positive])
        assert expected.tolist()==policies[RANDOM]["route_ids"]
        assert 1 not in policies[TWO]["route_ids"]
        for name,policy in policies.items():
            ids=np.asarray(policy["route_ids"],dtype=np.uint8)
            assert len(ids)==len(grid.coords) and not np.any((ids==0)&grid.protected)
            assert hashlib.sha256(ids.tobytes()).hexdigest()==policy["route_sha256"]
            native=folder/patient/policy["native_prediction_file"]
            raw=blosc2.decompress2(native.read_bytes(),nthreads=1)
            assert len(raw)==math.prod(policy["native_prediction_shape"])
            assert hashlib.sha256(raw).hexdigest()==policy["native_prediction_sha256"]
            del raw
        return len(grid.coords)
    with ThreadPoolExecutor(max_workers=6) as pool:
        count=sum(pool.map(inspect_case,range(98)))
    assert count==9949
    records=[cases[patient]["policies"] for patient in order]
    draws=np.random.default_rng(17).integers(98,size=(10000,98))
    for name in NAMES:
        stats=bench["policies"][name]
        for space in ("native","preprocessed"):
            covered=sum(row[name]["safety"][space]["gt_tumor_voxels_uncovered"] for row in records)
            assert covered==stats["safety"][space]["gt_tumor_voxels_uncovered"]
        for metric,key in (("gpu_model_s","gpu_vs_S0"),("infer_and_restore_wall_s","e2e_vs_S0")):
            ratio=sum(r[S0]["timing"][metric] for r in records)/sum(r[name]["timing"][metric] for r in records)
            assert math.isclose(ratio,bench["speed_ratios_by_policy"][name][key],abs_tol=1e-12)
        for ref in (E2,MID,RANDOM,S0):
            if ref==name:
                continue
            for metric in ("mean_fg_dice","tumor"):
                def value(record):
                    m=record["metrics"]
                    return m["mean_fg_dice"] if metric=="mean_fg_dice" else m["regions"]["tumor"]["dice"]
                deltas=np.array([100*(value(r[name])-value(r[ref])) for r in records])
                ci=np.percentile(deltas[draws].mean(1),[2.5,97.5])
                effect=bench["paired_bootstrap_B10000"][name+"_minus_"+ref][metric]
                assert np.allclose(ci,effect["ci95_pp"],rtol=0,atol=1e-12)
                assert math.isclose(float(deltas.mean()),effect["mean_pp"],abs_tol=1e-12)
    return dict(cases=98,windows=count,native_and_route_digests=686,independent_paired_ci_count=48,
                verified_speed_ratios=14,result_sha256=file_sha(BENCH),other_compute_pids=[])


if __name__=="__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="" or GLOBAL_PAUSE.exists():
        raise RuntimeError("CPU audit requires enabled assertions after PAUSE_IO release")
    setup_paths()
    state=read(DIR/"status.json")
    assert state["terminal"] and state["phase"]=="complete"
    assert state["elapsed_s"]<=3300 and state["part_a_elapsed_s"]<=1500 and state["jobs"]["bench"]["elapsed_s"]<=1800
    check_frozen()
    result=dict(status="complete",entry_sha256=file_sha(__file__),alignment=check_alignment(),
                ct=check_ct(),benchmark=check_bench(),finished_utc=utc())
    atomic_json(DIR/"checked.json",result)
    print(result)

