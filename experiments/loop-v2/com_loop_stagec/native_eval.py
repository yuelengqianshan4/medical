"""Fold-0 evaluation of the final Stage C checkpoints and paired native-grid scores."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np


LOOP = Path("/home/root123/ddw/primus-baseline/experiments/loop-v2")
KITS = "KiTS23"
NAMES = {"Lung": "Dataset006_Lung", "Hepatic": "Dataset008_HepaticVessel", KITS: "Dataset220_KiTS2023"}
SIZE = {"Lung": 13, "Hepatic": 61, KITS: 98}
FILES = {"Lung": "LUNG_150EP_NATIVE_BENCHMARK.json",
         "Hepatic": "HEPATIC_150EP_NATIVE_BENCHMARK.json",
         KITS: "KITS23_150EP_COM_LOOP_BENCHMARK.json"}
REGIONS = {"Lung": {"tumor": 1}, "Hepatic": {"vessel": 1, "tumor": 2},
           KITS: {"kidney_and_masses": (1, 2, 3), "masses": (2, 3), "tumor": 2}}
KITS_TOL = dict(kidney_and_masses=1.0330772532390826, masses=1.1328796488598762,
                tumor=1.1498198361434828)
MSD_TOL = 2.0  # Secondary metric convention from stage3_iter2/organ_eval.py.
BOOTSTRAPS = 10_000
PRIMARY, SECONDARY = "official_8view", "fast_1view"


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    staging.replace(path)


def _pilot(out):
    # Use the same archived surface-distance implementation as frozen seed 17.
    if str(LOOP / "infra") not in sys.path:
        sys.path.insert(0, str(LOOP / "infra"))
    import pilot_runner
    pilot_runner.CACHE = out / "cache"
    pilot_runner._surface_impl()
    return pilot_runner


def _fold(out, dataset):
    prep = out / "nnUNet_preprocessed" / NAMES[dataset]
    val = sorted(_read(prep / "splits_final.json")[0]["val"])
    if len(val) != SIZE[dataset] or len(set(val)) != len(val):
        raise ValueError(f"{dataset} validation split has missing or duplicate cases")
    return prep, val


def _fast_kits(trainer, val, pilot):
    """Match Wave3/Frozen_S0_150ep_eval.json, including unpadded final window groups."""
    import torch
    for folder in ("stage2", "stage3_clean"):
        sys.path.insert(0, str(LOOP / folder))
    import bench_clean
    import fast_val as fv

    data = Path(trainer.preprocessed_dataset_folder)
    geometry = (trainer.plans_manager, trainer.configuration_manager, trainer.label_manager, trainer.dataset_json, ())
    device = trainer.device
    # Called only after official validation. Match Wave 3 compilation on the bare module.
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    net = trainer.network._orig_mod.eval().requires_grad_(False)
    compiled = torch.compile(net, dynamic=True, fullgraph=True, options={"triton.cudagraphs": False})

    def predict(image):
        for dim in range(1, image.ndim):
            torch._dynamo.mark_static(image, dim)
        return compiled(image)  # LoopSeg returns a single tensor. forward_volume verifies its shape.

    policy = bench_clean.Policy("StageC_L16", predict, depth=16)
    transfer = torch.cuda.Stream(device=device)
    gauss = fv.gaussian(device)
    pending = deque()
    rows = {}
    windows = 0

    def score(case_id, properties, native):
        host, _, event = native
        event.synchronize()
        return pilot.native_case_metrics(case_id, host.numpy(), properties)

    def collect():
        case_id, work = pending.popleft()
        rows[case_id] = work.result()
        if len(rows) % 10 == 0:
            print(f"KiTS23 fast_1view {len(rows)}/{len(val)}", flush=True)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), fv.sdpa_scope("flash"), \
            ThreadPoolExecutor(max_workers=2) as pool:
        for case in fv.workload_order(val, data):
            _, props, image, _, _ = fv.read_case(data, case, True)
            logits, coords, _, _ = bench_clean.forward_volume(policy, image, fv, device, gauss)
            bundle = fv.copy_for_export(logits, props, geometry, device, transfer, "gpu")
            windows += len(coords)
            pending.append((case, pool.submit(score, case, props, bundle["native"])))
            del image, logits, bundle
            if len(pending) >= 3:
                collect()
        while pending:
            collect()
    if sorted(rows) != val or windows != 9949 or bench_clean.BATCH != 8:
        raise ValueError(f"KiTS23 1-view workload changed to {windows} windows at B={bench_clean.BATCH}")
    return dict(spatial_windows=windows, batch=8, cases=rows)


def _official_counts(folder, val):
    summary = _read(folder / "summary.json")
    rows = summary["metric_per_case"]
    counts = {Path(row["prediction_file"]).name.removesuffix(".nii.gz"): row["metrics"] for row in rows}
    if sorted(counts) != val or len(rows) != len(val):
        raise ValueError(f"Official validation does not cover exactly fold 0 in {folder}")
    return counts, summary["foreground_mean"]["Dice"]


def validate(trainer, dataset, arm):
    """Called once in the worker with its final network still resident."""
    out = Path(os.environ["OUT"])
    _, val = _fold(out, dataset)
    folder = Path(trainer.output_folder) / "validation"
    if (trainer.training_seed != 17 or int(trainer.fold) != 0 or trainer.current_epoch != 150
            or tuple(trainer.configuration_manager.patch_size) != (160, 160, 160)
            or tuple(trainer.inference_allowed_mirroring_axes or ()) != (0, 1, 2)
            or os.environ.get("PRIMUS_DEFER_VALIDATION") == "1"):
        raise ValueError("Expected final fold-0 seed-17 model with full three-axis mirroring")
    if (folder / "summary.json").exists():
        raise FileExistsError(f"Existing validation in {folder}")
    started = monotonic()
    trainer.perform_actual_validation(save_probabilities=False)
    _, dice = _official_counts(folder, val)
    meta = dict(dataset=dataset, arm=arm, folder=str(folder), mean_fg_dice=dice,
                official_8view_seconds=monotonic() - started)
    if dataset == KITS:
        started = monotonic()
        meta[SECONDARY] = _fast_kits(trainer, val, _pilot(out))
        meta["fast_1view_seconds"] = monotonic() - started
    _write(out / f"validation_{dataset}_{arm}.json", meta)


def _region(gt, pred, spacing, surface):
    n_gt, n_pred, tp = map(int, (np.count_nonzero(gt), np.count_nonzero(pred), np.count_nonzero(gt & pred)))
    dice = 2 * tp / (n_gt + n_pred) if n_gt + n_pred else None
    if n_gt and n_pred:
        distances, score = surface
        nsd = float(score(distances(gt, pred, spacing), tolerance_mm=MSD_TOL))
        if not np.isfinite(nsd):
            raise ValueError("Non-finite surface Dice")
    else:
        nsd = dice  # Both empty are excluded. Exactly one empty scores zero.
    return dict(dice=dice, nsd=nsd, gt=n_gt, pred=n_pred, tp=tp)


def _msd_case(dataset, case, pred, affine, reference, pilot):
    from scipy import ndimage
    gt, spacing, gt_affine = pilot._native_label(reference)
    if gt.shape != pred.shape or not np.allclose(gt_affine, affine, rtol=0, atol=1e-3):
        raise ValueError(f"Different native grids for {case}")
    regions = {}
    for name, label in REGIONS[dataset].items():
        regions[name] = _region(gt == label, pred == label, spacing, pilot._surface_impl())
    # Disconnected GT components and missed positive cases are distinct endpoints.
    label = REGIONS[dataset]["tumor"]
    box = pilot._bounds(gt == label)
    total = missed = 0
    if box is not None:
        cc, total = ndimage.label(gt[box] == label, structure=np.ones((3, 3, 3), bool))
        overlap = np.bincount(cc[pred[box] == label], minlength=total + 1)
        missed = int(np.count_nonzero(overlap[1:] == 0))
    return dict(case_id=case, regions=regions, spacing_mm=spacing, tumor_components=int(total),
                zero_overlap_tumor_components=missed)


def _score_official(dataset, folder, prep, val, pilot):
    counts, official_dice = _official_counts(folder, val)

    def score(case):
        path = case + ".nii.gz"
        pred, _, affine = pilot._native_label(folder / path)
        if dataset == KITS:
            props = {"nibabel_stuff": {"reoriented_affine": affine}}
            row = pilot.native_case_metrics(case, pred, props)
        else:
            row = _msd_case(dataset, case, pred, affine, prep / "gt_segmentations" / path, pilot)
        for name, key in REGIONS[dataset].items():
            ref = counts[case][str(key)]
            actual = row["regions"][name]
            if (ref["TP"], ref["n_ref"], ref["n_pred"]) != (actual["tp"], actual["gt"], actual["pred"]):
                raise ValueError(f"Native counts disagree with nnU-Net for {case} {name}")
        return row

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = dict(zip(val, pool.map(score, val)))
    if not np.isclose(_summarize(rows)["mean_fg_dice"], official_dice, rtol=0, atol=1e-10):
        raise ValueError("Mean FG differs from official validation")
    return rows


def _frozen(out, val, pilot):
    sources = {PRIMARY: out.parent / "benchmarks/official_s17.json",
               SECONDARY: out.parent / "stage3-iter2/Wave3/Frozen_S0_150ep_eval.json"}
    eight, one = map(_read, sources.values())
    ckpt = one["checkpoint"]
    if (eight["status"] != "complete" or one["status"] != "complete"
            or eight["sha256"] != pilot.FROZEN_SHA or ckpt["sha256"] != pilot.FROZEN_SHA
            or (ckpt["seed"], ckpt["fold"], ckpt["current_epoch"]) != (17, 0, 150)
            or (one["protocol"], one["grid"], one["batch"], one["spatial_windows"]) != (SECONDARY, "native", 8, 9949)):
        raise ValueError("Incompatible frozen KiTS23 control")
    rows = {PRIMARY: eight["cases"], SECONDARY: {k: v["metrics"] for k, v in one["cases"].items()}}
    for view, expected in ((PRIMARY, 0.8741425053688574), (SECONDARY, 0.8683782256633175)):
        if sorted(rows[view]) != val or abs(_summarize(rows[view])["mean_fg_dice"] - expected) > 1e-10:
            raise ValueError(f"Frozen S0 {view} cases or scores do not match seed 17")
    return rows, {view: str(path) for view, path in sources.items()}


def _summarize(rows):
    regions = {}
    for name in next(iter(rows.values()))["regions"]:
        entries = {k: v["regions"][name] for k, v in rows.items()}
        valid = [r for r in entries.values() if r["gt"] or r["pred"]]
        missed = sorted(k for k, r in entries.items() if r["gt"] and r["tp"] == 0)
        regions[name] = dict(dice=float(np.mean([r["dice"] for r in valid])),
                             nsd=float(np.mean([r["nsd"] for r in valid])), n_scored=len(valid),
                             n_positive=sum(r["gt"] > 0 for r in entries.values()),
                             missed_positive_cases=len(missed), missed_ids=missed)
    result = dict(n=len(rows), regions=regions,
                  mean_fg_dice=float(np.mean([r["dice"] for r in regions.values()])),
                  mean_fg_nsd=float(np.mean([r["nsd"] for r in regions.values()])),
                  tumor_components=sum(r["tumor_components"] for r in rows.values()),
                  zero_overlap_tumor_components=sum(r["zero_overlap_tumor_components"] for r in rows.values()))
    if "case_00417" in rows:
        row = rows["case_00417"]
        gt, confused = row["tumor_gt_voxels"], row["tumor_to_cyst_voxels"]
        result["case_00417"] = dict(tumor_gt=gt, tumor_to_cyst_voxels=confused,
                                    tumor_to_cyst_fraction=confused / gt, tumor_dice=row["regions"]["tumor"]["dice"])
    return result


def _paired(control, arm):
    """Resample patient IDs together and recompute the region-first statistic on each draw."""
    ids = sorted(control)
    if not ids or ids != sorted(arm):
        raise ValueError("Paired scores must cover the same patient IDs")
    names = list(control[ids[0]]["regions"])
    for case in ids:
        a, b = control[case], arm[case]
        if (a["case_id"] != case or b["case_id"] != case
                or any(a["regions"][r]["gt"] != b["regions"][r]["gt"] for r in names)):
            raise ValueError(f"Reference mismatch in {case}")
    draws = np.random.default_rng(17).integers(len(ids), size=(BOOTSTRAPS, len(ids)))

    def stats(rows, metric):
        values = np.asarray([[rows[case]["regions"][r][metric] for r in names] for case in ids], dtype=float)

        def macro(x):
            n = np.isfinite(x).sum(axis=-2)
            avg = np.divide(np.nansum(x, axis=-2), n, where=n > 0, out=np.full(n.shape, np.nan))
            return np.concatenate([avg, avg.mean(axis=-1, keepdims=True)], axis=-1)

        return macro(values), macro(values[draws])

    result = {}
    for metric in ("dice", "nsd"):
        a, a_sample = stats(control, metric)
        b, b_sample = stats(arm, metric)
        deltas = 100 * (b - a)
        samples = 100 * (b_sample - a_sample)
        for i, name in enumerate(names + ["mean_fg"]):
            valid = samples[:, i][np.isfinite(samples[:, i])]
            result[f"{name}_{metric}"] = dict(
                delta_pp=float(deltas[i]) if np.isfinite(deltas[i]) else None,
                ci95_pp=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
                valid_draws=len(valid))
    return result


def benchmark(dataset):
    """CPU-only aggregation after the two training workers have exited."""
    out = Path(os.environ["OUT"])
    prep, val = _fold(out, dataset)
    pilot = _pilot(out)
    started = monotonic()
    primary = {}
    by_view = {PRIMARY: primary}
    sources = {}
    if dataset == KITS:
        frozen, sources["S0"] = _frozen(out, val, pilot)
        primary["S0"] = frozen[PRIMARY]
        by_view[SECONDARY] = {"S0": frozen[SECONDARY]}
    arms = ("H_6x2", "H_4x3") if dataset == KITS else ("S0", "H_6x2")
    for arm in arms:
        path = out / f"validation_{dataset}_{arm}.json"
        meta = _read(path)
        if (meta["dataset"], meta["arm"]) != (dataset, arm):
            raise ValueError(f"Validation identity mismatch in {path}")
        folder = Path(meta["folder"])
        primary[arm] = _score_official(dataset, folder, prep, val, pilot)
        sources[arm] = {PRIMARY: str(folder / "summary.json")}
        if dataset == KITS:
            by_view[SECONDARY][arm] = meta[SECONDARY]["cases"]
            sources[arm][SECONDARY] = str(path)
        print(f"{dataset} {arm} scored {len(val)} native masks", flush=True)

    views = {}
    for view, groups in by_view.items():
        pairs = {k: _paired(groups["S0"], rows) for k, rows in groups.items() if k != "S0"}
        views[view] = dict(arms={k: dict(**_summarize(rows), cases=rows) for k, rows in groups.items()},
                           paired_vs_S0=pairs)
    report = dict(
        status="complete", dataset=dataset, fold=0, seed=17, epochs=150, n_cases=len(val),
        case_ids=val, sources=sources, grid="native", regions=REGIONS[dataset],
        primary=PRIMARY, patch_size=[160] * 3, tile_step_size=0.5, gaussian=True, mirror_axes_primary=[0, 1, 2],
        nsd_tolerance_mm=KITS_TOL if dataset == KITS else {k: MSD_TOL for k in REGIONS[dataset]},
        nsd_convention="KiTS23 official" if dataset == KITS else "project MSD 2 mm (organ_eval.py)",
        aggregation="Average each region over cases, excluding both-empty pairs, then average regions equally.",
        misses="GT positive and TP == 0. Tumor components use 26-connectivity.",
        bootstrap=dict(draws=BOOTSTRAPS, seed=17, unit="patient", method="paired percentile",
                       contrast="arm minus S0 within view, percentage points",
                       undefined="Excluded per statistic when a sampled region has no scored cases in either arm."),
        views=views, scoring_seconds=monotonic() - started)
    if dataset == KITS:
        report["secondary"] = dict(view=SECONDARY, batch=8, precision="BF16, Flash SDPA, FP16 Gaussian",
                                   spatial_windows=9949, mirror_axes=[], allow_tf32=True, cudnn_benchmark=False,
                                   compile_dynamic_batch=True, fullgraph=True, triton_cudagraphs=False)
        report["frozen_checkpoint_sha256"] = pilot.FROZEN_SHA
    _write(out / FILES[dataset], report)
    return report
