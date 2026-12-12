"""Compare first-pass KV with native predictions on three workload-selected Half pilot volumes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep

from experiments.baseline_summary import write_summary
from experiments.dispatch_loop import fold_dir
from experiments.loop_budget import stage_budget
from experiments.queue_half import HERE, PILOT, SHARED
from experiments.queue_loop_full import held
from experiments.queue_mirror_volume import idle_gpu


LIMIT = 360
FOLD_DATA = HERE / "fold0-data/Dataset220_KiTS2023"
WORKLOAD = HERE / "train-stats/baseline-s17/validation_workload.json"
RESULT = HERE / "loop-audit/half-kv-volume.json"
CASES = {"case_00010": 16, "case_00068": 48, "case_00040": 80}
NAME = "HalfKVVolume"


def selected_cases():
    rows = dict(json.loads(WORKLOAD.read_bytes())["per_case"])
    split = json.loads((FOLD_DATA / "splits_final.json").read_bytes())[0]
    if set(rows) != set(split["val"]) or set(rows) & set(split["train"]) or len(rows) != 98:
        raise ValueError("Frozen workload differs from the 98-case fold-0 validation set")
    selected = {}
    for target in (16, 48, 80):
        case = min(rows, key=lambda case: (abs(rows[case]["tiles"] - target), case))
        selected[case] = rows.pop(case)["tiles"]
    if selected != CASES:
        raise ValueError(f"Workload selection differs from half_protocol.md: {selected}")
    return selected


def open_dataset():
    from math import prod
    from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2

    data = nnUNetDatasetBlosc2(str(FOLD_DATA / "COLIPRIPlans_3d_fullres"), list(selected_cases()))
    for case, windows in CASES.items():
        shape = [max(160, n) for n in data.get_shape(case)]
        steps = compute_steps_for_sliding_window(shape, [160] * 3, 0.5)
        if prod(map(len, steps)) != windows:
            raise ValueError(f"Unexpected fold-specific sliding-window count for {case}")
    return data


def final_checkpoint(root):
    from safetensors import safe_open

    fold = fold_dir(root, SHARED)
    path = fold / "checkpoint_final.safetensors"
    with safe_open(path, framework="numpy", device="cpu") as saved:
        meta = {k: json.loads(v) for k, v in saved.metadata().items()}
    debug = json.loads((fold / "debug.json").read_bytes())
    if (meta["trainer_name"] != SHARED or meta["fold"] != 0 or meta["current_epoch"] != 15
            or meta["configuration"] != "3d_fullres" or meta["inference_allowed_mirroring_axes"] != [0, 1, 2]
            or [int(debug[k]) for k in ("training_seed", "num_epochs", "num_iterations_per_epoch")] != [17, 15, 250]):
        raise ValueError(f"Expected the trained seed-17 Half pilot final at {path}")
    if json.loads((fold.parent / "plans.json").read_bytes()) != json.loads((FOLD_DATA / "COLIPRIPlans.json").read_bytes()):
        raise ValueError("Half predictor plans differ from the registered fold-0 preprocessed data")
    return path, {"path": str(path), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns, "metadata": meta}


def pilot_attempt(attempts):
    rows = [a for a in attempts if a["attempt"].startswith(f"{SHARED}-s17-")]
    return rows[-1] if rows else None


def predict(root):
    attempts = stage_budget(root, "pilot")["attempts"]
    pilot = pilot_attempt(attempts)
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES")
    active = [a for a in attempts if a["attempt"].startswith(f"{NAME}-s17-") and a["exit_status"] is None]
    if (len(active) != 1 or active[0]["limit_seconds"] != LIMIT or active[0]["gpu"] != uuid or not pilot
            or pilot["gpu"] == uuid or not held(root / "attempts" / f"{uuid}.lock")):
        raise ValueError("Expected the separate 360 s pilot-ledger GPU reservation")
    directory = root / "half-kv-volume-s17"
    directory.mkdir(exist_ok=True)
    info = {"status": "starting", "gpu": uuid, "allocation": active[0]["attempt"], "native_gpu": pilot["gpu"],
            "pilot_allocation": pilot["attempt"], "cases": {}, "workload": str(WORKLOAD)}
    manifest = directory / "inference.json"
    write_summary(info, manifest)
    if pilot["exit_status"] is not None or not held(root / "attempts" / f"{pilot['gpu']}.lock") or PILOT.exists():
        write_summary(dict(info, status="pilot_window_closed"), manifest)
        return
    checkpoint, identity = final_checkpoint(root)
    os.environ.update(nnUNet_extTrainer=str(HERE.parent / "trainers"), nnUNet_preprocessed=str(FOLD_DATA.parent),
                      nnUNet_results=str(root), nnUNet_raw=str(root.parent / "nnUNet_raw"))
    import torch
    from nnunetv2.inference.export_prediction import export_prediction_from_logits
    from experiments.half_kv_attention import first_pass_kv
    sys.path.insert(0, str(HERE))
    from mirror_batch import compiled_predictor

    data = open_dataset()
    predictor, _, name = compiled_predictor(checkpoint.parent.parent)
    if (predictor.trainer_name != SHARED or name != checkpoint.name or predictor.tile_step_size != .5
            or not predictor.use_gaussian or not predictor.use_mirroring or list(predictor.configuration_manager.patch_size) != [160]*3):
        raise ValueError("Expected the original mirrored Gaussian sliding-window predictor and Half pilot weights")
    info.update(status="predicting", checkpoint=identity, device=torch.cuda.get_device_name(),
                mirror_axes=list(predictor.allowed_mirroring_axes), tile_step=.5, gaussian=True,
                precision="compiled CUDA FP16 autocast; standard nnU-Net accumulator and export", torch=torch.__version__)
    start = perf_counter()
    with torch.inference_mode(), first_pass_kv(predictor.network._orig_mod):
        for case, windows in CASES.items():
            info["current_case"] = case
            write_summary(info, manifest)
            sample = torch.from_numpy(data.load_case(case)[0][:])
            began = perf_counter()
            prediction = predictor.predict_sliding_window_return_logits(sample)
            device = str(prediction.device)
            if prediction.dtype != torch.float16:
                raise ValueError("Unexpected accumulated logit dtype")
            logits = prediction.cpu()
            del sample, prediction
            predicted = perf_counter()
            temporary = directory / f".{case}"
            export_prediction_from_logits(logits, data.get_properties(case), predictor.configuration_manager,
                                          predictor.plans_manager, predictor.dataset_json, str(temporary), False)
            del logits
            mask = directory / f"{case}.nii.gz"
            temporary.with_name(temporary.name + ".nii.gz").replace(mask)
            info["cases"][case] = {"mask": str(mask), "windows": windows, "forwards": 8*windows,
                                   "accumulator_device": device, "infer_copy_s": predicted-began,
                                   "export_s": perf_counter()-predicted}
            write_summary(info, manifest)
            print(case, info["cases"][case], flush=True)
    info.update(status="complete", current_case=None, inference_export_wall_s=perf_counter()-start)
    write_summary(info, manifest)


def score_case(reference, native, cached):
    import nibabel as nib
    import numpy as np
    from nnunetv2.evaluation.evaluate_predictions import compute_confusion_matrix, compute_tp_fp_fn_tn_for_labels_or_regions
    from run import LABELS, REGIONS

    images = [nib.load(p) for p in (reference, native, cached)]
    if any(im.shape != images[0].shape or not np.allclose(im.affine, images[0].affine, atol=1e-5, rtol=0)
           or im.header.get_xyzt_units()[0] != images[0].header.get_xyzt_units()[0] for im in images[1:]):
        raise ValueError(f"Native export geometry differs at {native}")
    ref, base, test = (np.asanyarray(im.dataobj) for im in images)
    if any(a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 3 for a in (ref, base, test)):
        raise ValueError("Expected integer KiTS23 labels in [0,3]")
    regions = {**REGIONS, **LABELS}
    values = {}
    for key, array in (("native", base), ("cached", test)):
        counts = compute_tp_fp_fn_tn_for_labels_or_regions(ref, array, list(dict.fromkeys(regions.values())))
        for name, group in regions.items():
            tp, fp, fn, _ = counts[group]
            n = 2*tp+fp+fn
            values.setdefault(name, {})[key] = float(200*tp/n) if n else None
    for scores in values.values():
        scores["delta_pp"] = scores["cached"]-scores["native"] if None not in scores.values() else None
    matrix = compute_confusion_matrix(base, test, list(range(4)))[:4, :4]
    changed = int(matrix.sum()-matrix.trace())
    names = ["background", "kidney", "tumor", "cyst"]
    changes = {name: {"lost": int(matrix[i].sum() - matrix[i, i]),
                      "gained": int(matrix[:, i].sum() - matrix[i, i])} for i, name in enumerate(names)}
    return {"reference": str(reference), "native": str(native), "cached": str(cached), "dice_percent": values,
            "native_shape": list(base.shape), "voxel_count": int(base.size), "different_voxels": changed,
            "native_rows_cached_columns": matrix.tolist(), "label_order": names, "changed_by_label": changes}


def summary(rows):
    from statistics import mean
    keys = next(iter(rows.values()))["dice_percent"]
    means = {}
    for name in keys:
        scores = [r["dice_percent"][name] for r in rows.values()]
        means[name] = {}
        for field in ("native", "cached", "delta_pp"):
            values = [s[field] for s in scores if s[field] is not None]
            means[name][field] = mean(values) if values else None
            means[name][f"cases_{field}"] = len(values)
    trio = ("kidney_and_masses", "masses", "tumor")
    return {"cases_scored": len(rows), "case_mean_dice_percent": means,
            "mean_three_regions": {k: mean(means[n][k] for n in trio) if all(means[n][k] is not None for n in trio) else None
                                   for k in ("native", "cached", "delta_pp")},
            "different_voxels": sum(r["different_voxels"] for r in rows.values())}


def score(root, attempt):
    import nibabel as nib
    out = root / "half-kv-volume-s17"
    manifest = out / "inference.json"
    measured = json.loads(manifest.read_bytes()) if manifest.exists() else {"cases": {}}
    receipt = {"attempt": attempt["attempt"], "exit_status": attempt["exit_status"], "wall_s": attempt["wall_seconds"]}
    saved = measured["cases"]
    if not saved:
        write_summary({"status": "no_predictions", "inference_status": measured.get("status"), "receipt": receipt}, RESULT)
        return
    ckpt, identity = final_checkpoint(root)
    if (measured["checkpoint"] != identity or measured["allocation"] != attempt["attempt"] or not set(saved) <= CASES.keys()):
        raise ValueError("Saved outputs and current official checkpoint/receipt differ")
    fold = ckpt.parent
    scored = {}
    for case in CASES:
        if case not in saved:
            continue
        native = fold / "validation" / f"{case}.nii.gz"
        cached = out / f"{case}.nii.gz"
        if saved[case]["mask"] != str(cached) or saved[case]["windows"] != CASES[case]:
            raise ValueError(f"Unexpected saved mask entry: {case}")
        while True:
            try:
                if native.is_file():
                    ref = root.parent / "nnUNet_raw" / FOLD_DATA.name / "labelsTr" / native.name
                    scored[case] = score_case(ref, native, cached)
                    break
            except (OSError, EOFError, nib.filebasedimages.ImageFileError):
                pilot = pilot_attempt(stage_budget(root, "pilot")["attempts"])
                if not pilot or pilot["exit_status"] is not None:
                    raise
            pilot = pilot_attempt(stage_budget(root, "pilot")["attempts"])
            if not pilot or pilot["exit_status"] is not None:
                if not native.is_file():
                    raise RuntimeError(f"Half pilot finished without the native mask: {native}")
                continue
            sleep(5)
    report = {"status": "complete" if len(scored) == 3 and attempt["exit_status"] == 0 else "partial",
              "inference": str(manifest), "checkpoint": identity, "receipt": receipt, "max_wall_seconds": LIMIT,
              "selected_windows": CASES, "workload": str(WORKLOAD), "cases": scored, "summary": summary(scored),
              "scope": "Exploratory fold-0 three-case comparison. Delta is cached minus native in percentage points. "
                       "Empty denominators are omitted per metric. The 98-case native gate is evaluated separately."}
    write_summary(report, RESULT)
    print(RESULT, report["summary"], flush=True)


def dispatch(root):
    ckpt = fold_dir(root, SHARED) / "checkpoint_final.safetensors"
    while True:
        budget = stage_budget(root, "pilot")
        rows = budget["attempts"]
        prior = [a for a in rows if a["attempt"].startswith(f"{NAME}-s17-")]
        if prior and prior[-1]["exit_status"] is not None:
            subprocess.run([sys.executable, "-u", "-B", "-m", "experiments.half_kv_volume", "score"],
                           check=True, cwd=HERE.parent, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"})
            return
        pilot = pilot_attempt(rows)
        if not prior:
            if PILOT.exists() or (pilot and pilot["exit_status"] is not None):
                write_summary({"status": "no_eligible_window", "max_wall_seconds": LIMIT, "selected_windows": CASES}, RESULT)
                return
            if pilot and ckpt.is_file() and budget["available_to_allocate_seconds"] >= LIMIT and held(root / "attempts" / f"{pilot['gpu']}.lock"):
                gpu = idle_gpu(root, {r["gpu"] for r in rows if r["exit_status"] is None})
                if gpu:
                    run = subprocess.run(["bash", "experiments/run_loop.sh", NAME, "17", gpu.uuid, str(LIMIT)],
                                         cwd=HERE.parent, capture_output=True, text=True)
                    if run.returncode and not any(s in run.stderr for s in ("GPU is reserved:", "has active compute processes:",
                                                   "MiB free", "budget exhausted:")):
                        if not any(a["attempt"].startswith(f"{NAME}-s17-") for a in stage_budget(root, "pilot")["attempts"]):
                            raise RuntimeError(f"Half KV volume launcher failed: {run.stdout} {run.stderr}")
                    continue
        sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("wait", "gpu", "score", "check"))
    mode = parser.parse_args().mode
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve() / "loop"
    if mode == "wait":
        with (root / "attempts/half-kv-volume.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            dispatch(root)
    elif mode == "gpu":
        predict(root)
    elif mode == "score":
        row, = (r for r in stage_budget(root, "pilot")["attempts"] if r["attempt"].startswith(f"{NAME}-s17-"))
        if row["exit_status"] is None:
            raise ValueError("Wait for the completed GPU receipt before scoring")
        score(root, row)
    else:
        dataset = open_dataset()
        print({k: {"windows": v, "shape": dataset.get_shape(k)} for k, v in CASES.items()})
