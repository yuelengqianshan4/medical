"""Compare native and four-stream mirroring through full Gaussian sliding windows and native export."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from mirror_batch import CONFIG, DATASET, HERE, SIZE, compiled_predictor, setup_historical
from mirror_streams import streamed
from baseline_summary import write_summary


CASES = ("case_00009", "case_00180")
ARMS = ("serial", "streams_4")


def frozen_input():
    manifest = HERE / "train-stats/provenance/freeze.json"
    freeze = json.loads(manifest.read_bytes())
    record, = (r for r in freeze["train_only_seeds"] if r["seed"] == 17)
    inputs = freeze["inputs"]
    checkpoint = Path(record["checkpoint"]["path"])
    model = checkpoint.parent.parent
    dataset = Path(inputs["data"]) / DATASET
    with tarfile.open(manifest.parent / inputs["archive"]) as archive:
        plans = json.load(archive.extractfile(inputs["plans"]))
        split = json.load(archive.extractfile(inputs["split"]))
    cases = sorted(split[0]["val"])
    if (freeze["status"] != "stage1_baseline_frozen" or len(cases) != len(set(cases)) or len(cases) != 98
            or len(set(split[0]["train"])) != 391 or set(cases).intersection(split[0]["train"])
            or json.loads((dataset / "splits_final.json").read_bytes()) != split
            or json.loads((model / "plans.json").read_bytes()) != plans
            or json.loads((dataset / "COLIPRIPlans.json").read_bytes()) != plans
            or plans["configurations"]["3d_fullres"]["patch_size"] != [SIZE] * 3
            or checkpoint.name != "checkpoint_final.safetensors" or checkpoint.parent.name != "fold_0"):
        raise ValueError("Expected frozen train-only input plans, 391/98 split and final seed-17 checkpoint")
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["checkpoint"]["sha256"]:
            raise ValueError("Seed-17 weights differ from the freeze manifest")
    expected = {checkpoint.parent / "validation" / f"{case}.nii.gz" for case in cases}
    if {Path(r["path"]) for r in record["validation_masks"]} != expected:
        raise ValueError("Frozen mask set differs from the validation split")
    for entry in record["validation_masks"]:
        with Path(entry["path"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Saved baseline mask differs from freeze: {entry['path']}")
    os.environ.update(nnUNet_preprocessed=str(dataset.parent), nnUNet_results=str(model.parent.parent))
    return model, dataset / CONFIG, cases, record["checkpoint"]["sha256"]


def fold_summary(rows):
    done = [r for r in rows.values() if r["status"] == "complete"]
    complete = len(done) == len(rows) == 98
    arms = {}
    for arm in ARMS:
        arm_rows = [r[arm] for r in done]
        arms[arm] = {k: sum(r[k] for r in arm_rows) for k in
                     ("preprocessed_read_s", "inference_and_cpu_copy_s", "native_export_s", "wall_with_export_s",
                      "read_infer_export_wall_s")}
        arms[arm].update(peak_allocated_mib=max((r["peak_allocated_mib"] for r in arm_rows), default=None),
                         peak_reserved_mib=max((r["peak_reserved_mib"] for r in arm_rows), default=None),
                         mismatched_voxels_vs_frozen=sum(r["mask_vs_historical"]["changed_voxels"] for r in arm_rows),
                         cases_with_cpu_accumulation=sum(r["accumulator_device"] == "cpu" for r in arm_rows))
    changed_logits = sum(r["accumulated_logits"]["changed"] for r in done)
    changed_masks = sum(r["native_masks"]["changed_voxels"] for r in done)
    speed = (arms["serial"]["read_infer_export_wall_s"] / arms["streams_4"]["read_infer_export_wall_s"]
             if complete else None)
    return {"status": "complete" if complete else "incomplete", "completed_cases": len(done), "planned_cases": len(rows),
            "completed_windows_per_arm": sum(r["windows"] for r in done),
            "compared_logit_elements": sum(r["accumulated_logits"]["elements"] for r in done),
            "compared_native_voxels": sum(int(np.prod(r["native_masks"]["shape"])) for r in done),
            "changed_logits": changed_logits, "changed_native_voxels": changed_masks,
            "largest_absolute_logit_difference": max((r["accumulated_logits"]["max_abs_difference"] for r in done), default=None),
            "arms": arms, "numerically_equivalent": (changed_logits == 0 and changed_masks == 0) if complete else None,
            "full_fold_speedup": speed, "meets_5_percent_throughput_gain": speed >= 1.05 if complete else None}


def compare_logits(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("Logit grid or dtype differs")
    changed, max_delta = 0, 0.0
    for x, y in zip(a.split(4, dim=1), b.split(4, dim=1), strict=True):
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError("Non-finite volume logits")
        n = int(torch.count_nonzero(x != y))
        changed += n
        if n:
            max_delta = max(max_delta, (x.float() - y.float()).abs().max().item())
    return {"elements": a.numel(), "shape": list(a.shape), "dtype": str(a.dtype), "changed": changed,
            "equal": changed == 0, "max_abs_difference": max_delta}


def compare_masks(path, reference):
    a, b = nib.load(path), nib.load(reference)
    if a.shape != b.shape or not np.allclose(a.affine, b.affine, atol=1e-5, rtol=0):
        raise ValueError(f"Native grids differ: {path} and {reference}")
    changed = int(np.count_nonzero(np.asanyarray(a.dataobj) != np.asanyarray(b.dataobj)))
    return {"shape": list(a.shape), "changed_voxels": changed, "equal": changed == 0}


@torch.inference_mode()
def main():
    probe_start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read original data and check real case geometry on CPU")
    parser.add_argument("--frozen-fold", action="store_true", help="Measure the full 98-case frozen seed-17 fold")
    args = parser.parse_args()
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve()
    model = setup_historical(root)
    data_dir, cases = root / "nnUNet_preprocessed" / DATASET / CONFIG, CASES
    if args.frozen_fold:
        model, data_dir, cases, checkpoint_digest = frozen_input()
    from nnunetv2.inference.export_prediction import export_prediction_from_logits
    from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    dataset = nnUNetDatasetBlosc2(str(data_dir), list(cases))
    history = model / "fold_0/validation"
    information = {"model": str(model), "preprocessed": str(data_dir), "historical_masks": str(history),
                   "step_size": 0.5, "patch_size": [SIZE] * 3, "mirror_views": 8,
                   "arm_order": ["serial", "streams_4"], "cases": {}}
    if args.frozen_fold:
        information.update(mode="frozen_fold_s17", checkpoint=str(model / "fold_0/checkpoint_final.safetensors"),
                           checkpoint_sha256=checkpoint_digest, normalization_training_cases=391,
                           arm_order="Alternate AB/BA by case position. Pair adjacent ascending case IDs. Orient each "
                                     "pair to minimize the cumulative absolute difference in first-arm window counts, "
                                     "keeping ID order on ties. The schedule uses preprocessed shapes only.",
                           measurement="Independent preprocessed read, synchronized sliding windows, CPU transfer and "
                                       "native NIfTI export for each arm and case. Gates use summed read-infer-export times "
                                       "after shared model initialization and patch warmup; A/B verification is outside arm times.",
                           decision="98/98 zero elementwise logit and native mask changes; throughput ratio at least 1.05.")
    for case in cases:
        shape = dataset.get_shape(case)
        steps = compute_steps_for_sliding_window([max(SIZE, n) for n in shape], [SIZE] * 3, 0.5)
        properties = dataset.get_properties(case)
        if not (history / f"{case}.nii.gz").is_file() or len(properties["spacing"]) != 3:
            raise ValueError(f"Missing historical export or spacing: {case}")
        information["cases"][case] = {"status": "pending", "preprocessed_shape": list(shape),
                                      "windows": int(np.prod([len(x) for x in steps]))}
    if args.frozen_fold:
        rows = information["cases"]
        total = sum(r["windows"] for r in rows.values())
        if total != 9949:
            raise ValueError(f"Expected 9949 windows, got {total}")
        order, balance = [], 0
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            difference = rows[a]["windows"] - rows[b]["windows"]
            if abs(balance - difference) < abs(balance + difference):
                a, b, difference = b, a, -difference
            balance += difference
            rows[a]["arm_order"], rows[b]["arm_order"] = list(ARMS), list(reversed(ARMS))
            order.extend((a, b))
        cases = order
        information["case_order"] = cases
        information["windows_by_first_arm"] = {arm: sum(r["windows"] for r in rows.values() if r["arm_order"][0] == arm)
                                                for arm in ARMS}
        information["planned_windows_per_arm"] = total
    if args.check:
        print(json.dumps(information))
        return
    predictor, uuid, checkpoint = compiled_predictor(model)
    from torch._inductor import config
    if config.triton.cudagraphs or not (predictor.perform_everything_on_device and predictor.use_gaussian
                                        and predictor.use_mirroring and predictor.tile_step_size == 0.5):
        raise ValueError("Expected compiled, non-cudagraph, Gaussian overlapping mirrored sliding-window inference")
    lanes = [torch.cuda.Stream() for _ in range(4)]
    forwards = {"serial": predictor._internal_maybe_mirror_and_predict,
                "streams_4": lambda x: streamed(predictor, x, lanes)}
    information.update(checkpoint=str(model / "fold_0" / checkpoint), uuid=uuid, torch_version=torch.__version__,
                       gpu=torch.cuda.get_device_name(), compiled=True, autocast="float16", warmup_seconds={})
    out = HERE / "mirror-volume"
    out.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    result = out / (("frozen-s17-" if args.frozen_fold else "") + stamp + ".json")
    samples = dataset.load_case(cases[0])[0]
    patch = torch.from_numpy(samples[:, :SIZE, :SIZE, :SIZE]).contiguous().unsqueeze(0).to(predictor.device)
    with torch.autocast("cuda", dtype=torch.float16):
        for arm, forward in forwards.items():
            start = perf_counter()
            for _ in range(2):
                forward(patch)
            torch.cuda.synchronize()
            information["warmup_seconds"][arm] = perf_counter() - start
    del patch
    for case in cases:
        row = information["cases"][case]
        if not args.frozen_fold:
            data = torch.from_numpy(dataset.load_case(case)[0][:])
            properties = dataset.get_properties(case)
        masks, outputs = {}, {}
        with TemporaryDirectory(prefix="primus-mirror-volume-") as temp:
            for arm in row.get("arm_order", ARMS):
                predictor._internal_maybe_mirror_and_predict = forwards[arm]
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                if args.frozen_fold:
                    read_start = perf_counter()
                    data = torch.from_numpy(dataset.load_case(case)[0][:])
                    properties = dataset.get_properties(case)
                start = perf_counter()
                predicted = predictor.predict_sliding_window_return_logits(data)
                accumulator = str(predicted.device)
                if args.frozen_fold and predicted.dtype != torch.float16:
                    raise ValueError(f"Expected FP16 accumulated logits for {arm}/{case}")
                outputs[arm] = predicted.cpu()
                del predicted
                torch.cuda.synchronize()
                end = perf_counter()
                prefix = str(Path(temp) / f"{case}_{arm}")
                export_prediction_from_logits(outputs[arm], properties, predictor.configuration_manager,
                                              predictor.plans_manager, predictor.dataset_json, prefix, False)
                finished = perf_counter()
                masks[arm] = prefix + predictor.dataset_json["file_ending"]
                row[arm] = {"inference_and_cpu_copy_s": end - start, "native_export_s": finished - end,
                            "wall_with_export_s": finished - start, "accumulator_device": accumulator,
                            "windows_per_s": row["windows"] / (end - start),
                            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                            "mask_vs_historical": compare_masks(masks[arm], history / f"{case}.nii.gz")}
                if args.frozen_fold:
                    row[arm].update(preprocessed_read_s=start - read_start, read_infer_export_wall_s=finished - read_start)
                    del data
                print(case, arm, row[arm], flush=True)
            row["accumulated_logits"] = compare_logits(outputs["serial"], outputs["streams_4"])
            row["native_masks"] = compare_masks(masks["serial"], masks["streams_4"])
        row["speedup_with_export"] = row["serial"]["wall_with_export_s"] / row["streams_4"]["wall_with_export_s"]
        if args.frozen_fold:
            row["speedup_read_infer_export"] = row["serial"]["read_infer_export_wall_s"] / row["streams_4"]["read_infer_export_wall_s"]
        row["status"] = "complete"
        if args.frozen_fold:
            information["summary"] = fold_summary(information["cases"])
            information["probe_wall_s_through_last_completed_comparison"] = perf_counter() - probe_start
        write_summary(information, result)
        print(result, case, row["accumulated_logits"], row["native_masks"], flush=True)
        del outputs
        if not args.frozen_fold:
            del data


if __name__ == "__main__":
    main()
