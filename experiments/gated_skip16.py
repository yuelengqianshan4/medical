"""Validate the trained seed-17 shared H2 model using its first 16 block calls on fold 0."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open

from experiments.baseline_summary import write_summary
from experiments.validation_subgroups import by_case


ROOT = Path(__file__).resolve().parents[1]
TRAINER = "COLIPRIGatedTrainer"
DATA = ROOT / "experiments/fold0-data/Dataset220_KiTS2023"
MODEL = TRAINER + "__COLIPRIPlans__3d_fullres"
FINAL = "checkpoint_final.safetensors"


def skip_extra_pass(network):
    blocks = network.eva.blocks
    tail = blocks[-1]
    if len(blocks) != 15 or tail.extra is not None or len(tail.original) != 2:
        raise ValueError("Expected the shared 18-call H2 encoder")
    alpha = tail.alpha.item()
    if not math.isfinite(alpha):
        raise ValueError("The trained gate must be finite")
    network.eva.blocks = torch.nn.ModuleList([*blocks[:-1], *tail.original])
    return alpha


def load_skip16(trainer, checkpoint):
    from nnunetv2.utilities.checkpoints import load_network_weights
    from nnunetv2.utilities.helpers import unwrap_network

    trainer.initialize()
    network = unwrap_network(trainer.network)
    network.load_state_dict(load_network_weights(str(checkpoint), map_location="cpu"), strict=True)
    return skip_extra_pass(network)


def verify_source(fold, data_root):
    checkpoint = fold / FINAL
    with safe_open(checkpoint, framework="np", device="cpu") as weights:
        meta = {k: json.loads(v) for k, v in weights.metadata().items()}
    if (meta["trainer_name"], meta["configuration"], meta["fold"], meta["current_epoch"],
            meta["inference_allowed_mirroring_axes"]) != (TRAINER, "3d_fullres", 0, 150, [0, 1, 2]):
        raise ValueError(f"Expected completed seed-17 shared H2 with three-axis mirroring at {checkpoint}")
    debug = json.loads((fold / "debug.json").read_text())
    if (str(debug["training_seed"]) != "17" or Path(debug["output_folder"]).resolve() != fold
            or Path(debug["preprocessed_dataset_folder_base"]).resolve() != DATA
            or str(debug["is_ddp"]).lower() != "false" or debug["network"] not in ("OptimizedModule", "Primus")):
        raise ValueError("Source trainer seed, output or preprocessing differs from the registered experiment")
    for source, frozen in (("plans.json", "COLIPRIPlans.json"), ("dataset.json", "dataset.json")):
        if json.loads((fold.parent / source).read_text()) != json.loads((DATA / frozen).read_text()):
            raise ValueError(f"Source {source} differs from the frozen fold-0 data")
    split = json.loads((DATA / "splits_final.json").read_text())[0]
    cases = sorted(split["val"])
    original = json.loads((data_root / "nnUNet_preprocessed" / DATA.name / "splits_final.json").read_text())[0]
    if (split != original or len(cases) != 98 or len(set(cases)) != 98 or len(set(split["train"])) != 391
            or set(cases).intersection(split["train"])):
        raise ValueError("Expected the frozen 391/98 train/validation split")
    return meta, debug["network"] == "OptimizedModule", cases


def run(output):
    from nnunetv2.run.run_training_from_pretrained import pretrained_trainer_from_args
    from nnunetv2.utilities.helpers import is_optimized_module

    started = perf_counter()
    data_root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve()
    source_results = data_root / "loop/baseline-s17/nnUNet_results"
    source = source_results / DATA.name / MODEL / "fold_0"
    meta, compiled, cases = verify_source(source, data_root)
    if output.is_relative_to(source_results):
        raise ValueError("Use a new output root outside the source training results")
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid or torch.cuda.device_count() != 1:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one assigned physical GPU UUID")
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(nnUNet_extTrainer=str(ROOT / "trainers"), nnUNet_raw=str(data_root / "nnUNet_raw"),
                      nnUNet_preprocessed=str(DATA.parent), nnUNet_results=str(output), PRIMUS_SEED="17",
                      nnUNet_compile="1" if compiled else "0", PRIMUS_DEFER_VALIDATION="0")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    trainer = pretrained_trainer_from_args("220", "3d_fullres", 0, TRAINER, "COLIPRIPlans", False, True, None,
                                           torch.device("cuda", 0))
    checkpoint = source / FINAL
    alpha = load_skip16(trainer, checkpoint)
    if is_optimized_module(trainer.network) != compiled:
        raise RuntimeError("Compilation differs from the source validation network")
    trainer.inference_allowed_mirroring_axes = tuple(meta["inference_allowed_mirroring_axes"])
    trainer.perform_actual_validation(False)
    validation = Path(trainer.output_folder) / "validation"
    summary_path = validation / "summary.json"
    scores = by_case(summary_path, validation)
    masks = {p.name.removesuffix(".nii.gz") for p in validation.glob("*.nii.gz")}
    if set(scores) != set(cases) or masks != set(cases):
        raise ValueError("Reduced-pass masks and scored cases must match all 98 fold-0 identifiers")
    summary = json.loads(summary_path.read_text())
    write_summary({"protocol": str(ROOT / "experiments/gated-pass/training_protocol.md"),
                   "checkpoint": str(checkpoint), "seed": 17, "fold": 0, "epoch": meta["current_epoch"],
                   "trained_gate": alpha, "source_block_calls": 18, "inference_block_calls": 16,
                   "plans": str(source.parent / "plans.json"), "split": str(DATA / "splits_final.json"),
                   "nnUNet_preprocessed": str(DATA.parent), "cuda_visible_devices": uuid, "compiled": compiled,
                   "tile_step_size": 0.5, "use_gaussian": True, "mirroring_axes": list(trainer.inference_allowed_mirroring_axes),
                   "cases": len(cases), "summary": str(summary_path), "region_mean_dice": summary["foreground_mean"]["Dice"],
                   "wall_seconds_including_setup_and_native_scoring": perf_counter() - started}, output / "skip16.json")
    print(output / "skip16.json")


def score_raw_masks(validation, data_root, cases):
    import run as baseline

    keys = list(dict.fromkeys([*baseline.REGIONS.values(), *baseline.LABELS.values()]))
    reference = data_root / "nnUNet_raw" / DATA.name / "labelsTr"
    result = baseline.compute_metrics_on_folder(str(reference), str(validation), None, baseline.NibabelIOWithReorient(),
                                                ".nii.gz", keys, num_processes=8)
    official = baseline.load_summary_json(str(validation / "summary.json"))
    if len(official["metric_per_case"]) != len(cases) or baseline.counts_by_case(official) != baseline.counts_by_case(result):
        raise ValueError("Native and raw-mask region counts differ")
    dice = {"fold": 0, "cases": len(cases)}
    for name, groups in (("regions", baseline.REGIONS), ("labels", baseline.LABELS)):
        summary = baseline.group_summary(result, groups.values())
        baseline.save_summary_json(summary, str(validation / f"summary_{name}.json"))
        dice[name] = {"mean_foreground_dice": baseline.dice_value(summary["foreground_mean"]),
                      "dice": {label: baseline.dice_value(summary["mean"][key]) for label, key in groups.items()}}
    write_summary(dice, validation / "dice.json")


def endpoints(fold, cases):
    validation = fold / "validation"
    dice = json.loads((validation / "dice.json").read_text())
    boundary = json.loads((fold / "tumor_boundary_gap.json").read_text())
    run, = boundary["runs"]
    gap = json.loads(Path(run["gap_audit"]).read_text())
    if (Path(gap["predictions"]) != validation or set(run["cases"]) != set(cases) or dice["cases"] != len(cases)
            or set(by_case(validation / "summary_regions.json", validation)) != set(cases)):
        raise ValueError("Paired masks and boundary audit must cover the same fold")
    gap_points = run["groups"]["all"]["dice_gap_points"]["tumor_to_kidney_parenchyma"]
    return {"three_region_mean_dice_percent": 100 * dice["regions"]["mean_foreground_dice"],
            "middle_band_tumor_to_kidney_gap_pp": gap_points[1]}, boundary["bin_upper_bounds_mm"]


def score(output):
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1")
    from experiments.score_loop import score_native_errors
    from report import prediction_times

    data_root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve()
    source = data_root / "loop/baseline-s17/nnUNet_results" / DATA.name / MODEL / "fold_0"
    _, _, cases = verify_source(source, data_root)
    checkpoint = source / FINAL
    fold = output / DATA.name / MODEL / "fold_0"
    validation = fold / "validation"
    full_report = source / "fold0_report.json"
    full = json.loads(full_report.read_text())
    if (not full["evaluation"]["complete"] or not full["training"]["complete"] or full["training"]["checkpoint"] != str(checkpoint)
            or full["evaluation"]["file"] != str(source / "validation/dice.json")
            or full["evaluation"]["dice"] != json.loads((source / "validation/dice.json").read_text())):
        raise ValueError("Expected the completed 18-call report for the same source checkpoint")
    with (output / "skip16.json").open() as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = json.load(stream)
        if (receipt["checkpoint"] != str(checkpoint) or receipt["inference_block_calls"] != 16
                or receipt["summary"] != str(validation / "summary.json") or receipt["trained_gate"] != full["gate"]["final"]):
            raise ValueError("Inference receipt and trained 18-call source differ")
        times = prediction_times(validation, cases, checkpoint, True)
        before, full_bins = endpoints(source, cases)
        started = perf_counter()
        score_raw_masks(validation, data_root, cases)
        audits = score_native_errors(validation, data_root, 4)
        after, bins = endpoints(fold, cases)
        if bins != full_bins or prediction_times(validation, cases, checkpoint, True) != times:
            raise ValueError("Distance bins or source masks changed during scoring")
        write_summary({"checkpoint": str(checkpoint), "inference_receipt": str(output / "skip16.json"),
                       "full_report": str(full_report), "cases": len(cases), "fold": 0, "seed": 17,
                       "dice": str(validation / "dice.json"), **audits, "distance_bin_upper_bounds_mm": bins,
                       "skip16": after, "full18": before,
                       "skip16_minus_full18_pp": {key: after[key] - before[key] for key in before},
                       "cpu_wall_seconds": perf_counter() - started}, output / "score16.json")
    print(output / "score16.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path, help="New standalone nnUNet_results root for the 16-call predictions")
    parser.add_argument("--score", action="store_true", help="Score completed masks on CPU and compare with the 18-call report")
    args = parser.parse_args()
    (score if args.score else run)(args.output_root.resolve())
