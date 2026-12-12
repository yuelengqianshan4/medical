import argparse
import json
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder, load_summary_json, save_summary_json
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.run.run_training_from_pretrained import get_trainer_from_args
from report import prediction_times


DATASET = "Dataset220_KiTS2023"
TRAINER = "COLIPRIPrimusTrainer"
PLANS = "COLIPRIPlans"
CONFIGURATION = "3d_fullres"
MODEL = f"{TRAINER}__{PLANS}__{CONFIGURATION}"
DEVICE = torch.device("cuda", 0)
REGIONS = {"kidney_and_masses": (1, 2, 3), "masses": (2, 3), "tumor": 2}
LABELS = {"kidney": 1, "tumor": 2, "cyst": 3}


def output_root(smoke):
    results = Path(os.environ["nnUNet_results"])
    return results.with_name("smoke_results") if smoke else results


def validation_cases(smoke):
    split_file = Path(os.environ["nnUNet_preprocessed"]) / DATASET / "splits_final.json"
    cases = json.loads(split_file.read_text())[0]["val"]
    return cases[:1] if smoke else cases


def write_json(data, path):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def dice_value(metrics):
    score = float(metrics["Dice"])
    return score if np.isfinite(score) else None


def smoke_train():
    results = output_root(True)
    os.environ["nnUNet_results"] = str(results)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = True
    trainer = get_trainer_from_args(DATASET, CONFIGURATION, 0, TRAINER, PLANS, DEVICE)
    try:
        trainer.on_train_start()
        trainer.on_train_epoch_start()
        model = getattr(trainer.network, "_orig_mod", trainer.network)
        weight = next(model.up_projection.parameters())
        starting_weight = weight.detach().clone()
        losses = []
        step_seconds = []
        for step in range(7):
            batch = next(trainer.dataloader_train)
            torch.cuda.synchronize(DEVICE)
            if step == 2:
                torch.cuda.reset_peak_memory_stats(DEVICE)
            start = perf_counter()
            metrics = trainer.train_step(batch)
            torch.cuda.synchronize(DEVICE)
            elapsed = perf_counter() - start
            loss = float(metrics["loss"])
            if not np.isfinite(loss):
                raise RuntimeError(f"Short training step {step + 1} produced loss {loss}")
            losses.append(loss)
            if step >= 2:
                step_seconds.append(elapsed)
            print(f"Smoke step {step + 1}/7  loss {loss:.6f}  step {elapsed:.3f} s", flush=True)
        if torch.equal(weight.detach(), starting_weight):
            raise RuntimeError("The decoder weights did not change during short training")

        checkpoint = Path(trainer.output_folder) / "checkpoint_final.safetensors"
        report = {
            "gpu": torch.cuda.get_device_name(DEVICE),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "compile": trainer._do_i_compile(),
            "batch_size": trainer.batch_size,
            "patch_size": trainer.configuration_manager.patch_size,
            "parameters": sum(p.numel() for p in model.parameters()),
            "backbone_parameters": sum(
                p.numel() for name, p in model.named_parameters() if not name.startswith("up_projection.")
            ),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(DEVICE) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(DEVICE) / 2**20,
            "warmup_steps": 2,
            "timed_step_seconds": step_seconds,
            "mean_step_seconds": mean(step_seconds),
            "median_step_seconds": median(step_seconds),
            "losses": losses,
        }
        trainer.save_checkpoint(str(checkpoint))
        write_json(report, checkpoint.parent / "smoke_metrics.json")
        print(json.dumps(report, indent=2))
    finally:
        trainer._shutdown_dataloaders()


def predict(smoke):
    results = output_root(smoke)
    model_dir = results / DATASET / MODEL
    image_dir = Path(os.environ["nnUNet_raw"]) / DATASET / "imagesTr"
    files = [[str(image_dir / f"{case}_0000.nii.gz")] for case in validation_cases(smoke)]
    predictor = nnUNetPredictor(device=DEVICE)
    predictor.initialize_from_trained_model_folder(str(model_dir), (0,), "checkpoint_final.safetensors")
    predictor.predict_from_files(files, str(results / "predictions"))


def counts_by_case(result):
    return {
        Path(case["prediction_file"]).name: {
            key: tuple(case["metrics"][key][field] for field in ("TP", "FP", "FN", "TN"))
            for key in REGIONS.values()
        }
        for case in result["metric_per_case"]
    }


def group_summary(result, keys):
    means = {k: result["mean"][k] for k in keys}
    foreground_mean = {
        metric: float(np.mean([v[metric] for v in means.values()]))
        for metric in next(iter(means.values()))
    }
    return {
        "foreground_mean": foreground_mean,
        "mean": means,
        "metric_per_case": [
            {**case, "metrics": {k: case["metrics"][k] for k in keys}}
            for case in result["metric_per_case"]
        ],
    }


def evaluate(smoke, validation):
    results = output_root(smoke)
    fold_dir = results / DATASET / MODEL / "fold_0"
    checkpoint = fold_dir / "checkpoint_final.safetensors"
    prediction_dir = fold_dir / "validation" if validation else results / "predictions"
    reference_dir = Path(os.environ["nnUNet_raw"]) / DATASET / "labelsTr"
    dice_path = prediction_dir / "dice.json"
    # A failed re-evaluation must not leave a previously accepted score in place.
    dice_path.unlink(missing_ok=True)
    cases = validation_cases(smoke)
    times = prediction_times(prediction_dir, cases, checkpoint, validation)
    keys = list(dict.fromkeys([*REGIONS.values(), *LABELS.values()]))
    result = compute_metrics_on_folder(
        str(reference_dir), str(prediction_dir), None, NibabelIOWithReorient(),
        ".nii.gz", keys, num_processes=1 if smoke else 8,
    )
    if prediction_times(prediction_dir, cases, checkpoint, validation) != times:
        raise ValueError("Predictions changed during scoring; rerun after prediction completes")
    if validation:
        official = load_summary_json(str(prediction_dir / "summary.json"))
        if len(official["metric_per_case"]) != len(cases) or counts_by_case(official) != counts_by_case(result):
            raise ValueError("Recomputed region counts disagree with the trainer's completed validation")

    report = {"fold": 0, "cases": len(cases)}
    for name, groups in (("regions", REGIONS), ("labels", LABELS)):
        summary = group_summary(result, groups.values())
        save_summary_json(summary, str(prediction_dir / f"summary_{name}.json"))
        report[name] = {
            "mean_foreground_dice": dice_value(summary["foreground_mean"]),
            "dice": {label: dice_value(summary["mean"][key]) for label, key in groups.items()},
        }
    write_json(report, dice_path)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke")
    commands.add_parser("predict").add_argument("--smoke", action="store_true")
    evaluation = commands.add_parser("evaluate").add_mutually_exclusive_group()
    evaluation.add_argument("--smoke", action="store_true")
    evaluation.add_argument("--validation", action="store_true", help="Evaluate the official trainer's final validation.")
    args = parser.parse_args()
    if args.command == "smoke":
        smoke_train()
    elif args.command == "predict":
        predict(args.smoke)
    else:
        evaluate(args.smoke, args.validation)


if __name__ == "__main__":
    main()
