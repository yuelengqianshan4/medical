"""Score the baseline fold with the KiTS23 challenge evaluator on native CT grids."""

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np


DATASET = "Dataset220_KiTS2023"
MODEL = "COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres"


def score_case(paths):
    from kits23.evaluation.metrics import compute_metrics_for_case

    pred, ref = paths
    pred_image, ref_image = nib.load(pred), nib.load(ref)
    if pred_image.shape != ref_image.shape or not np.allclose(
        pred_image.affine, ref_image.affine, atol=1e-5, rtol=0
    ):
        raise ValueError(f"{pred.name} has a different physical grid from the reference")
    return compute_metrics_for_case(str(pred), str(ref))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")))
    parser.add_argument("--predictions", type=Path, help="Fold validation directory containing the predictions and region summary")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    root = args.data_root
    sys.path.insert(0, str(root / "kits23"))
    from kits23.configuration.labels import HEC_NAME_LIST, HEC_SD_TOLERANCES_MM

    split = root / "nnUNet_preprocessed" / DATASET / "splits_final.json"
    pred_dir = args.predictions or root / "nnUNet_results" / DATASET / MODEL / "fold_0" / "validation"
    output = args.output or (pred_dir.parent / "surface-dice" if args.predictions else Path("experiments/surface-dice"))
    cases = sorted(json.loads(split.read_text())[0]["val"])
    if len(cases) != 98 or sorted(p.name for p in pred_dir.glob("*.nii.gz")) != [
        f"{case}.nii.gz" for case in cases
    ]:
        raise ValueError("Expected exactly the 98 validation predictions from fold 0")
    pairs = [(pred_dir / f"{case}.nii.gz", root / "kits23/dataset" / case / "segmentation.nii.gz")
             for case in cases]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = np.stack(list(pool.map(score_case, pairs)))
    elapsed = perf_counter() - started

    audit = json.loads((pred_dir / "summary_regions.json").read_text())
    by_case = {Path(row["prediction_file"]).name: row["metrics"] for row in audit["metric_per_case"]}
    nnunet_dice = np.array([[by_case[f"{case}.nii.gz"][key]["Dice"]
                              for key in ("(1, 2, 3)", "(2, 3)", "2")] for case in cases])
    max_difference = float(np.max(np.abs(scores[:, :, 0] - nnunet_dice)))
    means = scores.mean(axis=0)
    summary = {
        "predictions": str(pred_dir), "split": str(split), "reference": str(root / "kits23/dataset"),
        "cases": len(cases), "workers": args.workers, "wall_seconds": elapsed,
        "tolerances_mm": HEC_SD_TOLERANCES_MM, "max_case_region_volume_dice_difference": max_difference,
        "volume_dice": dict(zip(HEC_NAME_LIST, means[:, 0])),
        "surface_dice": dict(zip(HEC_NAME_LIST, means[:, 1])),
        "mean_volume_dice": float(means[:, 0].mean()), "mean_surface_dice": float(means[:, 1].mean()),
    }
    report = json.dumps(summary, indent=2, allow_nan=False)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case"] + [f"{region}_{metric}" for region in HEC_NAME_LIST
                                     for metric in ("volume_dice", "surface_dice")])
        for case, metrics in zip(cases, scores):
            writer.writerow([case, *metrics.ravel()])
    (output / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
