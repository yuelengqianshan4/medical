"""Evaluate nnU-Net's largest-component rule for the tumor label on KiTS23 fold 0."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
from nnunetv2.evaluation.evaluate_predictions import compute_confusion_matrix
from nnunetv2.postprocessing.remove_connected_components import remove_all_but_largest_component_from_segmentation
from scipy.ndimage import find_objects, generate_binary_structure, label


DATASET = "Dataset220_KiTS2023"
MODEL = "COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres"
REGIONS = {"kidney_and_masses": [1, 2, 3], "masses": [2, 3], "tumor": [2]}


def region_dice(counts, region):
    tp = counts[np.ix_(region, region)].sum()
    total = counts[region, :].sum() + counts[:, region].sum()
    return float(2 * tp / total) if total else float("nan")


def read_masks(ref_path, pred_path):
    ref_image, pred_image = nib.load(ref_path), nib.load(pred_path)
    if ref_image.shape != pred_image.shape or not np.allclose(ref_image.affine, pred_image.affine, atol=1e-4):
        raise ValueError(f"Different grids for {ref_path.name}")
    return np.asanyarray(ref_image.dataobj), np.asanyarray(pred_image.dataobj)


def foreground_matrices(reference, prediction):
    if any(not np.issubdtype(x.dtype, np.integer) or x.min() < 0 or x.max() > 3 for x in (reference, prediction)):
        raise ValueError("Expected integer KiTS labels from 0 through 3")
    foreground = prediction != 0
    ids, n = label(foreground, structure=generate_binary_structure(3, 1))
    # Each component gets a 4x4 reference-by-prediction confusion matrix.
    index = 16 * ids[foreground] + 4 * reference[foreground] + prediction[foreground]
    return np.bincount(index, minlength=16 * (n + 1)).reshape(n + 1, 4, 4)[1:]


def inspect_foreground(ref_path, pred_path, output):
    reference, prediction = read_masks(ref_path, pred_path)
    matrices = foreground_matrices(reference, prediction)
    order = np.argsort(-matrices.sum(axis=(1, 2)), kind="stable")
    output.mkdir(parents=True, exist_ok=True)
    path = output / (pred_path.name.removesuffix(".nii.gz") + "_foreground.csv")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["volume_rank", "predicted_foreground_voxels", "true_foreground_overlap",
                         "predicted_kidney", "predicted_tumor", "predicted_cyst", "tumor_tp", "tumor_fp"])
        for rank, i in enumerate(order, 1):
            m = matrices[i]
            kidney, tumor, cyst = m.sum(axis=0)[1:]
            writer.writerow([rank, m.sum(), m[1:].sum(), kidney, tumor, cyst, m[2, 2], tumor - m[2, 2]])
    print(path)


def score_case(paths):
    ref_path, pred_path = paths
    reference, prediction = read_masks(ref_path, pred_path)
    before = compute_confusion_matrix(reference, prediction, [0, 1, 2, 3])
    if before[-1].sum() or before[:, -1].sum():
        raise ValueError(f"Unexpected label in {ref_path.name}")
    after = before.copy()
    removed_by_reference = np.zeros(4, dtype=np.int64)
    box = find_objects(prediction == 2, max_label=1)[0]
    if box is not None:
        original = prediction[box]
        filtered = remove_all_but_largest_component_from_segmentation(original, 2)
        # Only transitions from predicted tumor to background can occur.
        removed_by_reference = np.bincount(reference[box][original != filtered], minlength=4)
        after[:4, 2] -= removed_by_reference
        after[:4, 0] += removed_by_reference
    row = {"case": ref_path.name.removesuffix(".nii.gz"),
           "lost_tumor_tp": int(removed_by_reference[2]),
           "removed_tumor_fp": int(removed_by_reference.sum() - removed_by_reference[2])}
    for region, labels in REGIONS.items():
        row[f"{region}_before"] = region_dice(before, labels)
        row[f"{region}_after"] = region_dice(after, labels)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")))
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inspect-case", help="Rank six-connected components of the entire predicted foreground in one case")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    pred_dir = args.predictions or args.data_root / "nnUNet_results" / DATASET / MODEL / "fold_0/validation"
    ref_dir = args.data_root / "nnUNet_raw" / DATASET / "labelsTr"
    split = args.data_root / "nnUNet_preprocessed" / DATASET / "splits_final.json"
    names = sorted(f"{case}.nii.gz" for case in json.loads(split.read_text())[0]["val"])
    if args.inspect_case:
        name = f"{args.inspect_case}.nii.gz"
        if name not in names:
            raise ValueError(f"Case outside the validation split: {args.inspect_case}")
        inspect_foreground(ref_dir / name, pred_dir / name, args.output)
        return
    if sorted(path.name for path in pred_dir.glob("*.nii.gz")) != names:
        raise ValueError("Predictions must match the complete fold 0 validation split")
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(score_case, [(ref_dir / name, pred_dir / name) for name in names]))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cases.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {"predictions": str(pred_dir), "reference": str(ref_dir), "split": str(split),
               "cases": len(rows), "label": 2, "background_label": 0, "workers": args.workers}
    for version in ("before", "after"):
        scores = {r: float(np.nanmean([row[f"{r}_{version}"] for row in rows])) for r in REGIONS}
        summary[version] = {**scores, "mean_foreground": float(np.mean(list(scores.values())))}
    summary.update(
        cases_losing_tumor_tp=sum(row["lost_tumor_tp"] > 0 for row in rows),
        lost_tumor_tp=sum(row["lost_tumor_tp"] for row in rows),
        removed_tumor_fp=sum(row["removed_tumor_fp"] for row in rows),
        seconds=perf_counter() - started,
    )
    output = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
