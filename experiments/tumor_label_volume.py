"""Compare raw and preprocessed fold-0 tumor label volumes in millilitres."""
import argparse
import csv
import json
import os
from pathlib import Path
import pickle

import blosc2
import nibabel as nib
import numpy as np


HERE = Path(__file__).resolve().parent
DATASET = "Dataset220_KiTS2023"


def measure(case, raw, config, plans, spacing, metric):
    with (config / f"{case}.pkl").open("rb") as f:
        properties = pickle.load(f)
    image = nib.load(raw / f"{case}.nii.gz")
    np.testing.assert_allclose(image.affine, properties["nibabel_stuff"]["original_affine"])
    if image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError(f"Unexpected spatial units for {case}")
    canonical = nib.as_closest_canonical(image)
    np.testing.assert_allclose(canonical.header.get_zooms()[::-1], properties["spacing"])
    order = plans["transpose_forward"]
    oriented = np.asarray(canonical.dataobj).T.transpose(order)
    np.testing.assert_array_equal(oriented.shape, properties["shape_before_cropping"])
    if oriented.dtype.kind not in "iu" or oriented.min() < 0 or oriented.max() > 3:
        raise ValueError(f"Unexpected raw labels for {case}")
    raw_tumor = int(np.count_nonzero(oriented == 2))
    if raw_tumor != metric["n_ref"] or raw_tumor == 0:
        raise ValueError(f"Tumor reference count disagrees with fold-0 evaluation for {case}")
    crop = oriented[tuple(slice(a, b) for a, b in properties["bbox_used_for_cropping"])]
    crop_tumor = int(np.count_nonzero(crop == 2))
    np.testing.assert_array_equal(crop.shape, properties["shape_after_cropping_and_before_resampling"])
    source_spacing = np.array(properties["spacing"])[order]
    expected_shape = np.rint(np.array(crop.shape) * source_spacing / spacing).astype(int)
    seg = blosc2.open(str(config / f"{case}_seg.b2nd"), mode="r", dparams={"nthreads": 1})
    np.testing.assert_array_equal(seg.shape, (1, *expected_shape))
    labels = seg[:]
    if labels.dtype.kind not in "iu" or labels.min() < -1 or labels.max() > 3:
        raise ValueError(f"Unexpected preprocessed labels for {case}")
    tumor = int(np.count_nonzero(labels == 2))
    raw_ml = raw_tumor * abs(np.linalg.det(image.affine[:3, :3])) / 1000
    prepared_ml = tumor * np.prod(spacing) / 1000
    return dict(case=case, zero_overlap=metric["TP"] == 0,
                raw_spacing_mm="x".join(f"{s:.6g}" for s in image.header.get_zooms()),
                raw_tumor_voxels=raw_tumor, cropped_out_tumor_voxels=raw_tumor - crop_tumor,
                preprocessed_tumor_voxels=tumor, preprocessed_fill_voxels=int(np.count_nonzero(labels == -1)),
                raw_ml=raw_ml, preprocessed_ml=prepared_ml, change_pct=100 * (prepared_ml / raw_ml - 1))


def describe(rows):
    result = {"cases": len(rows)}
    for key in ("raw_ml", "preprocessed_ml", "change_pct"):
        result[key] = dict(zip(("min", "q25", "median", "q75", "max"),
                               np.percentile([r[key] for r in rows], [0, 25, 50, 75, 100]).tolist()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline"))
    args = parser.parse_args()
    blosc2.set_nthreads(1)
    audit = HERE / "score-audit"
    pre = args.data_root / "nnUNet_preprocessed" / DATASET
    plans = json.loads((pre / "COLIPRIPlans.json").read_text())
    config = plans["configurations"]["3d_fullres"]
    spacing = np.array(config["spacing"])
    dataset = json.loads((pre / "dataset.json").read_text())
    if dataset["labels"]["tumor"] != 2 or plans["image_reader_writer"] != "NibabelIOWithReorient":
        raise ValueError("Unexpected tumor label or image orientation convention")
    val = json.loads((pre / "splits_final.json").read_text())[0]["val"]
    scores = json.loads((audit / "summary_labels.json").read_text())["metric_per_case"]
    metrics = {Path(r["reference_file"]).name.removesuffix(".nii.gz"): r["metrics"]["2"] for r in scores}
    if len(val) != 98 or set(metrics) != set(val):
        raise ValueError("Cases differ from fold-0 validation")
    raw = args.data_root / "nnUNet_raw" / DATASET / "labelsTr"
    rows = [measure(case, raw, pre / config["data_identifier"], plans, spacing, metrics[case]) for case in sorted(val)]
    with (audit / "tumor_label_volumes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"tumor_label": 2, "preprocessed_spacing_mm": spacing.tolist(), "crop_fill": -1,
               "raw_volume_method": "Absolute raw NIfTI affine determinant, using KiTS23 millimetre spacing convention",
               "preprocessed_volume_method": "Target spacing from 3d_fullres plans, checked against every saved grid",
               "cropped_out_tumor_voxels": sum(r["cropped_out_tumor_voxels"] for r in rows),
               "cases_with_preprocessed_fill": sum(r["preprocessed_fill_voxels"] > 0 for r in rows),
               "cases_losing_all_tumor": sum(r["preprocessed_tumor_voxels"] == 0 for r in rows),
               "zero_overlap": describe([r for r in rows if r["zero_overlap"]]),
               "other": describe([r for r in rows if not r["zero_overlap"]])}
    (audit / "tumor_label_volume_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
