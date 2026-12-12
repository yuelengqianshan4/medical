"""Locate tumor–kidney errors by native-grid voxel-center distance to the opposite reference class."""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, label

from baseline_summary import write_summary
from validation_subgroups import map_cases

ERRORS = ("tumor_to_kidney_parenchyma", "kidney_parenchyma_to_tumor")
FN_COMPONENTS = ("zero_tumor_overlap", "positive_tumor_overlap")
FAR_MM = 5.0


def distance_bins(tumor, spacing, tolerance):
    """Return the tumor box plus a 5 mm margin and three distance bins inside the box."""
    box = find_objects(tumor, max_label=1)[0]
    pad = np.ceil(FAR_MM / spacing).astype(int)
    box = tuple(slice(max(0, b.start - p), min(n, b.stop + p))
                for b, p, n in zip(box, pad, tumor.shape))
    local = tumor[box]
    bins = np.empty(local.shape, dtype=np.uint8)
    for mask in (local, ~local):
        distances = distance_transform_edt(mask, sampling=spacing)[mask]
        bins[mask] = (distances > tolerance).astype(np.uint8) + (distances > FAR_MM)
    return box, bins


def case_counts(ref, pred, box, bins, ref_components, component_count, audited):
    ref_local, pred_local = ref[box], pred[box]
    by_prediction = np.bincount(pred_local[ref_local == 2], minlength=4)
    by_reference = np.bincount(ref[pred == 2], minlength=4)
    tp = int(by_prediction[2])
    if tp != audited["tp"] or tp != by_reference[2]:
        raise ValueError("Native tumor TP differs from the tumor Dice gap audit")
    for i, name in ((0, "background"), (1, "kidney_parenchyma"), (3, "cyst")):
        if (by_prediction[i] != audited["error_voxels"][f"tumor_to_{name}"] or
                by_reference[i] != audited["error_voxels"][f"{name}_to_tumor"]):
            raise ValueError("Native tumor FP/FN counts differ from the tumor Dice gap audit")

    fn_mask = (ref_local == 2) & (pred_local == 1)
    fn = np.bincount(bins[fn_mask], minlength=3)
    detected = np.bincount(ref_components[(ref_local == 2) & (pred_local == 2)],
                           minlength=component_count + 1) > 0
    cells = 3 * detected[ref_components[fn_mask]].astype(np.uint8) + bins[fn_mask]
    by_component = np.bincount(cells, minlength=6).reshape(2, 3)
    fp = np.bincount(bins[(ref_local == 1) & (pred_local == 2)], minlength=3)
    # A voxel outside this padded box must exceed 5 mm from every reference tumor center.
    fp[2] += by_reference[1] - fp.sum()
    denominator = int(by_prediction.sum() + by_reference.sum())
    if fn.sum() != by_prediction[1] or fp.sum() != by_reference[1] or not np.array_equal(by_component.sum(axis=0), fn):
        raise ValueError("Distance bins lost tumor–kidney errors")
    return {"dice_denominator": denominator, "error_voxels": dict(zip(ERRORS, (fn.tolist(), fp.tolist()))),
            "tumor_to_kidney_by_ref_component_voxels": dict(zip(FN_COMPONENTS, by_component.tolist()))}


def group_scores(cases, audit):
    groups = {}
    for group in ("all", "diameter_le_4_cm"):
        members = [v for k, v in cases.items() if group == "all" or (
            audit["cases"][k]["diameter_cm"] is not None and audit["cases"][k]["diameter_cm"] <= 4)]
        expected = audit["groups"][group]
        if len(members) != expected["n"]:
            raise ValueError(f"{group} membership differs from the tumor Dice gap audit")
        points = {name: np.mean([100 * np.array(m["error_voxels"][name]) / m["dice_denominator"]
                                 for m in members], axis=0) for name in ERRORS}
        for name in ERRORS:
            if abs(points[name].sum() - expected["dice_gap_points"][name]) > 1e-9:
                raise ValueError(f"{group} {name} distance bins do not reproduce the audited Dice deficit")
        fn_parts = np.mean([100 * np.array([m["tumor_to_kidney_by_ref_component_voxels"][k] for k in FN_COMPONENTS])
                            / m["dice_denominator"] for m in members], axis=0)
        if not np.allclose(fn_parts.sum(axis=0), points[ERRORS[0]], atol=1e-9, rtol=0):
            raise ValueError(f"{group} tumor component contributions do not reproduce the tumor-to-kidney deficit")
        def shares(counts, total):
            return [float(100 * n / d) if d else None for n, d in zip(counts, total)]

        component_scores = {k: {"gap_points": part.tolist(),
                                "share_of_fn_bin_percent": shares(part, points[ERRORS[0]]),
                                "within_component_class_percent": shares(part, [part.sum()] * 3)}
                            for k, part in zip(FN_COMPONENTS, fn_parts)}
        combined = points[ERRORS[0]] + points[ERRORS[1]]
        groups[group] = {"n": len(members), "dice_gap_points": {k: v.tolist() for k, v in points.items()},
                         "combined_gap_points": combined.tolist(),
                         "share_of_combined_gap_percent": (100 * combined / combined.sum()).tolist(),
                         "tumor_to_kidney_by_ref_component": component_scores}
    return groups


def analyze(paths, workers=1):
    audits = [json.loads(path.read_text()) for path in paths]
    first = audits[0]
    ids = sorted(json.loads(Path(first["split"]).read_text())[0]["val"])
    if len(set(ids)) != 98 or len(ids) != 98:
        raise ValueError("Expected the 98 validation cases of fold 0")
    official = [json.loads((Path(a["predictions"]).parent / "surface-dice/summary.json").read_text()) for a in audits]
    tolerance = official[0]["tolerances_mm"]["tumor"]
    for a, scores in zip(audits, official):
        if (a["reference"] != first["reference"] or sorted(a["cases"]) != ids or a["split"] != first["split"]
                or scores["tolerances_mm"]["tumor"] != tolerance or scores["predictions"] != a["predictions"]):
            raise ValueError("Inconsistent references, predictions, fold or physical tolerance")

    def count_case(case):
        name = f"{case}.nii.gz"
        img = nib.load(Path(first["reference"]) / name)
        ref = np.asanyarray(img.dataobj)
        basis = img.affine[:3, :3]
        spacing = np.linalg.norm(basis, axis=0)
        directions = basis / spacing
        if (img.header.get_xyzt_units()[0] not in ("unknown", "mm")
                or not np.allclose(directions.T @ directions, np.eye(3), atol=1e-5, rtol=0)
                or not np.allclose(spacing, img.header.get_zooms()[:3], atol=1e-5, rtol=0)):
            raise ValueError(f"Unsupported distance geometry for {case}")
        box, bins = distance_bins(ref == 2, spacing, tolerance)
        ref_components, count = label(ref[box] == 2, structure=np.ones((3, 3, 3), dtype=bool))
        counts = []
        for a in audits:
            pred = nib.load(Path(a["predictions"]) / name)
            if pred.shape != img.shape or not np.allclose(pred.affine, img.affine, atol=1e-5, rtol=0):
                raise ValueError(f"Prediction and reference grids differ for {case}")
            counts.append(case_counts(ref, np.asanyarray(pred.dataobj), box, bins, ref_components, count,
                                      a["cases"][case]))
        return case, counts

    outputs = [{"gap_audit": str(path), "cases": {}} for path in paths]
    for case, counts in map_cases(count_case, ids, workers):
        for out, row in zip(outputs, counts):
            out["cases"][case] = row
    for a, out in zip(audits, outputs):
        out["groups"] = group_scores(out["cases"], a)
    return {"distance_mm": "FN to nearest non-tumor reference voxel center; FP to nearest tumor reference voxel center",
            "bin_upper_bounds_mm": [tolerance, FAR_MM, None],
            "ref_component_definition": "26-connected native reference tumor, all component sizes. Positive overlap means "
                                        "one or more voxels of the component are predicted as tumor.",
            "aggregation": "100 * bin count / (2*TP+FP+FN) per case, then equal-weight mean", "runs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gap_audits", type=Path, nargs="+", help="tumor_dice_gap.json for each run")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="Number of cases to score in parallel")
    args = parser.parse_args()
    write_summary(analyze(args.gap_audits, args.workers), args.output)
