"""Measure the median absolute 2x2 axial mixed HU difference inside labeled renal parenchyma."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import nibabel as nib
import numpy as np


def measure(case, native):
    ct = nib.load(native / case / "imaging.nii.gz")
    ref = nib.load(native / case / "segmentation.nii.gz")
    if ct.shape != ref.shape or not np.allclose(ct.affine, ref.affine, rtol=0, atol=1e-5):
        raise ValueError(f"CT and labels have different grids for {case}")
    if ct.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError(f"Unexpected spatial unit for {case}")
    spacing = nib.affines.voxel_sizes(ct.affine)
    axes = np.abs(ct.affine[:3, :3]) / spacing
    x, y, z = np.argmax(axes, axis=1)
    if len({x, y, z}) != 3 or not np.allclose(axes[:, [x, y, z]], np.eye(3), rtol=0, atol=1e-5):
        raise ValueError(f"Expected axis-aligned native CT for {case}")
    kidney = np.asarray(ref.dataobj) == 1
    box = []
    for axis in range(3):
        occupied = np.flatnonzero(kidney.any(axis=tuple(i for i in range(3) if i != axis)))
        box.append(slice(occupied[0], occupied[-1] + 1))
    box = tuple(box)
    k = kidney[box].transpose(z, x, y)
    valid = k[:, :-1, :-1] & k[:, :-1, 1:] & k[:, 1:, :-1] & k[:, 1:, 1:]
    # Slice the raw proxy once per case. Nibabel applies any header HU scale and offset.
    image = np.asarray(ct.dataobj[box], dtype=np.float64).transpose(z, x, y)
    change = image[:, :-1, :-1][valid] - image[:, :-1, 1:][valid] - image[:, 1:, :-1][valid] + image[:, 1:, 1:][valid]
    if not change.size or not np.isfinite(change).all():
        raise ValueError(f"Missing or non-finite parenchyma differences for {case}")
    return {"case": case, "eligible_cells": change.size, "median_absolute_mixed_difference_hu": float(np.median(np.abs(change))),
            "in_plane_spacing_mm": [float(spacing[x]), float(spacing[y])], "slice_spacing_mm": float(spacing[z])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    split = args.data_root / "nnUNet_preprocessed/Dataset220_KiTS2023/splits_final.json"
    cases = sorted(json.loads(split.read_text())[0]["val"])
    if len(set(cases)) != len(cases) or len(cases) != 98:
        raise ValueError("Expected the 98 fold-0 validation cases")
    native = args.data_root / "kits23/dataset"
    start = perf_counter()
    rows = [measure(case, native) for case in cases]
    scores = [r["median_absolute_mixed_difference_hu"] for r in rows]
    for row, v in zip(rows, scores):
        row["rank_first"] = 1 + sum(s > v for s in scores)
        row["rank_last"] = sum(s >= v for s in scores)
    index = next(r for r in rows if r["case"] == "case_00180")
    limit = math.ceil(.05 * len(cases))
    if index["rank_last"] <= limit:
        decision = "inside"
    elif index["rank_first"] > limit:
        decision = "outside"
    else:
        decision = "tied_across_boundary"
    result = {"source": str(native), "split": str(split), "workers": 1, "wall_seconds": perf_counter() - start,
              "metric": "native axial overlapping 2x2 cells, all 4 labels kidney (1); median abs(I00-I01-I10+I11), HU",
              "cohort_median_hu": median(scores), "top_five_percent_last_rank": limit, "index_case": index,
              "index_case_top_five_percent": decision, "cases": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{index['case']}: {index['median_absolute_mixed_difference_hu']} HU, ranks {index['rank_first']}–{index['rank_last']}/{len(cases)}, {decision}")


if __name__ == "__main__":
    main()
