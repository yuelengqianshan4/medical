"""Test the prespecified mass-majority foreground component filter on fold 0, one case at a time."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from tumor_components import DATASET, MODEL, REGIONS, foreground_matrices, read_masks, region_dice


def compare(case, size_cm, reference, predictions, archived):
    name = case + ".nii.gz"
    ref, pred = read_masks(reference / name, predictions / name)
    components = foreground_matrices(ref, pred)
    predicted = components.sum(axis=1)
    discard = predicted[:, 2] + predicted[:, 3] > predicted[:, 1]
    removed = components[discard].sum(axis=0)
    before = components.sum(axis=0)
    before[:, 0] = np.bincount(ref[pred == 0], minlength=4)
    after = before - removed
    after[:, 0] += removed.sum(axis=1)
    row = {"case": case, "radiographic_size_cm": size_cm, "components_removed": int(discard.sum()),
           "voxels_removed": int(removed.sum())}
    for phase, counts in (("before", before), ("after", after)):
        scores = {}
        for region, ids in REGIONS.items():
            scores[region] = region_dice(counts, ids)
            if phase == "before":
                key = str(tuple(ids)) if len(ids) > 1 else str(ids[0])
                tp = int(counts[np.ix_(ids, ids)].sum())
                fp, fn = int(counts[:, ids].sum()) - tp, int(counts[ids, :].sum()) - tp
                if (tp, fp, fn) != tuple(archived[key][field] for field in ("TP", "FP", "FN")):
                    raise ValueError(f"Original counts differ from the saved {region} score for {case}")
        scores["mean_foreground"] = mean(scores.values())
        row.update({f"{key}_{phase}": value for key, value in scores.items()})
        tp = int(counts[2, 2])
        row.update({f"tumor_tp_{phase}": tp, f"tumor_fp_{phase}": int(counts[:, 2].sum()) - tp,
                    f"tumor_fn_{phase}": int(counts[2].sum()) - tp})
    return row


def summarize(rows):
    scores, counts = {}, {}
    for key in (*REGIONS, "mean_foreground"):
        before = [r[f"{key}_before"] for r in rows]
        after = [r[f"{key}_after"] for r in rows]
        scores[key] = {"before": mean(before), "after": mean(after),
                       "improved": sum(b < a for b, a in zip(before, after)),
                       "worsened": sum(b > a for b, a in zip(before, after))}
    for key in ("tp", "fp", "fn"):
        counts[key] = {phase: sum(r[f"tumor_{key}_{phase}"] for r in rows) for phase in ("before", "after")}
    zero = {phase: [r["case"] for r in rows if r[f"tumor_tp_{phase}"] == 0] for phase in ("before", "after")}
    zero["new"] = sorted(set(zero["after"]) - set(zero["before"]))
    return {"cases": len(rows), "cases_with_removals": sum(bool(r["voxels_removed"]) for r in rows),
            "dice": scores, "tumor_counts": counts, "tumor_zero_overlap": zero}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")))
    parser.add_argument("--predictions", type=Path, help="Official validation directory for the checkpoint being evaluated")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    predictions = args.predictions or args.data_root / "nnUNet_results" / DATASET / MODEL / "fold_0/validation"
    reference = args.data_root / "nnUNet_raw" / DATASET / "labelsTr"
    split = args.data_root / "nnUNet_preprocessed" / DATASET / "splits_final.json"
    cases = sorted(json.loads(split.read_text())[0]["val"])
    if len(cases) != 98 or sorted(p.name for p in predictions.glob("*.nii.gz")) != [c + ".nii.gz" for c in cases]:
        raise ValueError("Expected all and only the 98 fold-0 validation predictions")
    sizes = {x["case_id"]: x["radiographic_size"] for x in json.loads((args.data_root / "kits23/dataset/kits23.json").read_text())}
    records = json.loads((predictions / "summary_regions.json").read_text())["metric_per_case"]
    archived = {Path(r["prediction_file"]).name.removesuffix(".nii.gz"): r["metrics"] for r in records}
    if len(records) != 98 or set(archived) != set(cases):
        raise ValueError("Saved region scores must cover the 98 validation cases")
    start = perf_counter()
    rows = [compare(c, sizes[c], reference, predictions, archived[c]) for c in cases]
    groups = {"all": rows, "index_case": [r for r in rows if r["case"] == "case_00484"],
              "other_97": [r for r in rows if r["case"] != "case_00484"]}
    measured = [r for r in rows if r["radiographic_size_cm"] is not None]
    groups.update(le_4_cm=[r for r in measured if r["radiographic_size_cm"] <= 4],
                  over_4_cm=[r for r in measured if r["radiographic_size_cm"] > 4],
                  over_7_cm=[r for r in measured if r["radiographic_size_cm"] > 7],
                  missing_diameter=[r for r in rows if r["radiographic_size_cm"] is None])
    groups = {key: summarize(values) for key, values in groups.items()}
    other = groups["other_97"]
    primary = other["dice"]["mean_foreground"]
    summary = {"predictions": str(predictions), "reference": str(reference), "split": str(split),
               "rule": "six-connected predicted foreground; remove whole component iff predicted tumor+cyst > kidney",
               "index_case": "case_00484", "workers": 1, "wall_seconds": perf_counter() - start, "groups": groups,
               "meets_other_97_screen": primary["after"] > primary["before"] and not other["tumor_zero_overlap"]["new"]}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cases.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"{len(rows)} cases; other-97 screen: {summary['meets_other_97_screen']}; {args.output}")


if __name__ == "__main__":
    main()
