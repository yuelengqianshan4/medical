"""Summarize tumor size and the cyst-volume sensitivity check on fold 0."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
from statistics import mean

if __package__:
    from .baseline_summary import FOLD, SEEDS, read_seed, write_summary
else:
    from baseline_summary import FOLD, SEEDS, read_seed, write_summary


def by_case(path, predictions=None):
    rows = json.loads(path.read_text())["metric_per_case"]
    cases = {}
    for row in rows:
        pred = Path(row["prediction_file"])
        case = pred.name.removesuffix(".nii.gz")
        if case in cases or (predictions and pred.parent.resolve() != predictions):
            raise ValueError(f"Repeated case or wrong prediction directory for {pred} in {path}")
        cases[case] = row["metrics"]
    return cases


def map_cases(function, cases, workers):
    if workers == 1:
        yield from map(function, cases)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(function, cases)


def tumor_confusion(directory, reference, cases, expected, workers=1):
    import nibabel as nib
    import numpy as np
    from nnunetv2.evaluation.evaluate_predictions import compute_confusion_matrix

    labels = ("background", "kidney_parenchyma", "tumor", "cyst")
    scores = by_case(directory / "summary_labels.json", directory)
    if scores.keys() != expected or set(cases) - expected:
        raise ValueError("The scores and requested cases must belong to fold 0")

    def count_case(case):
        name = f"{case}.nii.gz"
        ref, pred = nib.load(reference / name), nib.load(directory / name)
        if ref.shape != pred.shape or not np.allclose(ref.affine, pred.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Different physical grids for {case}")
        # Visit aligned voxels in NIfTI storage order so nnU-Net can flatten without a volume copy.
        counts = compute_confusion_matrix(np.asanyarray(ref.dataobj).T, np.asanyarray(pred.dataobj).T, [0, 1, 2, 3])
        if counts[-1].sum() or counts[:, -1].sum():
            raise ValueError(f"Unexpected label in {case}")
        counts = counts[:4, :4]
        for label in (1, 2, 3):
            tp = int(counts[label, label])
            fp, fn = int(counts[:, label].sum()) - tp, int(counts[label].sum()) - tp
            scored = scores[case][str(label)]
            if (tp, fp, fn, int(counts.sum()) - tp - fp - fn) != tuple(scored[k] for k in ("TP", "FP", "FN", "TN")):
                raise ValueError(f"Mask counts disagree with the saved score for {case}, label {label}")
        total_ref = int(counts[2].sum())
        total_fp = int(counts[:, 2].sum() - counts[2, 2])
        return case, {
            "confusion_rows_reference_columns_prediction": counts.tolist(),
            "reference_tumor_voxels": total_ref,
            "reference_tumor_predicted_as": {
                key: {"voxels": int(counts[2, i]), "percent": 100 * int(counts[2, i]) / total_ref if total_ref else None}
                for i, key in enumerate(labels)},
            "false_positive_tumor_voxels": total_fp,
            "false_positive_tumor_by_reference": {
                key: {"voxels": int(counts[i, 2]), "percent": 100 * int(counts[i, 2]) / total_fp if total_fp else None}
                for i, key in enumerate(labels) if i != 2},
        }

    return {"predictions": str(directory), "reference": str(reference), "label_order": labels,
            "cases": dict(map_cases(count_case, cases, workers))}


def case_errors(directory, expected, sizes, predictions=None):
    labels = by_case(directory / "summary_labels.json", predictions)
    regions = by_case(directory / "summary_regions.json", predictions)
    if labels.keys() != expected or regions.keys() != expected:
        raise ValueError(f"Expected the 98 fold-0 cases in both summaries at {directory}")
    cases = {}
    for case in sorted(expected):
        tumor, cyst = labels[case]["2"], labels[case]["3"]
        if tumor != regions[case]["2"] or not tumor["n_ref"]:
            raise ValueError(f"Inconsistent tumor reference or label/region metrics for {case}")
        cases[case] = {
            "small": sizes[case] is not None and sizes[case] <= 4,
            "tumor_ref": tumor["n_ref"], "cyst_ref": cyst["n_ref"],
            "tumor_dice": tumor["Dice"], "cyst_dice": cyst["Dice"] if cyst["n_ref"] else None,
            "cyst_fp": cyst["FP"],
        }
    positives = [d["cyst_dice"] for d in cases.values() if d["cyst_ref"]]
    small = [d["tumor_dice"] for d in cases.values() if d["small"]]
    failures = {
        "tumor_zero": [k for k, d in cases.items() if d["tumor_dice"] == 0],
        "small_tumor_zero": [k for k, d in cases.items() if d["small"] and d["tumor_dice"] == 0],
        "small_tumor_below_half": [k for k, d in cases.items() if d["small"] and d["tumor_dice"] < .5],
        "cyst_positive_zero": [k for k, d in cases.items() if d["cyst_dice"] == 0],
        "cyst_negative_fp": [k for k, d in cases.items() if not d["cyst_ref"] and d["cyst_fp"]],
    }
    metrics = {"tumor_mean_percent": 100 * mean(d["tumor_dice"] for d in cases.values()),
               "small_tumor_mean_percent": 100 * mean(small), "cyst_positive_mean_percent": 100 * mean(positives),
               "cyst_negative_fp_voxels": sum(d["cyst_fp"] for d in cases.values() if not d["cyst_ref"]),
               **{name + "_cases": len(ids) for name, ids in failures.items()}}
    return cases, {"small_tumor_n": len(small), "cyst_positive_n": len(positives),
                   "cyst_negative_n": len(cases) - len(positives), "metrics": metrics, "failures": failures}


def controlled_errors(snapshot, data_root, sizes, expected):
    runs = json.loads(snapshot.read_text())
    if runs["evidence"] != "recorded_reports_and_attempts":
        raise ValueError("The controlled error analysis requires actual seed reports")
    seeds = runs["train_only_seeds"]
    control = runs["development_seed_17"]
    if [r["seed"] for r in seeds] != list(SEEDS) or control["seed"] != 17:
        raise ValueError("Expected the three controlled seeds and the seed-17 normalization control")
    results, cases_by_run = {}, {}
    fold_data = Path(__file__).with_name("fold0-data")
    for row, name, data in ([(r, str(r["seed"]), fold_data) for r in seeds] +
                            [(control, "development_17", data_root / "nnUNet_preprocessed")]):
        results[name] = {"status": row["status"], "report": row["report"]}
        if row["status"] != "complete":
            continue
        report = Path(row["report"]).resolve()
        current = read_seed(report.parents[2], data, row["seed"])
        if (current["report"] != str(report) or current["status"] != "complete" or
                current["dice_percent"] != row["dice_percent"]):
            raise ValueError(f"The controlled report changed or is invalid: {report}")
        directory = report.parent / FOLD / "validation"
        cases, errors = case_errors(directory, expected, sizes, directory)
        if not math.isclose(errors["metrics"]["tumor_mean_percent"], row["dice_percent"]["tumor"], abs_tol=1e-8):
            raise ValueError(f"Per-case tumor Dice does not match the report at {directory}")
        if cases_by_run:
            previous = next(iter(cases_by_run.values()))
            if any((v["tumor_ref"], v["cyst_ref"]) != (previous[k]["tumor_ref"], previous[k]["cyst_ref"])
                   for k, v in cases.items()):
                raise ValueError(f"Per-case reference counts changed at {directory}")
        results[name].update(errors)
        cases_by_run[name] = cases

    repeated, paired = None, None
    seed_keys = [str(seed) for seed in SEEDS]
    if all(k in cases_by_run for k in seed_keys):
        repeated = {}
        for metric in results[seed_keys[0]]["failures"]:
            affected = {case: [int(k) for k in seed_keys if case in results[k]["failures"][metric]]
                        for case in sorted(expected)}
            repeated[metric] = {case: ids for case, ids in affected.items() if len(ids) >= 2}
    if "17" in cases_by_run and "development_17" in cases_by_run:
        a, b = results["17"], results["development_17"]
        paired = {"metric_differences": {k: value - b["metrics"][k] for k, value in a["metrics"].items()},
                  "failures_by_case": {
                      k: {"resolved": sorted(set(b["failures"][k]) - set(ids)),
                          "new": sorted(set(ids) - set(b["failures"][k]))} for k, ids in a["failures"].items()}}
        paired["per_case_differences"] = {}
        for case, new in cases_by_run["17"].items():
            old = cases_by_run["development_17"][case]
            delta = {"tumor_dice_percentage_points": 100 * (new["tumor_dice"] - old["tumor_dice"]),
                     "in_diameter_le_4_cm_group": new["small"]}
            if new["cyst_ref"]:
                delta["cyst_positive_dice_percentage_points"] = 100 * (new["cyst_dice"] - old["cyst_dice"])
            else:
                delta["cyst_negative_fp_voxels"] = new["cyst_fp"] - old["cyst_fp"]
            paired["per_case_differences"][case] = delta
    return {"status": "complete" if repeated is not None else "incomplete", "runs": results,
            "failures_in_at_least_two_train_only_seeds": repeated, "seed17_train_only_minus_development": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")))
    parser.add_argument("--summaries", type=Path, help="Use the summaries in this run's validation directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline-summary", type=Path, help="Analyze the controlled runs listed in this baseline_summary.json")
    mode.add_argument("--case-errors", action="store_true", help="List subgroup failures for one validation directory")
    mode.add_argument("--tumor-confusion", nargs="*", metavar="CASE",
                      help="Score specified validation masks (default: five historical failure cases)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel cases for --tumor-confusion")
    parser.add_argument("--output", type=Path, help="Write JSON to this file (default: stdout)")
    args = parser.parse_args()
    sizes = {x["case_id"]: x["radiographic_size"] for x in
             json.loads((args.data_root / "kits23/dataset/kits23.json").read_text())}
    split = args.data_root / "nnUNet_preprocessed/Dataset220_KiTS2023/splits_final.json"
    expected = set(json.loads(split.read_text())[0]["val"])
    if len(expected) != 98:
        raise ValueError("Expected 98 fold-0 cases")
    if args.tumor_confusion is not None:
        directory = (args.summaries or args.data_root / "nnUNet_results" / FOLD / "validation").resolve()
        reference = args.data_root / "nnUNet_raw" / FOLD.parts[0] / "labelsTr"
        cases = args.tumor_confusion or ["case_00180", "case_00424", "case_00463", "case_00563", "case_00484"]
        write_summary(tumor_confusion(directory, reference, cases, expected, args.workers), args.output)
        return
    args.summaries = args.summaries or Path(__file__).with_name("score-audit")
    if args.baseline_summary:
        write_summary(controlled_errors(args.baseline_summary, args.data_root, sizes, expected), args.output)
        return
    if args.case_errors:
        _, errors = case_errors(args.summaries, expected, sizes)
        write_summary(errors, args.output)
        return
    labels = by_case(args.summaries / "summary_labels.json")
    regions = by_case(args.summaries / "summary_regions.json")
    if expected != labels.keys() or labels.keys() != regions.keys():
        raise ValueError("The label and region records must cover fold 0")

    tumor_groups = {"le_4_cm": [], "over_4_to_7_cm": [], "over_7_cm": [], "missing": []}
    cyst_scores = []
    for case, metrics in labels.items():
        size = sizes[case]
        if size is None:
            group = "missing"
        elif size <= 4:
            group = "le_4_cm"
        elif size <= 7:
            group = "over_4_to_7_cm"
        else:
            group = "over_7_cm"
        tumor_groups[group].append(metrics["2"]["Dice"])
        cyst = metrics["3"]
        union = regions[case]["(1, 2, 3)"]["n_pred"]
        positive = cyst["n_ref"] > 0
        raw = cyst["Dice"] if positive or cyst["n_pred"] else None
        small = 0 < cyst["n_pred"] <= 0.001 * union
        filtered = (0.0 if positive else None) if small else raw
        cyst_scores.append((positive, raw, filtered))

    write_summary({
        "tumor": {group: {"n": len(scores), "mean_dice": mean(scores) if scores else None,
                          "below_0.5": sum(v < 0.5 for v in scores)} for group, scores in tumor_groups.items()},
        "cyst": {name: {"n_scored": sum(row[i] is not None for row in cyst_scores),
                        "mean_dice": mean(row[i] for row in cyst_scores if row[i] is not None),
                        "positive_mean": mean(row[i] for row in cyst_scores if row[0]),
                        "negative_false_positive": sum(not row[0] and row[i] is not None for row in cyst_scores),
                        "positive_zero_overlap": sum(row[0] and row[i] == 0 for row in cyst_scores)}
                 for i, name in [(1, "raw"), (2, "suppress_at_0.1_percent")]},
    }, args.output)


if __name__ == "__main__":
    main()
