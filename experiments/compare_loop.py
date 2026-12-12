"""Compare a Loop arm to a matched fold-0 reference using the registered errors."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from safetensors import safe_open

from experiments.baseline_summary import write_summary
from experiments.paired_dice import compare
from experiments.validation_subgroups import case_errors


def checkpoint_trainer(path):
    with safe_open(path, framework="np", device="cpu") as weights:
        return json.loads(weights.metadata()["trainer_name"])


def read_audited_errors(report_path, audit_path, ids):
    report = json.loads(report_path.read_text())
    expected_masks = Path(report["evaluation"]["file"]).resolve().parent
    audit = json.loads(audit_path.read_text())
    for entry in audit["runs"]:
        gap = json.loads(Path(entry["gap_audit"]).read_text())
        if Path(gap["predictions"]).resolve() == expected_masks:
            break
    else:
        raise ValueError(f"No boundary audit for {expected_masks} in {audit_path}")
    if set(entry["cases"]) != set(ids):
        raise ValueError(f"Boundary audit has different case IDs in {audit_path}")

    scores = []
    zero = []
    for case in ids:
        row = entry["cases"][case]
        gap_case = gap["cases"][case]
        denominator = 2 * gap_case["tp"] + sum(gap_case["error_voxels"].values())
        if row["dice_denominator"] != denominator or denominator <= 0:
            raise ValueError(f"Inconsistent tumor Dice denominator for {case}")
        fn = row["error_voxels"]["tumor_to_kidney_parenchyma"][1]
        fp = row["error_voxels"]["kidney_parenchyma_to_tumor"][1]
        overlapping = row["tumor_to_kidney_by_ref_component_voxels"]["positive_tumor_overlap"][1]
        scores.append([100 * n / denominator for n in (fn, fp, overlapping)])
        if gap_case["tp"] == 0:
            zero.append(case)
    surface = json.loads((expected_masks.parent / "surface-dice/summary.json").read_text())
    if Path(surface["predictions"]).resolve() != expected_masks or surface["max_case_region_volume_dice_difference"] > 1e-12:
        raise ValueError(f"Official score disagrees for {expected_masks}")
    boundary = (np.array(scores), zero, surface["surface_dice"], audit["bin_upper_bounds_mm"])
    return boundary, {"path": entry["gap_audit"], "cases": gap["cases"]}


def read_errors(report_path, audit_path, ids):
    boundary, _ = read_audited_errors(report_path, audit_path, ids)
    return boundary


def tumor_gap_decomposition(paired, candidate, reference, focus_case):
    ids = list(paired["case_differences_pp"])
    if focus_case not in ids:
        raise ValueError(f"Case {focus_case} is absent from the paired validation split")
    sources = ("tumor_to_background", "background_to_tumor",
               "tumor_to_kidney_parenchyma", "kidney_parenchyma_to_tumor",
               "tumor_to_cyst", "cyst_to_tumor")

    def gap_matrix(audit):
        rows = audit["cases"]
        if set(rows) != set(ids):
            raise ValueError(f"Native tumor gap audit has different case IDs: {audit['path']}")
        return np.array([[rows[c]["dice_gap_points"][source] for source in sources] for c in ids])

    contributions = gap_matrix(reference) - gap_matrix(candidate)
    official = np.array([paired["case_differences_pp"][c]["tumor"] for c in ids])
    residual = np.abs(contributions.sum(axis=1) - official)
    if not np.all(residual < 1e-10) or not np.isclose(contributions.mean(axis=0).sum(),
            paired["dice"]["tumor"]["difference_pp"], rtol=0, atol=1e-10):
        raise ValueError("Six native error contributions disagree with the paired tumor Dice")

    def summarize(mask):
        return {"cases": int(mask.sum()), "tumor_dice_difference_pp": float(official[mask].mean()),
                "contributions_pp": dict(zip(sources, contributions[mask].mean(axis=0).tolist()))}

    focus = np.array([c == focus_case for c in ids])
    return {
        "definition": "Reference minus candidate native error gap per source, in percentage points. "
                      "Positive values favor the candidate. Each included case has equal weight.",
        "candidate_audit": candidate["path"], "reference_audit": reference["path"],
        "focus_case": focus_case, "max_case_reconstruction_error_pp": float(residual.max()),
        "all_cases": summarize(np.ones(len(ids), dtype=bool)),
        "focus_only": summarize(focus), "other_cases": summarize(~focus),
        "focus_contribution_to_full_fold_pp": float(official[focus].item() / len(ids)),
    }


def case_surface_scores(checkpoint, ids, summary):
    names = ("kidney_and_mass", "mass", "tumor")
    path = Path(checkpoint).parent / "surface-dice/cases.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["case"]: row for row in rows}
    if len(rows) != len(ids) or set(by_id) != set(ids):
        raise ValueError(f"Official surface scores have different case IDs: {path}")
    scores = np.array([[float(by_id[case][f"{name}_surface_dice"]) for name in names] for case in ids])
    if not np.allclose(scores.mean(axis=0), [summary[k] for k in names], rtol=0, atol=1e-12):
        raise ValueError(f"Per-case surface scores differ from the official means: {path}")
    return np.column_stack((scores, scores.mean(axis=1)))


def validation_subgroups(report_path, ids):
    report = json.loads(report_path.read_text())
    masks = Path(report["evaluation"]["file"]).resolve().parent
    surface = json.loads((masks.parent / "surface-dice/summary.json").read_text())
    metadata = Path(surface["reference"]) / "kits23.json"
    sizes = {r["case_id"]: r["radiographic_size"] for r in json.loads(metadata.read_text())}
    cases, errors = case_errors(masks, set(ids), sizes, masks)
    groups = {"le_4_cm": [], "over_4_to_7_cm": [], "over_7_cm": [], "missing": []}
    for case in ids:
        size = sizes[case]
        if size is None:
            group = "missing"
        elif size <= 4:
            group = "le_4_cm"
        elif size <= 7:
            group = "over_4_to_7_cm"
        else:
            group = "over_7_cm"
        groups[group].append(cases[case]["tumor_dice"])
    negatives = [r["cyst_fp"] for r in cases.values() if not r["cyst_ref"]]
    return {
        "diameter_metadata": str(metadata),
        "tumor_by_diameter": {group: {"cases": len(vals), "mean_dice_percent": 100 * mean(vals) if vals else None}
                              for group, vals in groups.items()},
        "exclusive_label_dice_percent": {k: 100 * v for k, v in report["evaluation"]["dice"]["labels"]["dice"].items()},
        "cyst_positive_cases": errors["cyst_positive_n"], "cyst_negative_cases": errors["cyst_negative_n"],
        "cyst_positive_dice_percent": errors["metrics"]["cyst_positive_mean_percent"],
        "cyst_negative_cases_with_fp": errors["metrics"]["cyst_negative_fp_cases"],
        "cyst_negative_fp_voxels": sum(negatives), "cyst_negative_median_fp_voxels_per_case": median(negatives),
    }


def comparison(candidate, reference, candidate_boundary, reference_boundary, *, explain_tumor_case=None):
    paired = compare(candidate, reference)
    if int(paired["first"]["seed"]) != int(paired["second"]["seed"]):
        raise ValueError("A paired arm comparison requires the same seed")
    ids = sorted(paired["case_differences_pp"])
    (a, missed_a, surface_a, bounds_a), gaps_a = read_audited_errors(candidate, candidate_boundary, ids)
    (b, missed_b, surface_b, bounds_b), gaps_b = read_audited_errors(reference, reference_boundary, ids)
    if bounds_a != bounds_b:
        raise ValueError("Boundary audits use different distance bins")
    diff = a - b
    draws = np.random.default_rng(12345).integers(len(ids), size=(10_000, len(ids)))
    low, high = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5], axis=0)
    endpoints = {
        name: {"candidate_pp": float(a[:, i].mean()), "reference_pp": float(b[:, i].mean()),
               "difference_pp": float(diff[:, i].mean()), "paired_95_interval_pp": [low[i], high[i]]}
        for i, name in enumerate(("tumor_to_kidney", "kidney_to_tumor", "tumor_to_kidney_partial_overlap"))
    }
    surface_diff = 100 * (case_surface_scores(paired["first"]["checkpoint"], ids, surface_a)
                          - case_surface_scores(paired["second"]["checkpoint"], ids, surface_b))
    surface_ci = np.percentile(surface_diff[draws].mean(axis=1), [2.5, 97.5], axis=0)
    primary = paired["dice"]["mean_foreground"]["difference_pp"]
    paired.update({
        "boundary_bin_upper_bounds_mm": bounds_a, "middle_band_case_weighted_gaps": endpoints,
        "primary_improved": bool(primary > 0),
        "registered_tumor_to_kidney_gap_improved": endpoints["tumor_to_kidney"]["difference_pp"] < 0,
        "zero_overlap_tumors": {"candidate": missed_a, "reference": missed_b},
        "surface_dice_difference_pp": {k: 100 * (surface_a[k] - surface_b[k]) for k in surface_a},
        "surface_mean_difference_pp": 100 * (mean(surface_a.values()) - mean(surface_b.values())),
        "surface_paired_95_intervals_pp": dict(zip(("kidney_and_mass", "mass", "tumor", "mean"), surface_ci.T.tolist())),
        "validation_subgroups": {"candidate": validation_subgroups(candidate, ids),
                                 "reference": validation_subgroups(reference, ids)},
    })
    if explain_tumor_case is not None:
        paired["tumor_gap_decomposition"] = tumor_gap_decomposition(paired, gaps_a, gaps_b, explain_tumor_case)
    if (int(paired["first"]["seed"]) == 17
            and checkpoint_trainer(paired["first"]["checkpoint"]) == "COLIPRILoopPilotTrainer"
            and checkpoint_trainer(paired["second"]["checkpoint"]) == "COLIPRIPilotBaseline"):
        signals = (paired["primary_improved"], paired["registered_tumor_to_kidney_gap_improved"])
        paired["registered_pilot_decision"] = {
            "protocol": "experiments/loop_protocol.md",
            "next_action": {
                (True, True): "full_compute_and_parameter_matched_controls",
                (True, False): "same_initialization_untied_pilot",
                (False, True): "parameter_matched_shallow_pilot",
                (False, False): "stop_H1",
            }[signals],
        }
    return paired


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--candidate-boundary", type=Path, required=True)
    parser.add_argument("--reference-boundary", type=Path, required=True)
    parser.add_argument("--explain-tumor-case", metavar="CASE",
                        help="Decompose tumor Dice differences for all cases, CASE, and the remaining cases")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    write_summary(comparison(args.candidate, args.reference, args.candidate_boundary, args.reference_boundary,
                             explain_tumor_case=args.explain_tumor_case),
                  args.output)
