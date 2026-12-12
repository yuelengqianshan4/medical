"""Summarize the registered full-training arms of one hypothesis on the 98 paired fold-0 cases."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from experiments.baseline_summary import REGIONS, SEEDS, write_summary
from experiments.compare_loop import case_surface_scores, checkpoint_trainer, comparison, read_errors, validation_subgroups
from experiments.loop_budget import h1_stop_record
from experiments.paired_dice import REF, SPLIT, read_scores
from experiments.score_loop import FOLD_DATA, PROVENANCE, check_training
from experiments.validation_subgroups import by_case


TRAINERS = {
    "H1": {"candidate": "COLIPRILoopTrainer", "compute_matched_untied": "COLIPRIUntiedTrainer",
           "parameter_matched_shallow": "COLIPRIShallowTrainer"},
    "H2": {"candidate": "COLIPRIGatedTrainer", "compute_matched_untied": "COLIPRIGatedUntiedTrainer"},
    "Middle": {"candidate": "COLIPRIMiddleTrainer", "compute_matched_untied": "COLIPRIMiddleUntiedTrainer",
               "parameter_matched_shallow": "COLIPRIMiddleShallowTrainer"},
    "Half": {"candidate": "COLIPRIHalfTrainer", "compute_matched_untied": "COLIPRIHalfUntiedTrainer",
             "parameter_matched_shallow": "COLIPRIHalfShallowTrainer"},
}
TUMOR_TOLERANCE_MM = 1.1498198361434828
SURFACE_REGIONS = ("kidney_and_mass", "mass", "tumor")
METRICS = ("primary_dice_percent", *(f"dice_{name}_percent" for name in REGIONS),
           "target_tumor_to_kidney_gap_pp", "reverse_kidney_to_tumor_gap_pp", "mean_nsd_percent",
           *(f"nsd_{name}_percent" for name in SURFACE_REGIONS))


def frozen_reports():
    frozen = json.loads((PROVENANCE / "freeze.json").read_text())
    rows = frozen["train_only_seeds"]
    if frozen["status"] != "stage1_baseline_frozen" or sorted(r["seed"] for r in rows) != list(SEEDS):
        raise ValueError("Expected the frozen seed-17/29/43 baseline")
    reports = {}
    for row in rows:
        record, = (e for e in row["evidence"] if Path(e["path"]).name == "fold0_report.json")
        path = Path(record["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Frozen report has changed: {path}")
        reports[row["seed"]] = path
    return reports


def measurements(path, boundary, seed, trainer, cases, reference):
    run = json.loads(path.read_text())
    fold = Path(run["training"]["checkpoint"]).parent
    config = run["configuration"]
    if (Path(run["results_dir"]).parent.name != f"baseline-s{seed}" or config["training_cases"] != 391
            or config["validation_cases"] != 98 or config["plan"]["batch_size"] != 2
            or str(config["trainer"]["is_ddp"]).lower() != "false"
            or Path(config["preprocessed_dataset_dir"]).resolve() != FOLD_DATA / "Dataset220_KiTS2023"):
        raise ValueError(f"Seed directory or controlled fold-0 configuration differs: {path}")
    check_training(run, trainer, seed, 150, fold)
    return scored_endpoints(path, boundary, trainer, cases, reference)


def scored_endpoints(path, boundary, trainer, cases, reference):
    metadata, dice = read_scores(path, cases, reference)
    if checkpoint_trainer(metadata["checkpoint"]) != trainer:
        raise ValueError(f"Final checkpoint belongs to another trainer: {path}")
    gaps, _, nsd, bounds = read_errors(path, boundary, cases)
    if bounds != [TUMOR_TOLERANCE_MM, 5.0, None] or set(nsd) != set(SURFACE_REGIONS):
        raise ValueError(f"Unexpected distance band or NSD regions: {path}")
    values = {"primary_dice_percent": float(100 * dice[:, -1].mean()),
              **{f"dice_{name}_percent": float(100 * dice[:, i].mean()) for i, name in enumerate(REGIONS)},
              "target_tumor_to_kidney_gap_pp": float(gaps[:, 0].mean()),
              "reverse_kidney_to_tumor_gap_pp": float(gaps[:, 1].mean()),
              "mean_nsd_percent": 100 * mean(nsd.values()),
              **{f"nsd_{name}_percent": 100 * value for name, value in nsd.items()}}
    if not all(math.isfinite(v) and 0 <= v <= 100 for v in values.values()):
        raise ValueError(f"Out-of-range endpoints: {path}")
    surface = case_surface_scores(metadata["checkpoint"], cases, nsd)
    case_metrics = np.column_stack((100 * dice[:, -1], 100 * dice[:, :3], gaps[:, :2],
                                    100 * surface[:, -1], 100 * surface[:, :3]))
    if not np.allclose(case_metrics.mean(axis=0), [values[name] for name in METRICS], rtol=0, atol=1e-10):
        raise ValueError(f"Case-level endpoints differ from the reported means: {path}")
    record = {**metadata, "boundary": str(boundary), "metrics": values,
              "validation_subgroups": validation_subgroups(path, cases)}
    return record, dict(zip(cases, case_metrics, strict=True))


def three_seed_mean(by_seed):
    if set(by_seed) != set(SEEDS):
        return None
    return {key: mean(by_seed[s][key] for s in SEEDS) for key in by_seed[SEEDS[0]]}


def case_cluster_intervals(candidate, reference, seeds, cases):
    # Preserve case pairing through both reductions, even if the source dictionaries have different row orders.
    if len(cases) != 98 or set(candidate) != set(seeds) or set(reference) != set(seeds):
        raise ValueError("Expected all 98 cases and the exact paired seeds")
    paired_cases = []
    for seed in seeds:
        a, b = candidate[seed], reference[seed]
        if set(cases) != a.keys() or a.keys() != b.keys() or len(a) != 98:
            raise ValueError(f"Different paired case IDs at seed {seed}")
        paired_cases.append([a[case] - b[case] for case in cases])
    fixed_seed_means = np.mean(paired_cases, axis=0)
    draws = np.random.default_rng(12345).integers(len(cases), size=(10_000, len(cases)))
    lo, hi = np.percentile(fixed_seed_means[draws].mean(axis=1), [2.5, 97.5], axis=0, method="linear")
    return {key: [low, high] for key, low, high in zip(METRICS, lo.tolist(), hi.tolist(), strict=True)}


def contrasts(candidate, reference, candidate_cases, reference_cases, cases):
    by_seed = {}
    for seed in SEEDS:
        if seed in candidate and seed in reference:
            a, b = candidate[seed]["metrics"], reference[seed]["metrics"]
            by_seed[seed] = {key: a[key] - b[key] for key in a}
    intervals = (case_cluster_intervals(candidate_cases, reference_cases, SEEDS, cases)
                 if set(by_seed) == set(SEEDS) else None)
    return {"by_seed_pp": by_seed, "three_seed_mean_pp": three_seed_mean(by_seed),
            "three_seed_paired_case_95_intervals_pp": intervals,
            "primary_improved_seeds": [s for s in by_seed if by_seed[s]["primary_dice_percent"] > 0]}


def selected_h1_model(arms, quality, protocol="loop_protocol.md"):
    arm = "candidate" if quality else "frozen_baseline"
    selected = arms[arm]
    representative = selected["by_seed"][17]
    checkpoint = Path(representative["checkpoint"])
    report = Path(representative["report"])
    run = json.loads(report.read_bytes())
    dataset = run["dataset"]
    results_dir = Path(run["results_dir"])
    model = results_dir / dataset / f"{selected['trainer']}__COLIPRIPlans__3d_fullres"
    plans, labels = model / "plans.json", model / "dataset.json"
    if (int(representative["seed"]) != 17 or results_dir.parent.name != "baseline-s17"
            or checkpoint != model / "fold_0/checkpoint_final.safetensors" or not checkpoint.is_file()):
        raise ValueError(f"Expected the seed-17 fold-0 final for {selected['trainer']}: {checkpoint}")
    for actual, frozen_name in ((plans, "COLIPRIPlans.json"), (labels, "dataset.json")):
        if json.loads(actual.read_bytes()) != json.loads((FOLD_DATA / dataset / frozen_name).read_bytes()):
            raise ValueError(f"Inference configuration differs from the fold-0 data: {actual}")
    return {"arm": arm, "trainer": selected["trainer"], "quality_gate_vs_frozen_passed": quality,
            "seed": 17, "fold": 0, "completed_epochs": run["training"]["completed_epochs"],
            "checkpoint": str(checkpoint), "model_folder": str(model), "plans": str(plans), "dataset": str(labels),
            "representative_report": str(report), "baseline_freeze": str(PROVENANCE / "freeze.json"),
            "paired_validation_reports": {key: {seed: arms[key]["by_seed"][seed]["report"] for seed in SEEDS}
                                          for key in ("candidate", "frozen_baseline")},
            "selection_protocol": str(Path(__file__).with_name(protocol)),
            "raw_ct_inference_instructions": str(Path(__file__).resolve().parents[1] / "research_sources.md")}


def half_parameter_comparison(arms):
    source = Path(__file__).parent / "loop-audit/training_cost.json"
    costs = json.loads(source.read_bytes())["models"]
    baseline = costs["COLIPRIPilotBaseline"]["parameters"]
    counts = {arm: costs[trainer.removesuffix("Trainer") + "PilotTrainer"]["total_parameters"]
              for arm, trainer in TRAINERS["Half"].items()}
    gate = {"baseline_parameters": baseline, "maximum_fraction": 0.5, "total_parameters": counts,
            "candidate_fraction": counts["candidate"] / baseline,
            "candidate_passed": counts["candidate"] * 2 <= baseline, "source": str(source)}
    eligible = {arm: arms[arm]["by_seed"] for arm, count in counts.items()
                if count * 2 <= baseline and arms[arm]["by_seed"]}
    if not eligible:
        return gate, None
    common = sorted(set.intersection(*(set(runs) for runs in eligible.values())))
    if not common:
        return gate, None
    def primary(runs):
        return mean(runs[s]["metrics"]["primary_dice_percent"] for s in common)
    scores = {arm: primary(runs) for arm, runs in eligible.items()}
    highest = max(scores.values())
    frozen = primary(arms["frozen_baseline"]["by_seed"])
    return gate, {"seeds": common, "all_three_seeds": set(common) == set(SEEDS),
                  "measured_compressed_means_percent": scores,
                  "highest_arms": [arm for arm, value in scores.items() if value == highest],
                  "highest_mean_percent": highest, "frozen_mean_on_same_seeds_percent": frozen,
                  "highest_minus_frozen_pp": highest - frozen,
                  "representative_seed17_checkpoints": {arm: runs[17]["checkpoint"] for arm, runs in eligible.items()
                                                        if 17 in runs}}


def summarize(hypothesis, loop_root):
    cases = sorted(json.loads(SPLIT.read_text())[0]["val"])
    reference = by_case(REF)
    if len(cases) != 98 or set(cases) != reference.keys():
        raise ValueError("Expected 98 fixed fold-0 cases and reference counts")
    frozen = frozen_reports()
    arms, case_metrics = {}, {}
    for arm, trainer in {"frozen_baseline": "COLIPRIPrimusTrainer", **TRAINERS[hypothesis]}.items():
        runs, missing = {}, {}
        case_metrics[arm] = {}
        for seed in SEEDS:
            if arm == "frozen_baseline":
                report = frozen[seed]
                seed_dir = report.parent.parent
                boundary = (seed_dir if seed == 43 else seed_dir.parent) / "tumor_boundary_gap.json"
            else:
                models = loop_root / f"baseline-s{seed}/nnUNet_results/Dataset220_KiTS2023"
                fold = models / f"{trainer}__COLIPRIPlans__3d_fullres/fold_0"
                report, boundary = fold / "fold0_report.json", fold / "tumor_boundary_gap.json"
            if report.is_file():
                runs[seed], case_metrics[arm][seed] = measurements(report, boundary, seed, trainer, cases, reference)
            else:
                missing[seed] = str(report)
        primary = [row["metrics"]["primary_dice_percent"] for row in runs.values()]
        spread = None if missing else {"sample_sd_pp": stdev(primary), "range_pp": max(primary) - min(primary)}
        arms[arm] = {"trainer": trainer, "by_seed": runs, "missing_reports": missing,
                     "three_seed_mean": three_seed_mean({s: row["metrics"] for s, row in runs.items()}),
                     "three_seed_primary_spread": spread}
    paired = {arm: contrasts(arms["candidate"]["by_seed"], rows["by_seed"], case_metrics["candidate"], case_metrics[arm], cases)
              for arm, rows in arms.items() if arm != "candidate"}
    baseline = paired["frozen_baseline"]
    quality = None
    if (gains := baseline["three_seed_mean_pp"]) is not None:
        quality = (gains["primary_dice_percent"] >= 0.5 and len(baseline["primary_improved_seeds"]) >= 2
                   and gains["target_tumor_to_kidney_gap_pp"] < 0)
    effect = paired["compute_matched_untied"]["three_seed_mean_pp"]
    direction = None if effect is None else (effect["primary_dice_percent"] > 0
                                              and effect["target_tumor_to_kidney_gap_pp"] < 0)
    complete = all(not a["missing_reports"] for a in arms.values())
    if not complete:
        attribution = "incomplete"
    elif not quality:
        attribution = "quality_gate_failed"
    elif direction:
        attribution = "both_observed_means_favor_shared_over_untied"
    else:
        attribution = "sharing_advantage_unresolved_against_equal_compute"
    result = {"hypothesis": hypothesis, "status": "complete" if complete else "incomplete",
            "scope": "registered three-seed full-training arms", "seeds": SEEDS, "cases_per_seed": len(cases),
            "aggregation": "98 cases equally weighted per seed; three seeds equally weighted. "
                           "Tumor Dice gap endpoints use the (1.1498198361434828,5] mm band. "
                           "All paired differences are candidate minus the named reference in percentage points.",
            "case_bootstrap": {"unit": "fold-0 validation case", "replicates": 10_000, "rng": "PCG64", "seed": 12345,
                               "percentiles": [2.5, 97.5], "method": "linear",
                               "scope": "Within each case, average the paired differences over fixed training seeds "
                                        "17/29/43. Resample 98 cases with replacement, sharing draws across metrics "
                                        "and contrasts. Intervals describe case sampling conditional on these trained models."},
            "arms": arms, "candidate_minus_reference": paired,
            "quality_gate_vs_frozen": {"mean_gain_required_pp": 0.5, "improving_seeds_required": 2,
                                       "requires_mean_target_gap_decrease": True, "passed": quality},
            "compute_matched_attribution": {
                "status": attribution,
                "higher_mean_primary_and_lower_mean_target_than_untied": direction,
                "scope": "The two observed mean differences test the direction of the effect against equally "
                         "many independently trained block calls. Equivalence and statistical significance "
                         "would require separate tests."},
            "additional_comparison": ("At equal parameter count, the shallow arm uses 14 encoder calls and the "
                                      "original DropPath probabilities of its retained blocks. The shared arm "
                                      "uses 16 calls with DropPath scheduled by logical depth. This contrast "
                                      "includes both the extra calls and their training regularization."
                                      if hypothesis == "H1" else
                                      "The registered same-checkpoint 16-call inference ablation at seed 17 is a separate endpoint.")}
    if hypothesis == "H1" and not complete and h1_stop_record(loop_root) is not None:
        result["status"] = "stopped"
    if hypothesis in ("H1", "Middle", "Half"):
        protocol = {"H1": "loop_protocol.md", "Middle": "middle_protocol.md", "Half": "half_protocol.md"}[hypothesis]
        promote = quality
        if hypothesis == "Middle":
            result["additional_comparison"] = ("The parameter-matched shallow arm executes calls A,B once with "
                                               "the same first-pass DropPath as the shared middle arm.")
            middle = arms["candidate"]["by_seed"].get(17)
            if middle:
                report = Path(middle["report"])
                archived = report.parents[2] / "COLIPRILoopTrainer__COLIPRIPlans__3d_fullres/fold_0/fold0_report.json"
                if archived.is_file():
                    result["middle_minus_archived_tail_full_s17"] = comparison(
                        report, archived, report.with_name("tumor_boundary_gap.json"),
                        archived.with_name("tumor_boundary_gap.json"), explain_tumor_case="case_00417")
                    if 17 in arms["compute_matched_untied"]["by_seed"]:
                        from experiments.middle_position import analyze
                        result["sharing_by_location_full_s17"] = analyze(loop_root)
        if hypothesis == "Half":
            gate, compressed = half_parameter_comparison(arms)
            result["whole_model_parameter_gate"] = gate
            result["highest_observed_compressed"] = compressed
            result["additional_comparison"] = ("The seven-block shallow arm uses one pass through the same "
                                               "three middle cores, with the shared arm's first-pass DropPath.")
            promote = quality and gate["candidate_passed"]
        result["selected_model"] = selected_h1_model(arms, promote, protocol) if complete else None
        if complete and hypothesis == "Half":
            result["selected_model"]["quality_gate_vs_frozen_passed"] = quality
            result["selected_model"]["candidate_parameter_gate_passed"] = gate["candidate_passed"]
        result["highest_observed_three_seed_primary"] = None
        if complete:
            means = {key: arm["three_seed_mean"]["primary_dice_percent"] for key, arm in arms.items()}
            highest = max(means.values())
            result["highest_observed_three_seed_primary"] = {
                "arms": [key for key, value in means.items() if value == highest], "mean_dice_percent": highest}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hypothesis", choices=TRAINERS)
    parser.add_argument("--loop-root", type=Path,
                        default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")) / "loop")
    parser.add_argument("--output", type=Path, help="Write JSON to this file (default: stdout)")
    args = parser.parse_args()
    write_summary(summarize(args.hypothesis, args.loop_root.resolve()), args.output)
