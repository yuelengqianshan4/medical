"""Compare the seed-17 effect of sharing weights in the middle and at the tail of Primus."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from experiments.baseline_summary import write_summary
from experiments.dispatch_loop import fold_dir
from experiments.paired_dice import REF, SPLIT
from experiments.summarize_loop import METRICS, TRAINERS, case_cluster_intervals, measurements
from experiments.validation_subgroups import by_case


ENDPOINTS = ("primary_dice_percent", "target_tumor_to_kidney_gap_pp", "reverse_kidney_to_tumor_gap_pp",
             "dice_tumor_percent", "nsd_tumor_percent")


def paired_effects(cases, middle_shared, middle_untied, tail_shared, tail_untied):
    arms = (middle_shared, middle_untied, tail_shared, tail_untied)
    if len(cases) != 98 or len(set(cases)) != 98 or any(set(cases) != arm.keys() for arm in arms):
        raise ValueError("Expected the same 98 distinct validation cases in all four arms")
    middle = {case: middle_shared[case] - middle_untied[case] for case in cases}
    tail = {case: tail_shared[case] - tail_untied[case] for case in cases}
    intervals = case_cluster_intervals({17: middle}, {17: tail}, [17], cases)
    mean_middle, mean_tail = (np.mean(list(effect.values()), axis=0) for effect in (middle, tail))
    shared_location = np.mean([middle_shared[c] - tail_shared[c] for c in cases], axis=0)
    untied_location = np.mean([middle_untied[c] - tail_untied[c] for c in cases], axis=0)
    metrics = {}
    for endpoint in ENDPOINTS:
        i = METRICS.index(endpoint)
        metrics[endpoint] = {
            "middle_shared_minus_untied_pp": float(mean_middle[i]),
            "tail_shared_minus_untied_pp": float(mean_tail[i]),
            "shared_middle_minus_tail_pp": float(shared_location[i]),
            "untied_middle_minus_tail_pp": float(untied_location[i]),
            "difference_of_differences_pp": float(mean_middle[i] - mean_tail[i]),
            "difference_of_differences_paired_case_95_interval_pp": intervals[endpoint],
        }
    return metrics


def analyze(loop_root):
    cases = sorted(json.loads(SPLIT.read_bytes())[0]["val"])
    reference = by_case(REF)
    if set(cases) != reference.keys():
        raise ValueError("Official reference case IDs differ from the fold-0 split")
    paths, rows = {}, {}
    for location, hypothesis in (("middle", "Middle"), ("tail", "H1")):
        for sharing, arm in (("shared", "candidate"), ("untied", "compute_matched_untied")):
            trainer = TRAINERS[hypothesis][arm]
            fold = fold_dir(loop_root, trainer)
            report = fold / "fold0_report.json"
            role = f"{location}_{sharing}"
            record, rows[role] = measurements(report, fold / "tumor_boundary_gap.json", 17, trainer, cases, reference)
            paths[role] = record["report"]
    return {
        "seed": 17, "epochs_per_arm": 150, "paired_cases": len(cases), "reports": paths,
        "direction": "(middle shared - middle untied) - (tail shared - tail untied). Higher favors middle "
                     "for Dice and NSD, lower favors middle for the two error gaps.",
        "interval": "Pointwise paired case percentile interval, 10000 draws, NumPy PCG64 seed 12345, "
                    "conditional on these four seed-17 models.",
        "metrics": paired_effects(cases, **rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loop-root", type=Path,
                        default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")) / "loop")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    write_summary(analyze(args.loop_root.resolve()), args.output)
