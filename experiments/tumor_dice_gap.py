"""Decompose the case-averaged tumor Dice deficit by the two labels in each error."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean

from validation_subgroups import FOLD, by_case, tumor_confusion, write_summary


def analyze(validation, data_root, workers=1):
    split = data_root / "nnUNet_preprocessed" / FOLD.parts[0] / "splits_final.json"
    case_ids = sorted(json.loads(split.read_text())[0]["val"])
    if len(case_ids) != 98 or len(set(case_ids)) != 98:
        raise ValueError("Expected the 98 distinct validation cases of fold 0")
    sizes = {v["case_id"]: v["radiographic_size"] for v in
             json.loads((data_root / "kits23/dataset/kits23.json").read_text())}
    reference = data_root / "nnUNet_raw" / FOLD.parts[0] / "labelsTr"
    labels = by_case(validation / "summary_labels.json", validation)
    confusion = tumor_confusion(validation, reference, case_ids, set(case_ids), workers)
    cases = {}
    for case, info in confusion["cases"].items():
        matrix = info["confusion_rows_reference_columns_prediction"]
        counts = {}
        for index, other in ((0, "background"), (1, "kidney_parenchyma"), (3, "cyst")):
            counts[f"tumor_to_{other}"] = matrix[2][index]
            counts[f"{other}_to_tumor"] = matrix[index][2]
        tp = matrix[2][2]
        denominator = 2 * tp + sum(counts.values())
        contributions = {name: 100 * n / denominator for name, n in counts.items()}
        dice = 100 * labels[case]["2"]["Dice"]
        if not math.isclose(100 - dice, sum(contributions.values()), abs_tol=1e-9):
            raise ValueError(f"Tumor error parts disagree with Dice in {case}")
        cases[case] = {"diameter_cm": sizes[case], "tumor_dice_percent": dice, "tp": tp,
                       "error_voxels": counts, "dice_gap_points": contributions}

    groups = {}
    strata = {"all": list(cases.values()),
              "diameter_le_4_cm": [c for c in cases.values() if c["diameter_cm"] is not None and c["diameter_cm"] <= 4]}
    for name, members in strata.items():
        parts = {k: mean(c["dice_gap_points"][k] for c in members) for k in members[0]["dice_gap_points"]}
        groups[name] = {"n": len(members), "mean_tumor_dice_percent": mean(c["tumor_dice_percent"] for c in members),
                        "dice_gap_points": parts,
                        "false_negative_points": sum(v for k, v in parts.items() if k.startswith("tumor_to_")),
                        "false_positive_points": sum(v for k, v in parts.items() if k.endswith("_to_tumor"))}
    return {"predictions": str(validation), "split": str(split), "reference": str(reference),
            "definition": "Each reference-to-prediction error count is divided by 2*TP+FP+FN for the same case. "
                          "Percentages are then averaged with equal weight for each case.",
            "groups": groups, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path, help="Fold validation directory with native-grid masks and summaries")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="Number of cases to score in parallel")
    args = parser.parse_args()
    write_summary(analyze(args.validation.resolve(), args.data_root.resolve(), args.workers), args.output)
