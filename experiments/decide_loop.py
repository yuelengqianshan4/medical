"""Apply the registered seed-17 pilot decisions to native fold reports as they become available."""
import argparse
import json
import os
from pathlib import Path

from experiments.baseline_summary import write_summary
from experiments.compare_loop import checkpoint_trainer, comparison
from experiments.dispatch_loop import BASELINE, SHARED, WAVES, fold_dir
from experiments.score_loop import gate_parameter


GATED = "COLIPRIGatedPilotTrainer"
GATED_CONTROL = "COLIPRIGatedUntiedPilotTrainer"


def pilot(root, trainer):
    path = fold_dir(root, trainer) / "fold0_report.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_bytes())
    train = report["training"]
    if (checkpoint_trainer(train["checkpoint"]) != trainer or train["completed_epochs"] != 15
            or train["training_iterations"] != 3750 or int(report["configuration"]["trainer"]["training_seed"]) != 17):
        raise ValueError(f"Expected the 15-epoch seed-17 final checkpoint for {trainer}")
    return path


def decide(root):
    result = {"seed": 17, "protocols": ["experiments/loop_protocol.md", "experiments/gated-pass/training_protocol.md"],
              "comparisons": {}}

    def compare(name, first, second):
        pair = comparison(first, second, first.with_name("tumor_boundary_gap.json"),
                          second.with_name("tumor_boundary_gap.json"))
        result["comparisons"][name] = pair
        return pair

    def better(pair):
        return pair["primary_improved"] and pair["registered_tumor_to_kidney_gap_improved"]

    baseline, shared = pilot(root, BASELINE), pilot(root, SHARED)
    if baseline is None or shared is None:
        return {**result, "next": "await_original_pair", "missing": [
            name for name, path in ((BASELINE, baseline), (SHARED, shared)) if path is None]}
    original = compare("H1_minus_original", shared, baseline)
    action = original["registered_pilot_decision"]["next_action"]
    if action == "full_compute_and_parameter_matched_controls":
        return {**result, "next": "H1_full", "H1": "pass_original_pair"}
    if action != "stop_H1":
        control, = WAVES[action]
        path = pilot(root, control)
        if path is None:
            return {**result, "next": "await_H1_control", "missing": [control]}
        if better(compare("H1_minus_discordance_control", shared, path)):
            return {**result, "next": "H1_full", "H1": "pass_discordance_control"}
        result["H1"] = "stop_after_discordance_control"
    else:
        result["H1"] = "stop_after_original_pair"

    candidate, control = pilot(root, GATED), pilot(root, GATED_CONTROL)
    if candidate is None or control is None:
        return {**result, "next": "H2_pilot_pair_subject_to_budget", "missing": [
            name for name, path in ((GATED, candidate), (GATED_CONTROL, control)) if path is None]}
    gates = {}
    for name, path in ((GATED, candidate), (GATED_CONTROL, control)):
        report = json.loads(path.read_bytes())
        actual = gate_parameter(report["training"]["checkpoint"])
        if actual != report["gate"]:
            raise ValueError(f"Reported gate differs from the final checkpoint for {name}")
        gates[name] = actual["final"]
    result["gates"] = gates
    versus_original = compare("H2_minus_original", candidate, baseline)
    versus_control = compare("H2_minus_untied18", candidate, control)
    compare("untied18_minus_original", control, baseline)
    passed = better(versus_original) and better(versus_control) and gates[GATED] != 0
    return {**result, "next": "H2_full" if passed else "stop_both",
            "H2": "pass_both_controls_and_gate" if passed else "stop_after_paired_pilots"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")) / "loop"
    result = decide(root.resolve())
    write_summary(result, args.output)
    if args.output is not None:
        print(result["next"], args.output)
