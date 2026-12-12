"""Evaluate and train the seven-block middle-cycle candidate under the existing GPU budgets."""
import fcntl
import json
import os
from pathlib import Path
import sys

from safetensors import safe_open

from experiments.baseline_summary import SEEDS, write_summary
from experiments.compare_loop import comparison
from experiments.decide_loop import pilot
from experiments.queue_loop_full import FullQueue
from experiments.queue_middle import HERE, run_queue
from experiments.summarize_loop import TRAINERS, summarize


SHARED = "COLIPRIHalfPilotTrainer"
ORIGINAL = "COLIPRIPilotBaseline"
PILOT = HERE / "loop-half-pilot.json"
FULL = HERE / "loop-full-half.json"
PILOT_SECONDS = 4650


def parameter_counts():
    costs = json.loads((HERE / "loop-audit/training_cost.json").read_bytes())["models"]
    return costs[SHARED]["total_parameters"], costs[ORIGINAL]["parameters"]


def pilot_result(root):
    candidate = pilot(root, SHARED)
    count, baseline = parameter_counts()
    runs = {"original": ORIGINAL, "middle": "COLIPRIMiddlePilotTrainer"}
    pairs = {}
    for name, trainer in runs.items():
        other = pilot(root, trainer)
        if candidate is None or other is None:
            raise ValueError(f"Missing official seed-17 15-epoch report for {trainer} or {SHARED}")
        pairs[name] = comparison(candidate, other, candidate.with_name("tumor_boundary_gap.json"),
                                 other.with_name("tumor_boundary_gap.json"), explain_tumor_case="case_00417")
    original = pairs["original"]
    quality = original["primary_improved"] and original["registered_tumor_to_kidney_gap_improved"]
    checkpoint = candidate.parent / "checkpoint_final.safetensors"
    with safe_open(checkpoint, framework="np", device="cpu") as saved:
        if json.loads(saved.metadata()["trainer_name"]) != SHARED:
            raise ValueError("Compressed checkpoint is from a different trainer")
    return {"decision": "full" if 2 * count <= baseline and quality else "stop",
            "protocol": str(HERE / "half_protocol.md"), "initialization": str(HERE / "loop-audit/half-init.json"),
            "parameters": count, "baseline_parameters": baseline, "retained_fraction": count / baseline,
            "compression_passed": 2 * count <= baseline, "comparisons": pairs,
            "compressed_pilot": {"trainer": SHARED, "seed": 17, "completed_epochs": 15,
                                 "report": str(candidate), "checkpoint": str(checkpoint)}}


def main():
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve() / "loop"
    sys.path.insert(0, str(HERE.parent / "trainers"))
    from half_trainer import COLIPRIHalfTrainer

    init = json.loads((HERE / "loop-audit/half-init.json").read_bytes())
    count, baseline = parameter_counts()
    if list(COLIPRIHalfTrainer.middle_sources()) != init["selected_middle_sources"] or 2 * count > baseline:
        raise ValueError("Half trainer differs from the registered initializer or violates the parameter cap")
    state = root / "attempts/half-queue"
    state.mkdir(parents=True, exist_ok=True)
    with (state / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_queue(FullQueue(root, jobs=[(17, SHARED)], first_wave=(), state="half-queue/pilot",
                            phase="pilot", cap=PILOT_SECONDS))
        result = pilot_result(root)
        write_summary(result, PILOT)
        print("Half pilot decision:", result["decision"], flush=True)
        if result["decision"] == "stop":
            return
        jobs = [(seed, trainer) for seed in SEEDS for trainer in TRAINERS["Half"].values()]
        run_queue(FullQueue(root, jobs=jobs, first_wave=(), state="half-queue/full"))
        from experiments.loop_resources import h1_resources
        summary = summarize("Half", root)
        if summary["status"] != "complete":
            raise ValueError("Expected nine scored full trials")
        write_summary(summary, FULL)
        write_summary(h1_resources(root, "Half"), HERE / "loop-audit/half-full-resources.json")


if __name__ == "__main__":
    main()
