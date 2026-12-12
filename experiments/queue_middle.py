"""Run the registered middle-cycle pilot pair and admit full trials only after native scoring."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
from time import sleep

from experiments.baseline_summary import SEEDS, write_summary
from experiments.compare_loop import comparison
from experiments.decide_loop import pilot
from experiments.queue_loop_full import FullQueue
from experiments.summarize_loop import TRAINERS, summarize


HERE = Path(__file__).resolve().parent
SHARED = "COLIPRIMiddlePilotTrainer"
UNTIED = "COLIPRIMiddleUntiedPilotTrainer"


def run_queue(queue):
    while not queue.tick():
        sleep(5)


def pilot_result(root):
    candidate = pilot(root, SHARED)
    references = {"original": "COLIPRIPilotBaseline", "untied": UNTIED, "archived_tail": "COLIPRILoopPilotTrainer"}
    pairs = {}
    for label, trainer in references.items():
        reference = pilot(root, trainer)
        if candidate is None or reference is None:
            raise ValueError(f"Missing native 15-epoch report for {SHARED} or {trainer}")
        pairs[label] = comparison(candidate, reference, candidate.with_name("tumor_boundary_gap.json"),
                                  reference.with_name("tumor_boundary_gap.json"), explain_tumor_case="case_00417")
    original = pairs["original"]
    promote = original["primary_improved"] and original["registered_tumor_to_kidney_gap_improved"]
    return {"decision": "full" if promote else "stop", "comparisons": pairs,
            "protocol": str(HERE / "middle_protocol.md"), "initialization": str(HERE / "loop-audit/middle-init.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-only", action="store_true", help="Publish the measured pilot decision and release the queue")
    args = parser.parse_args()
    root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve() / "loop"
    sys.path.insert(0, str(HERE.parent / "trainers"))
    from middle_trainer import COLIPRIMiddleTrainer

    selected = json.loads((HERE / "loop-audit/middle-init.json").read_bytes())
    if list(COLIPRIMiddleTrainer.source_pair) != selected["selected_middle_sources"]:
        raise ValueError("Middle trainer differs from the training-crop initialization selection")
    if any(pilot(root, trainer) is None for trainer in ("COLIPRIPilotBaseline", "COLIPRILoopPilotTrainer")):
        raise ValueError("Expected the original paired seed-17 pilot reports")
    state = root / "attempts/middle-queue"
    state.mkdir(parents=True, exist_ok=True)
    with (state / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_queue(FullQueue(root, jobs=[(17, SHARED), (17, UNTIED)], first_wave=(), state="middle-queue/pilot",
                            phase="pilot", cap=6300))
        decision = pilot_result(root)
        if args.pilot_only:
            decision["followup"] = "pilot archived; new full-training candidate must retain at most half of the baseline parameters"
        write_summary(decision, HERE / "loop-middle-pilot.json")
        print("Middle pilot decision:", decision["decision"], flush=True)
        if decision["decision"] == "stop" or args.pilot_only:
            return
        jobs = [(seed, trainer) for seed in SEEDS for trainer in TRAINERS["Middle"].values()]
        run_queue(FullQueue(root, jobs=jobs, first_wave=(), state="middle-queue/full"))
        scores = summarize("Middle", root)
        if scores["status"] != "complete":
            raise ValueError("Expected nine scored full middle trials")
        from experiments.loop_resources import h1_resources
        write_summary(scores, HERE / "loop-full-middle.json")
        write_summary(h1_resources(root, "Middle"), HERE / "loop-audit/middle-full-resources.json")


if __name__ == "__main__":
    main()
