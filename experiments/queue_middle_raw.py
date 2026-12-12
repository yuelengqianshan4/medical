"""Verify the locked middle-cycle selection on one idle GPU within the full-stage 900 s allowance."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import sleep

from safetensors import safe_open

from experiments.baseline_summary import SEEDS
from experiments.decide_loop import pilot
from experiments.loop_budget import stage_budget
from experiments.queue_loop_full import trial_fold
from experiments.queue_mirror_volume import idle_gpu
from experiments.score_loop import FOLD_DATA, PROVENANCE, check_training
from experiments.summarize_loop import TRAINERS, frozen_reports


HERE = Path(__file__).resolve().parent
PILOT = HERE / "loop-middle-pilot.json"
FULL = HERE / "loop-full-middle.json"
SECONDS = 900


def selection_files(hypothesis):
    if hypothesis == "Middle":
        return PILOT, FULL
    if hypothesis == "Half":
        return HERE / "loop-half-pilot.json", HERE / "loop-full-half.json"
    raise ValueError(f"Unknown selection: {hypothesis}")


def pilot_decision(root, hypothesis="Middle"):
    record = json.loads(selection_files(hypothesis)[0].read_bytes())
    if Path(record["protocol"]).resolve() != HERE / f"{hypothesis.lower()}_protocol.md":
        raise ValueError(f"Expected the registered {hypothesis} pilot protocol")
    originals = {"original": "COLIPRIPilotBaseline", "untied": "COLIPRIMiddleUntiedPilotTrainer",
                 "archived_tail": "COLIPRILoopPilotTrainer"}
    if hypothesis == "Half":
        from experiments.queue_half import parameter_counts
        count, baseline = parameter_counts()
        if (record["parameters"] != count or record["baseline_parameters"] != baseline
                or 2 * count > baseline or not record["compression_passed"]):
            raise ValueError("Compressed pilot exceeds the whole-model parameter limit or has a mismatched count")
        originals = {"original": "COLIPRIPilotBaseline", "middle": "COLIPRIMiddlePilotTrainer"}
    candidate = pilot(root, f"COLIPRI{hypothesis}PilotTrainer")
    for role, trainer in originals.items():
        pair = record["comparisons"][role]
        if (pair["cases"] != 98 or Path(pair["first"]["report"]) != candidate
                or Path(pair["second"]["report"]) != pilot(root, trainer)):
            raise ValueError(f"Middle pilot comparison differs from the official fold reports: {role}")
    original = record["comparisons"]["original"]
    primary = original["dice"]["mean_foreground"]["difference_pp"] > 0
    target = original["middle_band_case_weighted_gaps"]["tumor_to_kidney"]["difference_pp"] < 0
    expected = "full" if primary and target else "stop"
    if (record["decision"] != expected or original["primary_improved"] is not primary
            or original["registered_tumor_to_kidney_gap_improved"] is not target):
        raise ValueError("Middle pilot decision differs from its registered primary and tumor-gap results")
    return expected


def resolve_selection(path, root):
    """Read a published pilot stop or complete full decision and check its official representative."""
    path = path.resolve()
    hypothesis = "Half" if path in selection_files("Half") else "Middle"
    pilot_file, full_file = selection_files(hypothesis)
    if path not in (pilot_file, full_file):
        raise ValueError(f"Unexpected model selection file: {path}")
    decision = pilot_decision(root, hypothesis)
    required = pilot_file if decision == "stop" else full_file
    if path != required or not path.is_file():
        raise ValueError(f"Middle pilot chose {decision}; the final model requires {required}")
    frozen = frozen_reports()
    role, trainer, report = "frozen_baseline", "COLIPRIPrimusTrainer", frozen[17]
    selected = None
    if decision == "full":
        full = json.loads(path.read_bytes())
        trainers = {"frozen_baseline": trainer, **TRAINERS[hypothesis]}
        if full["hypothesis"] != hypothesis or full["status"] != "complete" or full["cases_per_seed"] != 98:
            raise ValueError("Middle full selection requires all nine final native validations")
        for key, name in trainers.items():
            arm = full["arms"][key]
            if arm["trainer"] != name or arm["missing_reports"] or set(arm["by_seed"]) != {str(s) for s in SEEDS}:
                raise ValueError(f"Incomplete middle full comparison: {key}")
            for seed in SEEDS:
                row = arm["by_seed"][str(seed)]
                expected = frozen[seed] if key == "frozen_baseline" else trial_fold(root, (seed, name)) / "fold0_report.json"
                if int(row["seed"]) != seed or Path(row["report"]) != expected or not expected.is_file():
                    raise ValueError(f"Unexpected middle full report for {key}, seed {seed}")
        paired = full["candidate_minus_reference"]["frozen_baseline"]
        means = paired["three_seed_mean_pp"]
        passed = (means["primary_dice_percent"] >= 0.5 and len(paired["primary_improved_seeds"]) >= 2
                  and means["target_tumor_to_kidney_gap_pp"] < 0)
        if full["quality_gate_vs_frozen"]["passed"] is not passed:
            raise ValueError("Recorded middle full selection disagrees with the three-seed gate")
        role = "candidate" if passed else "frozen_baseline"
        trainer = trainers[role]
        row = full["arms"][role]["by_seed"]["17"]
        report = Path(row["report"])
        selected = full["selected_model"]
        if (not selected or selected["arm"] != role or selected["trainer"] != trainer or selected["seed"] != 17
                or selected["fold"] != 0 or selected["completed_epochs"] != 150
                or selected["representative_report"] != str(report) or selected["checkpoint"] != row["checkpoint"]):
            raise ValueError("Selected middle checkpoint differs from the registered seed-17 arm")

    run = json.loads(report.read_bytes())
    model = Path(run["results_dir"]) / "Dataset220_KiTS2023" / f"{trainer}__COLIPRIPlans__3d_fullres"
    fold = model / "fold_0"
    checkpoint = fold / "checkpoint_final.safetensors"
    check_training(run, trainer, 17, 150, fold)
    if (not run["evaluation"]["complete"] or run["evaluation"]["dice"]["cases"] != 98 or run["fold"] != 0
            or (selected and (Path(selected["model_folder"]) != model or Path(selected["checkpoint"]) != checkpoint))):
        raise ValueError("Selected model disagrees with the seed-17 full native validation")
    for actual, expected in (("plans.json", "COLIPRIPlans.json"), ("dataset.json", "dataset.json")):
        if json.loads((model / actual).read_bytes()) != json.loads((FOLD_DATA / run["dataset"] / expected).read_bytes()):
            raise ValueError(f"Different inference configuration at {model / actual}")
    with safe_open(checkpoint, framework="numpy", device="cpu") as weights:
        metadata = {k: json.loads(v) for k, v in weights.metadata().items()}
    if (metadata != run["training"]["checkpoint_metadata"] or metadata["current_epoch"] != 150
            or metadata["inference_allowed_mirroring_axes"] != [0, 1, 2]):
        raise ValueError(f"Official nnU-Net checkpoint metadata differs from the fold report: {checkpoint}")
    if role == "frozen_baseline":
        freeze = json.loads((PROVENANCE / "freeze.json").read_bytes())
        entry, = (r["checkpoint"] for r in freeze["train_only_seeds"] if r["seed"] == 17)
        with checkpoint.open("rb") as stream:
            if str(checkpoint) != entry["path"] or hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Selected file differs from the frozen seed-17 checkpoint: {checkpoint}")
    return {"decision": decision, "arm": role, "trainer": trainer, "seed": 17, "fold": 0, "completed_epochs": 150,
            "selection_file": str(path), "representative_report": str(report), "model_folder": str(model),
            "checkpoint": str(checkpoint)}


def verify(root, hypothesis="Middle"):
    pilot_file, full_file = selection_files(hypothesis)
    while not pilot_file.is_file():
        sleep(15)
    path = pilot_file if pilot_decision(root, hypothesis) == "stop" else full_file
    while not path.is_file():
        sleep(15)
    selected = resolve_selection(path, root)
    result = root / f"raw-{hypothesis.lower()}-s17-cuda/result.json"
    job = f"RawVolume{hypothesis}"
    while True:
        budget = stage_budget(root, "full")
        attempts = [a for a in budget["attempts"] if a["attempt"].startswith(job + "-s17-")]
        if attempts:
            last = attempts[-1]
            if last["exit_status"] is None:
                sleep(10)
                continue
            if last["exit_status"] != 0 or not result.is_file():
                raise RuntimeError(f"Raw CT validation needs attention: {last['log']}")
            record = json.loads(result.read_bytes())
            if (record["status"] != "complete" or record["device"] != "cuda" or record["case"] != "case_00010"
                    or record["model_selection"] != selected or record["selected_checkpoint"] != selected["checkpoint"]
                    or not Path(record["new_mask"]).is_file() or "different_voxels" not in record["comparison"]):
                raise ValueError(f"Raw CT result differs from the locked selection: {result}")
            print(result, flush=True)
            return
        if budget["available_to_allocate_seconds"] + budget["unsettled_reservation_seconds"] < SECONDS:
            raise RuntimeError("The full-stage budget has fewer than 900 seconds remaining")
        if budget["available_to_allocate_seconds"] >= SECONDS:
            busy = {a["gpu"] for a in budget["attempts"] if a["exit_status"] is None}
            gpu = idle_gpu(root, busy)
            if gpu:
                run = subprocess.run(["bash", "experiments/run_loop.sh", job, "17", gpu.uuid, str(SECONDS)],
                                     cwd=HERE.parent, env={**os.environ, "PRIMUS_MIDDLE_SELECTION": str(path)},
                                     capture_output=True, text=True)
                if run.returncode == 0:
                    continue
                if not any(s in run.stderr for s in (
                        "GPU is reserved:", "has active compute processes:", "MiB free", "budget exhausted:")):
                    raise RuntimeError(f"Raw CT launcher exited {run.returncode}: {run.stdout} {run.stderr}")
        sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hypothesis", choices=("Middle", "Half"), default="Middle")
    args = parser.parse_args()
    loop_root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve() / "loop"
    with (loop_root / f"attempts/{args.hypothesis.lower()}-raw.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(loop_root, args.hypothesis)
