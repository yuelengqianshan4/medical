"""Score a completed phase-two KiTS23 experiment on CPU and publish its fold_0 report."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic, sleep, time

from safetensors import safe_open

import report
from .baseline_summary import write_summary
from .paired_dice import REF, read_scores
from .validation_subgroups import by_case


HERE = Path(__file__).resolve().parent
PROVENANCE = HERE / "train-stats/provenance"
FOLD_DATA = HERE / "fold0-data"
GATED_PILOTS = {"COLIPRIGatedPilotTrainer", "COLIPRIGatedUntiedPilotTrainer"}
GATED_FULL = {"COLIPRIGatedTrainer", "COLIPRIGatedUntiedTrainer"}
PILOTS = {"COLIPRIPilotBaseline", "COLIPRILoopPilotTrainer", "COLIPRIUntiedPilotTrainer",
          "COLIPRIShallowPilotTrainer", "COLIPRIMiddlePilotTrainer", "COLIPRIMiddleUntiedPilotTrainer",
          "COLIPRIMiddleShallowPilotTrainer", "COLIPRIHalfPilotTrainer", "COLIPRIHalfUntiedPilotTrainer",
          "COLIPRIHalfShallowPilotTrainer"} | GATED_PILOTS
FULL = {"COLIPRILoopTrainer", "COLIPRIUntiedTrainer", "COLIPRIShallowTrainer", "COLIPRIMiddleTrainer",
        "COLIPRIMiddleUntiedTrainer", "COLIPRIMiddleShallowTrainer", "COLIPRIHalfTrainer",
        "COLIPRIHalfUntiedTrainer", "COLIPRIHalfShallowTrainer"} | GATED_FULL


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


@contextmanager
def upstream_surface():
    source = read_json(PROVENANCE / "surface-distance.json")
    installed = Path("/tmp/primus-kits23-surface")
    files = source["files"]
    if all((installed / name).is_file() and hashlib.sha256((installed / name).read_bytes()).hexdigest()
           == entry["upstream_sha256"] for name, entry in files.items()):
        yield installed
        return
    with TemporaryDirectory() as temp, tarfile.open(PROVENANCE / source["archive"]) as bundle:
        root = Path(temp)
        for name, entry in files.items():
            data = bundle.extractfile(f"surface-distance-{source['upstream_commit']}/{name}").read()
            require(hashlib.sha256(data).hexdigest() == entry["upstream_sha256"], f"Surface metric source differs: {name}")
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
        yield root


def check_training(run, trainer, seed, epochs, fold):
    train = run["training"]
    meta = train["checkpoint_metadata"]
    require(train["complete"] and train["checkpoint"] == str(fold / "checkpoint_final.safetensors")
            and meta["trainer_name"] == trainer and meta["fold"] == 0 and meta["configuration"] == "3d_fullres"
            and train["completed_epochs"] == epochs and train["training_iterations"] == epochs * 250,
            "Final checkpoint, trainer or iteration count differs")
    config = run["configuration"]["trainer"]
    require(int(config["training_seed"]) == seed and int(config["num_epochs"]) == epochs
            and int(config["num_val_iterations_per_epoch"]) == 50, "Seed or training schedule differs")
    for key in ("train_losses", "val_losses"):
        losses = train["history"][key]
        require(len(losses) == epochs and all(isinstance(v, (int, float)) and math.isfinite(v) for v in losses),
                f"Missing or non-finite {key}")
    jobs = run["timings"]["train"]["invocations"]
    require(jobs and jobs[-1]["exit_status"] == 0, "Training with final sliding-window validation has not exited successfully")
    for job in jobs:
        args, env = job["command"]["argv"], job["config"]
        trainers = [args[i+1] for i, arg in enumerate(args[:-1]) if arg == "-tr"]
        require(trainers and trainers[-1] == trainer and int(env["PRIMUS_SEED"]) == seed
                and env["PRIMUS_NUM_GPUS"] == "1" and Path(env["nnUNet_preprocessed"]).resolve() == FOLD_DATA
                and Path(env["nnUNet_results"]).resolve() == Path(run["results_dir"]),
                "Recorded training command or environment differs")


def final_adamw_observation(run):
    train = run["training"]
    job = run["timings"]["train"]["invocations"][-1]
    fold = Path(train["checkpoint"]).parent
    log = Path(job["console_log"])
    require(job["exit_status"] == 0 and log == fold / "timing/train" / job["id"] / "console.log",
            "Expected the final successful training invocation's own console log")
    if not log.is_file():
        return None
    payloads = re.findall(r"^(?:\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?: )?Final AdamW steps: (.*)$",
                          log.read_text(), re.MULTILINE)
    if not payloads:
        return None
    require(len(payloads) == 1, f"Multiple final AdamW observations in {log}")
    observation = json.loads(payloads[0])
    fields = ("seed", "completed_epochs", "training_iterations", "parameter_states", "min_step", "max_step")
    require(isinstance(observation, dict) and all(type(observation.get(k)) is int for k in fields),
            f"Invalid final AdamW counters in {log}")
    trainer = train["checkpoint_metadata"]["trainer_name"]
    iterations = train["training_iterations"]
    require(observation.get("trainer") == trainer and trainer in FULL and train["complete"] and
            observation["seed"] == int(run["configuration"]["trainer"]["training_seed"]) and
            observation["completed_epochs"] == train["completed_epochs"] == 150 and
            observation["training_iterations"] == iterations and observation["parameter_states"] > 0 and
            0 <= observation["min_step"] == observation["max_step"] <= iterations,
            f"Final AdamW observation disagrees with the trainer, seed, schedule or common step in {log}")
    step = observation["min_step"]
    prefix = train.get("optimizer_step_observation")
    if prefix:
        remaining = iterations - prefix["training_iterations"]
        require(remaining >= 0 and observation["parameter_states"] == prefix["optimizer_parameters"],
                f"Final AdamW iteration or parameter count disagrees with {prefix['checkpoint']}")
        if prefix["parameters_with_step"]:
            # Every observed parameter can advance at most once per remaining iteration.
            require(prefix["step_max"] <= step <= prefix["step_min"] + remaining,
                    f"Final AdamW step is unreachable from {prefix['checkpoint']}")
        if remaining == 0:
            require(prefix["parameters_with_state"] == prefix["parameters_with_step"] == observation["parameter_states"]
                    and prefix["step_min"] == prefix["step_max"] == step,
                    f"Final AdamW counters disagree with the final-epoch optimizer state in {prefix['checkpoint']}")
    return {**observation, "successful_updates": step, "skipped_iterations": iterations - step,
            "source": "trainer_console", "console_log": str(log), "invocation_id": job["id"]}


def baseline_prefix(history, epochs):
    frozen = read_json(PROVENANCE / "freeze.json")
    baseline, = (row for row in frozen["train_only_seeds"] if row["seed"] == 17)
    path, = (Path(item["path"]) for item in baseline["evidence"] if Path(item["path"]).name == "fold0_report.json")
    original = read_json(path)["training"]["history"]
    differences = {}
    for key in ("train_losses", "val_losses", "lrs"):
        delta = [abs(a - b) for a, b in zip(history[key], original[key][:epochs], strict=True)]
        require(len(delta) == epochs and all(map(math.isfinite, delta)), f"Incomplete seed 17 comparison: {key}")
        differences[key] = {"max_absolute_difference": max(delta), "identical_epochs": delta.count(0)}
    return {"reference_report": str(path), "epochs": epochs, **differences}


def gate_parameter(checkpoint):
    key = "eva.blocks.14.alpha"
    with safe_open(checkpoint, framework="np", device="cpu") as weights:
        require([name for name in weights.keys() if name.endswith(".alpha")] == [key],
                "Expected one learned tail gate in the final checkpoint")
        alpha = weights.get_tensor(key)
    require(alpha.shape == () and alpha.dtype.name == "float32" and math.isfinite(alpha.item()),
            "Expected a finite scalar FP32 tail gate")
    return {"parameter": key, "initial": 0.0, "initial_source": "trainers/gated_loop_trainer.py::_GatedTail",
            "final": alpha.item(), "final_checkpoint": str(checkpoint)}


def wait_for_attempt(attempt, results, trainer, seed):
    phase = "pilot" if trainer in PILOTS else "full"
    require(attempt.parent == results.parent.parent / "attempts" / phase
            and attempt.name.startswith(f"{trainer}-s{seed}-"), "Attempt and model/seed differ")
    limit = attempt / "limit"
    seconds = int(limit.read_text().strip())
    require(seconds > 0, f"Invalid attempt time limit at {limit}")
    deadline = limit.stat().st_mtime + seconds + 120
    elapsed = attempt / "elapsed"
    while True:
        value = elapsed.read_text() if elapsed.is_file() else ""
        fields = value.strip().splitlines()[-1].split() if value.strip() else []
        if len(fields) == 2:
            wall, status = fields
            require(int(status) == 0, f"Training attempt exited {status}: {attempt}")
            require(math.isfinite(float(wall)) and float(wall) >= 0, f"Invalid elapsed time at {elapsed}")
            return
        remaining = deadline - time()
        require(remaining > 0, f"No completed status by the recorded allowance plus 120 s: {elapsed}")
        sleep(min(10, remaining))


def score_native_errors(validation, data_root, workers):
    fold = validation.parent
    with upstream_surface() as package:
        subprocess.run([sys.executable, HERE / "official_surface_dice.py", "--data-root", data_root,
                        "--predictions", validation, "--workers", "2"], check=True,
                       env={**os.environ, "PYTHONPATH": str(package)})
    surface = read_json(fold / "surface-dice/summary.json")
    require(surface["cases"] == 98 and surface["max_case_region_volume_dice_difference"] <= 1e-12,
            "Native KiTS23 and nnU-Net case/region Dice differ")
    gap = fold / "tumor_dice_gap.json"
    for script, args in (
        ("tumor_dice_gap.py", [validation, "--data-root", data_root, "--workers", str(workers), "--output", gap]),
        ("tumor_boundary_gap.py", [gap, "--workers", str(workers), "--output", fold / "tumor_boundary_gap.json"]),
        ("validation_subgroups.py", ["--summaries", validation, "--data-root", data_root, "--case-errors",
                                     "--output", fold / "case_errors.json"]),
    ):
        subprocess.run([sys.executable, HERE / script, *args], check=True)
    return {"tumor_gap_workers": workers, "official_surface": str(fold / "surface-dice"),
            "tumor_dice_gap": str(gap), "tumor_boundary_gap": str(fold / "tumor_boundary_gap.json"),
            "case_errors": str(fold / "case_errors.json")}


def score(model, data_root, attempt=None, workers=4):
    require(workers >= 1, "Expected at least one tumor gap worker")
    trainer, plans, config = model.name.split("__")
    require(plans == "COLIPRIPlans" and config == "3d_fullres" and trainer in PILOTS | FULL
            and model.parent.name == report.DATASET, "Expected a phase-two trainer in Dataset220_KiTS2023")
    results = model.parent.parent
    seed_name = re.fullmatch(r"baseline-s(17|29|43)", results.parent.name)
    require(seed_name and results.name == "nnUNet_results", "Cannot identify the scheduled training seed")
    seed = int(seed_name[1])
    epochs = 15 if trainer in PILOTS else 150
    if attempt is not None:
        wait_for_attempt(attempt, results, trainer, seed)
    fold = model / "fold_0"
    validation = fold / "validation"
    output = fold / "fold0_report.json"
    expected_data = FOLD_DATA / report.DATASET
    split = read_json(expected_data / "splits_final.json")
    cases = sorted(split[0]["val"])
    require(len(cases) == len(set(cases)) == 98 and len(set(split[0]["train"])) == 391
            and set(cases).isdisjoint(split[0]["train"])
            and read_json(data_root / "nnUNet_preprocessed" / report.DATASET / "splits_final.json") == split
            and read_json(model / "plans.json") == read_json(expected_data / "COLIPRIPlans.json"),
            "Training and score inputs differ from the frozen fold-0 split or training-only plan")
    os.environ.update(CUDA_VISIBLE_DEVICES="", PRIMUS_DATA_ROOT=str(data_root), nnUNet_results=str(results),
                      nnUNet_preprocessed=str(FOLD_DATA), nnUNet_raw=str(data_root / "nnUNet_raw"),
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1")
    import run
    run.MODEL = report.MODEL = model.name
    report.TRAINING_EPOCHS = epochs
    lock = os.open(fold, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # run.sh's trainer holds the same directory lock through the final validation.
        output.unlink(missing_ok=True)
        require(Path(read_json(fold / "debug.json")["output_folder"]).resolve() == fold,
                "Trainer debug record points to a different fold")
        accepted = report.build_report(data_root, results, [])
        check_training(accepted, trainer, seed, epochs, fold)
        optimizer_log = final_adamw_observation(accepted)
        initial = report.prediction_times(validation, cases, fold / "checkpoint_final.safetensors", True)
        started = monotonic()
        run.evaluate(False, True)
        result = report.build_report(data_root, results, [])
        if optimizer_log is not None:
            result["training"]["final_adamw_log_observation"] = optimizer_log
        require(result["evaluation"]["complete"] and result["evaluation"]["file"] == str(validation / "dice.json"),
                "Raw-mask evaluation failed validation")
        if trainer == "COLIPRIPilotBaseline" and seed == 17:
            result["frozen_baseline_prefix"] = baseline_prefix(result["training"]["history"], epochs)
        if trainer in GATED_PILOTS | GATED_FULL:
            result["gate"] = gate_parameter(result["training"]["checkpoint"])
        with TemporaryDirectory(dir=fold) as temp:
            staged = Path(temp) / output.name
            write_summary(result, staged)
            read_scores(staged, cases, by_case(REF))
            audits = score_native_errors(validation, data_root, workers)
            require(initial == report.prediction_times(validation, cases, fold / "checkpoint_final.safetensors", True),
                    "Validation masks changed while scoring")
            result["cpu_scoring"] = {"wall_seconds": monotonic() - started, **audits}
            write_summary(result, output)
    finally:
        os.close(lock)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--after-attempt", type=Path, help="Wait for this matching ledger attempt to exit successfully")
    parser.add_argument("--workers", type=int, default=4, help="Parallel cases in tumor gap audits (default: 4)")
    args = parser.parse_args()
    try:
        score(args.model_dir.resolve(), Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve(),
              args.after_attempt.resolve() if args.after_attempt else None, args.workers)
    except BlockingIOError:
        sys.exit("Training or scoring already holds the fold directory lock")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
