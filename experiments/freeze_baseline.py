"""Verify the three real fold-0 replications and freeze their validation artifacts."""
import argparse
import csv
from datetime import datetime, timezone
import difflib
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from baseline_summary import FOLD, ROOT, SEEDS, summarize

sys.path.insert(0, str(ROOT))
from report import build_report


RESULTS = ROOT / "experiments/train-stats"
PROVENANCE = RESULTS / "provenance"
DATA = ROOT / "experiments/fold0-data"
REGIONS = {"kidney_and_mass": "(1, 2, 3)", "mass": "(2, 3)", "tumor": "2"}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def identity(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def launch_evidence():
    first = read_json(PROVENANCE / "record.json")
    second = read_json(PROVENANCE / "second_wave.json")
    launches = {row["seed"]: row for row in first["captured_launches"]}
    third, = [row for row in second["launches"] if row["task"] == "fold-43"]
    launches[43] = third
    comparison = second["source_comparisons"][third["source_comparison"]]
    recorded = {entry["file"]: entry["unified_diff"] for entry in comparison["changes"]}
    archive_path = PROVENANCE / first["source_archive"]
    with tarfile.open(archive_path) as archive:
        def archived_json(name):
            return json.load(archive.extractfile("inputs/" + name))

        for name in comparison["compared_files"]:
            path = (Path(sys.executable).parent / Path(name).name
                    if name.startswith("installed-bin/") else ROOT / name)
            original = archive.extractfile(name).read().decode().splitlines(keepends=True)
            current = path.read_text().splitlines(keepends=True)
            diff = "".join(difflib.unified_diff(original, current, fromfile="a/"+name, tofile="b/"+name))
            require(diff == recorded.get(name, ""), f"Unrecorded source revision: {path}")
        plans = archived_json("train-391/COLIPRIPlans.json")
        split = archived_json("splits_final.json")
        dataset = archived_json("dataset.json")
    inputs = DATA / FOLD.parts[0]
    for name, value in (("COLIPRIPlans.json", plans), ("splits_final.json", split), ("dataset.json", dataset)):
        require(read_json(inputs / name) == value, f"Training inputs differ from launch archive: {name}")
    versions = first["environment"]["installed_versions"]
    require(sys.version == first["environment"]["python"], "Python runtime differs from launch")
    for package, version in versions.items():
        require(metadata.version(package) == version, f"Installed version differs for {package}")
    require(json.loads(metadata.distribution("nnunetv2").read_text("direct_url.json"))
            == first["environment"]["nnunet_pip_origin"], "nnU-Net installation source differs")
    return first, launches, plans, split


def verify_scores(fold, cases, split, data_root):
    validation = fold / "validation"
    region_file = validation / "summary_regions.json"
    trainer_file = validation / "summary.json"
    recheck = read_json(region_file)
    trainer = read_json(trainer_file)
    def by_case(summary):
        rows = summary["metric_per_case"]
        require(all(Path(r["prediction_file"]).parent.resolve() == validation for r in rows),
                "A score references predictions from a different run")
        mapped = {Path(r["prediction_file"]).name.removesuffix(".nii.gz"): r["metrics"] for r in rows}
        require(len(rows) == len(mapped) == 98 and mapped.keys() == set(cases), "Unexpected region score cases")
        return mapped

    counts = by_case(recheck)
    original = by_case(trainer)
    official = fold / "surface-dice"
    surface = read_json(official / "summary.json")
    require((ROOT / "experiments/official_surface_dice.py").stat().st_mtime_ns
            <= (official / "cases.csv").stat().st_mtime_ns, "Surface scorer changed after this run was scored")
    require(Path(surface["predictions"]).resolve() == validation and surface["cases"] == len(cases)
            and Path(surface["reference"]).resolve() == data_root / "kits23/dataset"
            and read_json(Path(surface["split"])) == split, f"Official score inputs differ: {fold}")
    with (official / "cases.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(cases) and {r["case"] for r in rows} == set(cases), "Unexpected KiTS23 CSV cases")
    require(surface["tolerances_mm"] == {"kidney_and_mass": 1.0330772532390826, "mass": 1.1328796488598762,
                                          "tumor": 1.1498198361434828}, "Different KiTS23 surface tolerances")
    dice = read_json(validation / "dice.json")
    for hec, key in REGIONS.items():
        for row in rows:
            case = row["case"]
            require(all(counts[case][key][k] == original[case][key][k] for k in ("TP", "FP", "FN", "TN")),
                    f"Trainer and independent scoring disagree: {case}, {hec}")
            require(math.isclose(float(row[hec+"_volume_dice"]), counts[case][key]["Dice"], rel_tol=0, abs_tol=1e-12),
                    f"KiTS23 and nnU-Net Dice differ: {case}, {hec}")
        for metric in ("volume_dice", "surface_dice"):
            scores = [float(r[hec+"_"+metric]) for r in rows]
            require(all(0 <= s <= 1 for s in scores)
                    and math.isclose(statistics.mean(scores), surface[metric][hec], rel_tol=0, abs_tol=1e-12),
                    f"Invalid official {hec} {metric}")
    for metric in ("volume_dice", "surface_dice"):
        require(math.isclose(statistics.mean(surface[metric].values()), surface["mean_"+metric], rel_tol=0, abs_tol=1e-12),
                f"Inconsistent official mean {metric}")
    require(math.isclose(dice["regions"]["mean_foreground_dice"], surface["mean_volume_dice"], rel_tol=0, abs_tol=1e-12),
            "Regional Dice means differ")
    return surface


def verify_run(row, launch, plans, split, data_root):
    seed = row["seed"]
    report_path = Path(row["report"])
    report = read_json(report_path)
    directory = report_path.parent
    fold = directory / FOLD
    require(directory == RESULTS / f"baseline-s{seed}/nnUNet_results"
            and read_json(fold.parent / "plans.json") == plans, f"Seed {seed} uses different inputs")
    actual = build_report(data_root, directory, [])
    for key in ("training", "evaluation", "configuration", "timings"):
        require(report[key] == actual[key], f"Seed {seed}: archived report differs from live {key} evidence")
    checkpoint = Path(report["training"]["checkpoint"])
    require(checkpoint == fold / "checkpoint_final.safetensors" and actual["training"]["complete"]
            and actual["evaluation"]["complete"], f"Incomplete checkpoint or validation for seed {seed}")
    timing = report["timings"]
    calls = {phase: timing[phase]["invocations"][-1] for phase in ("train", "evaluate")}
    expected_attempt = ROOT / (launch.get("attempt") or launch["attempt_record"])
    train_command = ROOT / (launch.get("command_record") or launch["command"])
    require(calls["train"]["command"] == read_json(train_command), f"Training command differs from launch: {seed}")
    require(calls["evaluate"]["command"]["argv"] == [sys.executable, str(ROOT / "run.py"), "evaluate", "--validation"],
            f"Expected final-checkpoint validation command: {seed}")
    for phase, call in calls.items():
        marker = fold / "timing" / phase / call["id"]
        require(call["exit_status"] == 0 and read_json(marker / "command.json") == call["command"],
                f"Missing successful {phase} invocation: {seed}")
        attempt = RESULTS / "scheduler" / call["config"]["PRIMUS_SCHEDULER_ATTEMPT"]
        job = read_json(attempt / "attempt.json")
        require(attempt / "attempt.json" == expected_attempt and call["config"]["CUDA_VISIBLE_DEVICES"] == job["gpu"]
                and job["task"] == f"fold-{seed}" and job["seed"] == seed and job["gpu"] == launch["gpu_uuid"]
                and (attempt / "elapsed.txt").read_text().split()[-1] == "0", f"Scheduler evidence differs: {seed}")
    cases = sorted(split[0]["val"])
    require(len(cases) == len(set(cases)) == 98 and len(set(split[0]["train"])) == 391
            and set(cases).isdisjoint(split[0]["train"]), "Unexpected fold 0 split")
    surface = verify_scores(fold, cases, split, data_root)
    validation = fold / "validation"
    files = [report_path, fold / "debug.json", fold.parent / "plans.json", fold.parent / "dataset.json",
             *(validation / name for name in ("summary.json", "summary_regions.json", "summary_labels.json", "dice.json")),
             fold / "surface-dice/summary.json", fold / "surface-dice/cases.csv"]
    return {"seed": seed, "gpu_uuid": launch["gpu_uuid"], "scheduler_attempt": str(expected_attempt),
            "commands": {k: v["command"] for k, v in calls.items()},
            "mean_volume_dice": surface["mean_volume_dice"], "mean_surface_dice": surface["mean_surface_dice"],
            "checkpoint": identity(checkpoint), "evidence": [identity(p) for p in files],
            "validation_masks": [identity(validation / (case+".nii.gz")) for case in cases]}


def verify_frozen(path):
    frozen = read_json(path)
    runs = frozen["train_only_seeds"]
    require(frozen["status"] == "stage1_baseline_frozen" and frozen["stability"]["status"] == "passed"
            and [run["seed"] for run in runs] == list(SEEDS), "Unrecognized freeze record")
    files = [*frozen["provenance"], frozen["pretrained"]]
    for run in runs:
        require(len(run["validation_masks"]) == 98, "Incomplete frozen prediction set")
        files.extend([run["checkpoint"], *run["evidence"], *run["validation_masks"]])
    for expected in files:
        require(identity(Path(expected["path"])) == expected, f"Frozen artifact differs: {expected['path']}")


def surface_source():
    source = read_json(PROVENANCE / "surface-distance.json")
    archive = PROVENANCE / source["archive"]
    require(identity(archive)["sha256"] == source["archive_sha256"], "Surface distance archive differs")
    with tarfile.open(archive) as bundle:
        for name, entry in source["files"].items():
            member = f"surface-distance-{source['upstream_commit']}/{name}"
            original = bundle.extractfile(member).read()
            require(hashlib.sha256(original).hexdigest() == entry["upstream_sha256"], f"Different source: {member}")
            lines = original.splitlines(keepends=True)
            removed = set(entry["removed_upstream_empty_lines_1_based"])
            require(all(0 < n <= len(lines) and lines[n-1] == b"\n" for n in removed),
                    f"Scoring source differs in a nonempty line: {name}")
            old = b"".join(line for n, line in enumerate(lines, 1) if n not in removed)
            require(hashlib.sha256(old).hexdigest() == entry["original_scoring_sha256"],
                    f"Cannot reconstruct the original scoring source: {name}")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Inspect completed seeds without writing a freeze")
    check = parser.parse_args().check
    dest = PROVENANCE / "freeze.json"
    if dest.exists():
        verify_frozen(dest)
        print(f"Verified existing freeze {dest}")
        return
    data_root = Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")).resolve()
    summary = summarize(RESULTS, DATA, ROOT / "experiments/development-stats", data_root / "nnUNet_preprocessed")
    gate = summary["stability"]
    reason = f"Stability {gate['status']}, {gate['completed_seeds']}/{len(SEEDS)} complete"
    if not check:
        require(summary["eligible_to_freeze"], reason)
    surface = surface_source()
    first, launches, plans, split = launch_evidence()
    runs = []
    for row in summary["train_only_seeds"]:
        if row["status"] == "complete":
            runs.append(verify_run(row, launches[row["seed"]], plans, split, data_root))
            print(f"Verified seed {row['seed']} final checkpoint, 98 masks and scoring records", file=sys.stderr)
    rescore = read_json(PROVENANCE / "surface_rescore.json")
    require(rescore["upstream_commit"] == surface["upstream_commit"]
            and rescore["source_archive_sha256"] == surface["archive_sha256"], "Different surface rescore source")
    completed = {r["seed"] for r in runs}
    for seed in sorted(completed & {17, 29}):
        csv_path = RESULTS / f"baseline-s{seed}/nnUNet_results" / FOLD / "surface-dice/cases.csv"
        matches = [entry for entry in rescore["runs"] if (ROOT / entry["original_csv"]).resolve() == csv_path]
        require(len(matches) == 1 and matches[0]["cases"] == 98 and matches[0]["compared_values"] == 588
                and matches[0]["byte_identical"] and matches[0]["official_csv_sha256"] == identity(csv_path)["sha256"],
                f"Cannot match the upstream surface rescore to controlled seed {seed}")
    require(summary["eligible_to_freeze"] and completed == set(SEEDS), reason)
    kits_commit = subprocess.check_output(["git", "-C", data_root / "kits23", "rev-parse", "HEAD"], text=True).strip()
    require(kits_commit == first["dataset"]["kits23_head"], "KiTS23 checkout changed")
    subprocess.run(["git", "-C", data_root / "kits23", "diff", "--quiet", "HEAD", "--",
                    "kits23/configuration", "kits23/evaluation"], check=True)
    # The initialization weights were verified against the publisher's content identifier at launch.
    pretrained = identity(Path(first["pretrained"]["path"]))
    require(pretrained["sha256"] == first["pretrained"]["sha256"], "Pretraining weights changed")
    record = {"status": "stage1_baseline_frozen", "frozen_utc": datetime.now(timezone.utc).isoformat(),
              "stability": gate, "train_only_seeds": runs,
              "inputs": {"archive": "source-inputs.tar.gz", "plans": "inputs/train-391/COLIPRIPlans.json",
                         "split": "inputs/splits_final.json", "fold": 0, "data": str(DATA)},
              "provenance": [identity(PROVENANCE / p) for p in ("record.json", "second_wave.json", "source-inputs.tar.gz",
                             "surface-distance.json", surface["archive"], "surface_rescore.json")],
              "pretrained": pretrained, "kits23_commit": kits_commit,
              "surface_distance_commit": surface["upstream_commit"],
              "supplemental_source": {name:(ROOT / name).read_text() for name in
                                      ("experiments/official_surface_dice.py","experiments/freeze_baseline.py")}}
    if check:
        print("All three seeds passed; the baseline is ready to freeze")
    else:
        with TemporaryDirectory(dir=PROVENANCE) as staging:
            temporary = Path(staging) / dest.name
            temporary.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
            os.link(temporary, dest)
        print(f"Frozen baseline at {dest}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
