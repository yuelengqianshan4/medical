import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time


DATASET = "Dataset220_KiTS2023"
PLANS = "COLIPRIPlans"
CONFIGURATION = "3d_fullres"
KITS_REPO = "https://github.com/neheller/kits23.git"
KITS_REVISION = "c1088353084c17b8882a11db71429e7c022b7785"
IMAGING_REPO = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging"
IMAGING_REVISION = "65f1f295873a326230153c7e1de0c7dba10f0b29"
COLIPRI_REPO = "https://huggingface.co/microsoft/colipri"
COLIPRI_REVISION = "5c067a5e8e188a45161a06a07714253c2cba38d2"
PATCH_SIZE = [160, 160, 160]


def download_file(url, destination):
    if destination.is_file():
        return
    temporary = destination.with_name(destination.name + ".part")
    command = [
        "curl", "--fail", "--location", "--http1.1", "--connect-timeout", "20", "--silent",
        "--show-error", "--continue-at", "-", "--output", temporary, url,
    ]
    # A new curl invocation resumes from the latest byte after a dropped connection.
    stalled = 0
    previous_size = temporary.stat().st_size if temporary.exists() else 0
    while True:
        try:
            subprocess.run(command, check=True)
            break
        except subprocess.CalledProcessError:
            size = temporary.stat().st_size if temporary.exists() else 0
            stalled = 0 if size > previous_size else stalled + 1
            if stalled == 4:
                raise
            previous_size = size
            time.sleep(2 ** stalled)
    temporary.replace(destination)


def download_kits(repository, workers):
    repository.parent.mkdir(parents=True, exist_ok=True)
    if not (repository / ".git").is_dir():
        subprocess.run(["git", "init", str(repository)], check=True)
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=repository, capture_output=True, text=True)
    revision = head.stdout.strip()
    if head.returncode != 0:
        subprocess.run(
            ["git", "fetch", "--depth", "1", KITS_REPO, KITS_REVISION], cwd=repository, check=True
        )
        subprocess.run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=repository, check=True)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    if revision != KITS_REVISION:
        raise ValueError(f"KiTS23 checkout at {repository} is {revision}, expected {KITS_REVISION}")

    sys.path.insert(0, str(repository))
    from kits23 import TRAINING_CASE_NUMBERS

    cases = [f"case_{case:05d}" for case in TRAINING_CASE_NUMBERS]
    missing_cases = [case for case in cases if not (repository / "dataset" / case / "imaging.nii.gz").is_file()]
    print(f"KiTS23 images present: {len(cases) - len(missing_cases)}/{len(cases)}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                download_file,
                f"{IMAGING_REPO}/resolve/{IMAGING_REVISION}/images/{case}.nii.gz",
                repository / "dataset" / case / "imaging.nii.gz",
            ): case
            for case in missing_cases
        }
        failures = []
        for completed, future in enumerate(as_completed(futures), 1):
            case = futures[future]
            try:
                future.result()
            except subprocess.CalledProcessError as error:
                failures.append(case)
                print(f"{case}: curl exited with {error.returncode}", file=sys.stderr, flush=True)
            if completed % 10 == 0 or completed == len(futures):
                print(f"KiTS23 downloads: {completed - len(failures)}/{len(futures)}", flush=True)
    if failures:
        raise RuntimeError(f"KiTS23 downloads failed for {', '.join(failures)}")


def download_weights(weights):
    weights.parent.mkdir(parents=True, exist_ok=True)
    download_file(f"{COLIPRI_REPO}/resolve/{COLIPRI_REVISION}/model.safetensors", weights)
    print(f"COLIPRI weights: {weights}", flush=True)


def prepare_dataset(cases, weights, processes):
    from nnunetv2.dataset_conversion.Dataset220_KiTS2023 import convert_kits2023
    from nnunetv2.utilities.crossval_split import generate_crossval_split

    raw_dataset = Path(os.environ["nnUNet_raw"]) / DATASET
    preprocessed = Path(os.environ["nnUNet_preprocessed"]) / DATASET
    if not (raw_dataset / "dataset.json").is_file():
        convert_kits2023(str(cases))

    subprocess.run(["nnUNetv2_extract_fingerprint", "-d", "220", "-np", str(processes)], check=True)
    subprocess.run(
        ["nnUNetv2_plan_experiment", "-d", "220", "-overwrite_target_spacing", "1", "1", "1",
         "-overwrite_plans_name", PLANS],
        check=True,
    )
    plans_file = preprocessed / f"{PLANS}.json"
    plans = json.loads(plans_file.read_text())
    configuration = plans["configurations"][CONFIGURATION]
    if configuration["normalization_schemes"] != ["CTNormalization"]:
        raise ValueError(f"Expected CTNormalization, got {configuration['normalization_schemes']}")
    configuration["patch_size"] = PATCH_SIZE
    configuration["batch_size"] = 2
    configuration["architecture"] = {
        "network_class_name": "dynamic_network_architectures.architectures.primus.Primus",
        "arch_kwargs": {
            "input_shape": PATCH_SIZE,
            "embed_dim": 864,
            "patch_embed_size": [8, 8, 8],
            "eva_depth": 16,
            "eva_numheads": 12,
            "use_rot_pos_emb": True,
            "use_abs_pos_embed": False,
            "drop_path_rate": 0.2,
            "init_values": 0.1,
            "scale_attn_inner": True,
            "num_register_tokens": 0,
        },
        "_kw_requires_import": [],
    }
    plans["pretrain_info"] = {
        "checkpoint_path": str(weights),
        "pt_num_in_channels": 1,
        "pt_used_patchsize": [192, 192, 192],
        "key_to_encoder": "eva",
        "key_to_stem": "down_projection",
        "keys_to_in_proj": ["down_projection.proj"],
        "key_to_lpe": "eva.pos_embed",
    }
    plans_file.write_text(json.dumps(plans, indent=2) + "\n")

    split_file = preprocessed / "splits_final.json"
    if not split_file.is_file():
        case_ids = sorted(label.name.removesuffix(".nii.gz") for label in (raw_dataset / "labelsTr").glob("*.nii.gz"))
        splits = generate_crossval_split(case_ids, seed=12345, n_splits=5)
        split_file.write_text(json.dumps(splits, indent=2) + "\n")

    subprocess.run(
        ["nnUNetv2_preprocess", "-d", "220", "-plans_name", PLANS, "-c", CONFIGURATION, "-np", str(processes)],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Download and preprocess KiTS23 for COLIPRI-CRM fine-tuning.")
    parser.add_argument("stage", choices=("download", "images", "weights", "preprocess"))
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")))
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()

    data_root = args.data_root.expanduser().resolve()
    repository = data_root / "kits23"
    weights = data_root / "weights" / "model.safetensors"
    if args.stage in ("download", "weights"):
        download_weights(weights)
    if args.stage in ("download", "images"):
        download_kits(repository, args.download_workers)
    if args.stage == "preprocess":
        os.environ.setdefault("nnUNet_raw", str(data_root / "nnUNet_raw"))
        os.environ.setdefault("nnUNet_preprocessed", str(data_root / "nnUNet_preprocessed"))
        prepare_dataset(repository / "dataset", weights, args.processes)


if __name__ == "__main__":
    main()
