"""Preprocess KiTS23 from raw CT with fold-0 training-only CT normalization."""
import argparse
import json
import os
from pathlib import Path
import shutil
from time import perf_counter

DATASET = "Dataset220_KiTS2023"
PLANS = "COLIPRIPlans"
CONFIG = "3d_fullres"
EXPERIMENTS = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify", action="store_true", help="Verify the existing fold-0 dataset and raw CT replay")
    args = parser.parse_args()
    root = Path(args.data_root).resolve()
    source = root / "nnUNet_preprocessed" / DATASET
    output = EXPERIMENTS / "fold0-data"
    stage = output / ".preparing"
    target = stage / DATASET
    os.environ.update(
        nnUNet_raw=str(root / "nnUNet_raw"), nnUNet_preprocessed=str(output if args.verify else stage),
        nnUNet_def_n_proc=str(args.workers), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1", ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1",
    )
    if args.verify:
        validate(output / DATASET, source, root / "nnUNet_raw" / DATASET)
        return
    if (output / DATASET).exists():
        raise SystemExit(f"Prepared dataset already exists at {output / DATASET}")
    if target.exists():
        raise SystemExit(f"An earlier build exists at {target}; inspect it before starting a new build.")

    from nnunetv2.experiment_planning.plan_and_preprocess_api import preprocess_dataset

    started = perf_counter()
    audit = json.loads((EXPERIMENTS / "score-audit/normalization.json").read_text())
    plans = json.loads((source / f"{PLANS}.json").read_text())
    channel = plans["foreground_intensity_properties_per_channel"]["0"]
    for key, value in audit["full_development"].items():
        if abs(channel[key] - value) > 0.001:
            raise ValueError(f"Historical plans and normalization audit disagree for {key}")
    channel.update(audit["train_only"])
    target.mkdir(parents=True)
    for name in ("dataset.json", "splits_final.json", "dataset_fingerprint.json"):
        shutil.copyfile(source / name, target / name)
    (target / f"{PLANS}.json").write_text(json.dumps(plans, indent=2) + "\n")
    print(f"Using {args.workers} workers, normalization {audit['train_only']}", flush=True)
    preprocess_dataset(220, PLANS, [CONFIG], [args.workers])
    validate(target, source, root / "nnUNet_raw" / DATASET)
    target.rename(output / DATASET)
    stage.rmdir()
    print(f"Prepared {output} in {perf_counter() - started:.2f} s", flush=True)


def validate(target, source, raw):
    import numpy as np
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    config = f"{PLANS}_{CONFIG}"
    audit = json.loads((EXPERIMENTS / "score-audit/normalization.json").read_text())
    reference = json.loads((source / f"{PLANS}.json").read_text())
    reference["foreground_intensity_properties_per_channel"]["0"].update(audit["train_only"])
    if reference != json.loads((target / f"{PLANS}.json").read_text()):
        raise ValueError("Fold-0 plans differ outside the four fitted CT statistics")
    for name in ("dataset.json", "dataset_fingerprint.json", "splits_final.json"):
        if (source / name).read_bytes() != (target / name).read_bytes():
            raise ValueError(f"{name} differs from baseline")
    splits = json.loads((target / "splits_final.json").read_text())[0]
    cases = set(splits["train"]) | set(splits["val"])
    if (len(splits["train"]), len(splits["val"]), len(cases)) != (391, 98, 489):
        raise ValueError("Unexpected fold-0 split")
    for pattern in ("case_*.pkl", "case_*_seg.b2nd", "case_?????.b2nd"):
        names = {f.name.split('.')[0].removesuffix('_seg') for f in (target / config).glob(pattern)}
        if names != cases:
            raise ValueError(f"Incomplete case set for {pattern}")
    if {p.name.removesuffix(".nii.gz") for p in (target / "gt_segmentations").glob("*.nii.gz")} != cases:
        raise ValueError("Ground truths differ from fold membership")
    sampling = json.loads((target / config / "fg_sampling/meta.json").read_text())
    if set(sampling["identifiers"]) != cases or len(sampling["identifiers"]) != len(cases):
        raise ValueError("Foreground sampling store differs from fold membership")
    plans = PlansManager(str(target / f"{PLANS}.json"))
    cfg = plans.get_configuration(CONFIG)
    preprocessor = cfg.preprocessor_class(verbose=False)
    old = nnUNetDatasetBlosc2(str(source / config))
    new = nnUNetDatasetBlosc2(str(target / config))
    location_count = 0
    for case in sorted(cases):
        regions = old.foreground_locations.eligible_classes(case)
        if regions != new.foreground_locations.eligible_classes(case):
            raise ValueError(f"Foreground classes changed for {case}")
        for region in regions:
            coordinates = new.foreground_locations.all_locations(case, region)
            np.testing.assert_array_equal(coordinates, old.foreground_locations.all_locations(case, region))
            location_count += len(coordinates)
    print(f"Matched {location_count} foreground coordinates across {len(cases)} cases", flush=True)
    for subset in ("train", "val"):
        case = sorted(splits[subset])[0]
        data, seg, _ = new.load_case(case)
        base, base_seg, _ = old.load_case(case)
        arr, labels = data[:], seg[:]
        raw_image, raw_seg, _ = preprocessor.run_case(
            [str(raw / "imagesTr" / f"{case}_0000.nii.gz")], str(raw / "labelsTr" / f"{case}.nii.gz"),
            plans, cfg, str(target / "dataset.json"),
        )
        np.testing.assert_array_equal(arr, raw_image)
        np.testing.assert_array_equal(labels, raw_seg)
        if arr.shape != base.shape or not np.isfinite(arr).all() or not np.array_equal(labels, base_seg[:]):
            raise ValueError(f"Image grid, intensities or labels invalid for {case}")
        delta = float(np.max(np.abs(arr - base[:])))
        if delta == 0:
            raise ValueError(f"Expected CT normalization to change {case}")
        print(f"{subset} {case}: raw replay exact, {arr.shape}, labels {np.unique(labels).tolist()}, "
              f"max |delta| {delta:.8f}", flush=True)


if __name__ == "__main__":
    main()
