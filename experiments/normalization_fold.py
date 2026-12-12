"""Measure the validation fold's contribution to KiTS23 CT normalization."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from acvl_utils.cropping_and_padding.bounding_boxes import bounding_box_to_slice
from nnunetv2.experiment_planning.dataset_fingerprint.fingerprint_extractor import DatasetFingerprintExtractor
from nnunetv2.imageio.reader_writer_registry import determine_reader_writer_from_dataset_json
from nnunetv2.preprocessing.cropping.cropping import get_nonzero_bbox


def sample_case(task):
    raw, case, reader_class, count = task
    reader = reader_class()
    image, _ = reader.read_images([str(raw / "imagesTr" / f"{case}_0000.nii.gz")])
    label, _ = reader.read_seg(str(raw / "labelsTr" / f"{case}.nii.gz"))
    # The fingerprint samples labels > 0. crop_to_nonzero only relabels background
    # inside this box, so its hole-filled background mask is unnecessary here.
    box = (slice(None), *bounding_box_to_slice(get_nonzero_bbox(image)))
    samples, _ = DatasetFingerprintExtractor.collect_foreground_intensities(
        label[box], image[box], num_samples=count,
    )
    return samples[0]


def statistics(samples):
    values = np.concatenate(samples)
    lower, upper = np.percentile(values, [0.5, 99.5])
    return {"mean": float(values.mean()), "std": float(values.std()),
            "percentile_00_5": float(lower), "percentile_99_5": float(upper)}


def normalize(hu, settings):
    clipped = np.clip(hu, settings["percentile_00_5"], settings["percentile_99_5"])
    return (clipped - settings["mean"]) / settings["std"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("PRIMUS_DATA_ROOT", "/data2/primus-baseline")))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    dataset = "Dataset220_KiTS2023"
    raw = args.data_root / "nnUNet_raw" / dataset
    prep = args.data_root / "nnUNet_preprocessed" / dataset
    split = json.loads((prep / "splits_final.json").read_text())[0]
    train = set(split["train"])
    cases = sorted(split["train"] + split["val"])
    if len(train) != 391 or len(set(cases)) != len(cases) or len(cases) != 489:
        raise ValueError("Expected disjoint fold 0 KiTS23 training and validation cases")
    dataset_json = json.loads((raw / "dataset.json").read_text())
    reader = determine_reader_writer_from_dataset_json(dataset_json)
    # Upstream budgets 100 million samples in total and seeds each case with 1234.
    per_full = 100_000_000 // len(cases)
    per_train = 100_000_000 // len(train)
    tasks = [(raw, case, reader, per_train if case in train else per_full) for case in cases]
    case_samples = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (case, samples) in enumerate(zip(cases, pool.map(sample_case, tasks)), 1):
            case_samples[case] = samples
            if i % 50 == 0:
                print(f"Sampled {i}/{len(cases)} CT volumes", flush=True)
    all_stats = statistics([s[:per_full] for s in case_samples.values()])
    train_stats = statistics([case_samples[case] for case in sorted(train)])
    matched_stats = statistics([case_samples[case][:per_full] for case in sorted(train)])
    archived = json.loads((prep / "dataset_fingerprint.json").read_text())
    archived = archived["foreground_intensity_properties_per_channel"]["0"]
    for key, value in all_stats.items():
        # Input ordering in a float32 mean/std can change the last few digits.
        np.testing.assert_allclose(value, archived[key], atol=0.001, rtol=0)
    hu = sorted({stats[key] for stats in [train_stats, all_stats]
                 for key in ["percentile_00_5", "percentile_99_5"]})
    # Both maps are clipped piecewise-linear functions, so these knots bound
    # the difference over the entire real-valued HU range.
    delta = normalize(hu, train_stats) - normalize(hu, all_stats)
    result = {
        "fold": 0, "training_cases": len(train), "validation_cases": len(split["val"]),
        "workers": args.workers, "sampling_seed_per_case": 1234,
        "samples_per_case_full": per_full, "samples_per_case_train_only": per_train,
        "full_development": all_stats, "train_only": train_stats,
        "train_only_matched_samples_per_case": matched_stats,
        "max_abs_change_in_normalized_intensity": float(np.abs(delta).max()),
        "seconds": perf_counter() - started,
    }
    output = json.dumps(result, indent=2, allow_nan=False)
    args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
