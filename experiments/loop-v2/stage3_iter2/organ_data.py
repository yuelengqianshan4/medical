"""Prepare RAS+ MSD volumes and one immutable 8,000-crop stream per organ."""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
from iter2_runtime import io_slot, setup_paths

setup_paths()

import numpy as np
from transfer_data import bounds, patch, windows, write_json


BASE = Path("/data2/primus-baseline/loop-v2")
OUT = BASE / "stage3-iter2"
SEED, WIDTH, BATCH, UPDATES = 17, 160, 8, 1000


@dataclass(frozen=True)
class Study:
    key: str
    dataset: str
    output: str
    spacing: tuple
    patients: int
    val_size: int
    regions: tuple

    @property
    def cache(self):
        return OUT / "preprocess" / self.key

    @property
    def root(self):
        return BASE / "datasets" / self.dataset


STUDIES = {
    "lung": Study("lung", "Task06_Lung", "Lung_v2", (1.25, 1.25, 1.25), 63, 13, ("tumor",)),
    "hepatic": Study("hepatic", "Task08_HepaticVessel", "Hepatic", (1.5, 1.5, 2.5), 303, 61,
                     ("vessel_and_tumor", "tumor")),
}


def patient_split(study):
    manifest = json.loads((study.root / "dataset.json").read_text())
    files = {}
    for row in manifest["training"]:
        image, mask = (study.root / row[k] for k in ("image", "label"))
        case = image.name.removesuffix(".nii.gz")
        if image.name != mask.name or case in files or not (image.is_file() and mask.is_file()):
            raise ValueError(f"Incomplete or duplicate labeled pair for {case}")
        files[case] = image, mask
    if len(files) != study.patients or len(files) != manifest["numTraining"]:
        raise ValueError(f"Expected {study.patients} patients for {study.dataset}, found {len(files)}")
    order = np.random.default_rng(SEED).permutation(sorted(files)).tolist()
    train, val = sorted(order[:-study.val_size]), sorted(order[-study.val_size:])
    return files, train, val


def atomic_array(path, array):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as file:
        np.save(file, array, allow_pickle=False)
    tmp.replace(path)


def validate_case(study, case, inputs):
    directory = study.cache / case
    meta = json.loads((directory / "geometry.json").read_text())
    if (meta["target_spacing_mm"] != list(study.spacing)
            or meta["source_files"] != [str(p) for p in inputs]
            or meta["source_bytes"] != [p.stat().st_size for p in inputs]):
        raise ValueError(f"Stale geometry receipt for {case}")
    shape = tuple(meta["shape"])
    expected = {"ct": (shape, np.float16), "mask": (shape, np.uint8)}
    for label in range(1, len(study.regions) + 1):
        count = meta["label_voxels"][str(label)]
        expected[f"label{label}"] = ((count,), np.int32)
    for kind, (dims, dtype) in expected.items():
        array = np.load(directory / f"{kind}.npy", mmap_mode="r", allow_pickle=False)
        if array.shape != dims or array.dtype != dtype:
            raise ValueError(f"Incorrect shape or dtype in {case}/{kind}.npy")
    return meta


def prepare_case(study, case, inputs):
    import nibabel as nib
    from nibabel.processing import resample_from_to

    directory = study.cache / case
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "geometry.json").exists():
        return validate_case(study, case, inputs)
    image_path, label_path = inputs
    ct = nib.as_closest_canonical(nib.load(image_path))
    mask = nib.as_closest_canonical(nib.load(label_path))
    # Two hepatic headers round the R/A origins by 0.000488 mm and voxel sizes by <1e-6 mm.
    # Keep both source affines for resampling, and score on the exact native label affine.
    if (len(ct.shape) != 3 or ct.shape != mask.shape
            or not np.allclose(ct.affine[:3, :3], mask.affine[:3, :3], atol=1e-5, rtol=0)
            or not np.allclose(ct.affine[:3, 3], mask.affine[:3, 3], atol=1e-3, rtol=0)
            or nib.aff2axcodes(ct.affine) != ("R", "A", "S")):
        raise ValueError(f"Native CT/label geometry mismatch for {case}")
    old_spacing = nib.affines.voxel_sizes(ct.affine)
    spacing = np.asarray(study.spacing)
    direction = ct.affine[:3, :3] / old_spacing
    shape = np.maximum(1, np.ceil(np.asarray(ct.shape) * old_spacing / spacing).astype(int))
    affine = ct.affine.copy()
    affine[:3, :3] = direction * spacing
    affine[:3, 3] += direction @ ((spacing - old_spacing) / 2)
    target = tuple(map(int, shape)), affine
    float_ct = nib.Nifti1Image(ct.get_fdata(dtype=np.float32), ct.affine)
    image = np.asarray(resample_from_to(float_ct, target, order=1, cval=-1000).dataobj)
    if not np.isfinite(image).all():
        raise ValueError(f"Non-finite HU values for {case}")
    np.clip(image, -1000, 1000, out=image)
    image /= 1000
    atomic_array(directory / "ct.npy", image.astype(np.float16))
    del ct, float_ct, image
    labels = np.asarray(resample_from_to(mask, target, order=0, cval=0).dataobj)
    label_ids = tuple(range(1, len(study.regions) + 1))
    label_map = labels.astype(np.uint8)
    if not np.array_equal(label_map, labels) or label_map.max() > max(label_ids):
        raise ValueError(f"Invalid resampled label values for {case}")
    if label_map.size > np.iinfo(np.int32).max:
        raise ValueError(f"Flat offsets exceed int32 for {case}")
    atomic_array(directory / "mask.npy", label_map)
    counts = {}
    for label in label_ids:
        indices = np.flatnonzero(label_map == label).astype(np.int32)
        counts[str(label)] = int(indices.size)
        atomic_array(directory / f"label{label}.npy", indices)
    meta = dict(case=case, shape=shape.tolist(), affine=affine.tolist(), target_spacing_mm=list(study.spacing),
                native_ras_shape=list(mask.shape), native_ras_affine=mask.affine.tolist(),
                native_spacing_mm=nib.affines.voxel_sizes(mask.affine).tolist(), native_mask_file=str(label_path),
                source_files=[str(p) for p in inputs], source_bytes=[p.stat().st_size for p in inputs],
                label_voxels=counts)
    write_json(directory / "geometry.json", meta)
    return validate_case(study, case, inputs)


@lru_cache(maxsize=192)
def volume(study, case, kind):
    return np.load(study.cache / case / f"{kind}.npy", mmap_mode="r", allow_pickle=False)


def build_plan(study, train, metadata):
    rng = np.random.default_rng(SEED)
    shape = {case: np.asarray(metadata[case]["shape"]) for case in train}
    eligible = {label: [c for c in train if metadata[c]["label_voxels"][str(label)] > 0]
                for label in range(1, len(study.regions) + 1)}
    if not all(eligible.values()):
        raise ValueError("A prescribed forcing stratum is empty after resampling")
    schedule = (0, 1) if study.key == "lung" else (0, 1, 0, 2)
    rows = []
    for index in range(UPDATES * BATCH):
        forced = schedule[index % len(schedule)]
        case = str(rng.choice(eligible[forced] if forced else train))
        dims = shape[case]
        if forced:
            points = volume(study, case, f"label{forced}")
            point = np.asarray(np.unravel_index(points[rng.integers(len(points))], dims))
            start = np.clip(point - rng.integers(WIDTH, size=3), 0, np.maximum(0, dims - WIDTH))
        else:
            start = rng.integers(0, np.maximum(1, dims - WIDTH + 1))
        start = np.where(dims < WIDTH, -((WIDTH - dims) // 2), start)
        flips = rng.integers(2, size=3).tolist()
        rows.append((case, start.tolist(), forced, flips))
    return rows


def stream_hash(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def load_stream(study):
    receipt = json.loads((study.cache / "complete.json").read_text())
    rows = json.loads((study.cache / "patches.json").read_text())
    validate_stream(study, receipt, rows)
    return receipt, rows


def validate_stream(study, receipt, rows):
    _, train, val = patient_split(study)
    expected = [4000, 4000] if study.key == "lung" else [4000, 2000, 2000]
    counts = np.bincount([row[2] for row in rows], minlength=len(expected)).tolist()
    if (receipt["status"] != "complete" or len(rows) != UPDATES * BATCH or counts != expected
            or stream_hash(rows) != receipt["stream_sha256"] or receipt["train_cases"] != train
            or receipt["val_cases"] != val or not {r[0] for r in rows}.issubset(train)):
        raise ValueError(f"{study.dataset} training stream does not match its preparation receipt")


def read_patches(study, rows):
    inputs = np.empty((len(rows), 1, WIDTH, WIDTH, WIDTH), dtype=np.float16)
    labels = np.empty(inputs.shape, dtype=np.uint8)
    for i, (case, start, forced, flips) in enumerate(rows):
        orient = tuple(slice(None, None, -1 if f else 1) for f in flips)
        inputs[i, 0] = patch(volume(study, case, "ct"), start, WIDTH, -1)[orient]
        labels[i, 0] = patch(volume(study, case, "mask"), start, WIDTH, 0)[orient]
        if forced and not np.any(labels[i, 0] == forced):
            raise ValueError(f"Lost forced label {forced} in {case} at {start}")
    return inputs, labels


def read_windows(study, entries, with_labels=False):
    shape = (len(entries), 1, WIDTH, WIDTH, WIDTH)
    inputs = np.empty(shape, dtype=np.float16)
    labels = np.empty(shape, dtype=np.uint8) if with_labels else None
    for i, (case, start) in enumerate(entries):
        inputs[i, 0] = patch(volume(study, case, "ct"), start, WIDTH, -1)
        if with_labels:
            labels[i, 0] = patch(volume(study, case, "mask"), start, WIDTH, 0)
    return inputs, labels


def prepare(study):
    with io_slot():
        files, train, val = patient_split(study)
    metadata = {}
    def prepare_one(case):
        with io_slot():
            return case, prepare_case(study, case, files[case])

    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, (case, meta) in enumerate(pool.map(prepare_one, sorted(files)), 1):
            metadata[case] = meta
            if i % 10 == 0 or i == len(files):
                print(f"{study.dataset}: {i}/{len(files)} volumes verified", flush=True)
    with io_slot():
        rows = build_plan(study, train, metadata)
        write_json(study.cache / "patches.json", rows)
        receipt = dict(status="complete", task=study.dataset, target_spacing_mm=list(study.spacing),
                       orientation="RAS+", interpolation={"ct": "linear", "mask": "nearest"},
                       hu_clip=[-1000, 1000], hu_divisor=1000, seed=SEED,
                       train_cases=train, val_cases=val, verified_cases=len(metadata), resample_workers=2,
                       stream_sha256=stream_hash(rows), patch_count=len(rows),
                       forcing_label_counts=np.bincount([r[2] for r in rows]).tolist(),
                       validation_windows=sum(len(windows(metadata[c]["shape"])) for c in val))
        validate_stream(study, receipt, rows)
        write_json(study.cache / "complete.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=STUDIES)
    prepare(STUDIES[parser.parse_args().task])
