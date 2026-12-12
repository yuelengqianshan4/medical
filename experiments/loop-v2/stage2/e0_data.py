"""Locked KiTS23 fold-0 cohorts for the Stage-2 representation probes."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import blosc2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "infra"))
from data_stage import DATASET, resolve_data_dir

BASE = Path("/data2/primus-baseline")
INDEX = BASE / "loop-v2/stage1/fg_atomic_v1"
CLINICAL = BASE / "kits23/dataset/kits23.json"
SIDE, SEED = 160, 17
CLASS = {"kidney": 1, "tumor": 2, "cyst": 3, "background": 0}


def crop_slices(shape, center):
    starts = np.asarray(center, dtype=int) - SIDE // 2
    ends = starts + SIDE
    limits = np.asarray(shape)
    slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(np.maximum(starts, 0), np.minimum(ends, limits)))
    pads = [(int(max(0, -a)), int(max(0, b-n))) for a, b, n in zip(starts, ends, shape)]
    return starts.tolist(), slices, pads


def image_crop(image, slices, pads):
    patch = np.asarray(image[(0,) + slices], dtype=np.float32)
    if any(a or b for a, b in pads):
        patch = np.pad(patch, pads, mode="constant")
    if patch.shape != (SIDE,) * 3:
        raise ValueError(f"Unexpected crop shape {patch.shape}")
    return np.ascontiguousarray(patch)


def candidate_order(points, forbidden, shape):
    # Rank candidates using existing foreground indices on a coarse grid.
    # Full-resolution GT then decides whether a proposed cube is admissible.
    grid = (np.array(shape) + 7) // 8
    counts = np.zeros(grid, dtype=np.int32)
    coords = tuple(np.asarray(i) // 8 for i in np.unravel_index(forbidden, shape))
    np.add.at(counts, coords, 1)
    prefix = np.pad(counts, ((1,0),(1,0),(1,0))).cumsum(0).cumsum(1).cumsum(2)
    a,b,c = np.maximum(points - SIDE//2, 0).T // 8
    x,y,z = np.minimum((points + SIDE//2 + 7)//8, grid).T
    total = (prefix[x,y,z]-prefix[a,y,z]-prefix[x,b,z]-prefix[x,y,c]
             +prefix[a,b,z]+prefix[a,y,c]+prefix[x,b,c]-prefix[a,b,c])
    return points[np.argsort(total, kind="stable")]


def clinical_labels(row, counts):
    subtype = row["tumor_histologic_subtype"]
    grade = str(row["tumor_isup_grade"])
    return {"cyst": int(counts[2] > 0),
            "ccrcc": None if subtype in (None, "", "na") else int(subtype == "clear_cell_rcc"),
            "isup_high": int(grade in ("3", "4")) if grade in ("1", "2", "3", "4") else None}


def case_records(entry, data, bounds):
    case, split, clinical = entry
    with np.load(INDEX/(case+".npz"), allow_pickle=False) as bank:
        shape = tuple(map(int, bank["shape"]))
        counts = bank["voxel_counts"]
        selected = {name: bank[str(code)] for name, code in CLASS.items() if code and (name=="tumor" or split=="val")}
    image = blosc2.open(str(data/(case+".b2nd")), mode="r", dparams={"nthreads":1})
    label = blosc2.open(str(data/(case+"_seg.b2nd")), mode="r", dparams={"nthreads":1})
    if tuple(image.shape[1:]) != shape or tuple(label.shape[1:]) != shape:
        raise ValueError(f"GT index shape disagrees with CT or mask: {case}")
    rows, patches, omitted = [], [], []
    keys = ("tumor",) if split=="train" else ("tumor","cyst","kidney","background")
    # Validation uses each CT and GT for up to four different regions.
    if split=="val":
        image = np.asarray(image[:])
        label = np.asarray(label[:])
    labels = clinical_labels(clinical, counts) if split=="train" else {}
    for name in keys:
        code = CLASS[name]
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(case[5:]), code]))
        if name=="background":
            # Soft tissue excludes clipped air and the zero padding beyond the volume.
            ct = image[0, ::8, ::8, ::8]
            seg = label[0, ::8, ::8, ::8]
            coords = np.argwhere((ct>=bounds[0]) & (ct<=bounds[1]) & (seg==0)) * 8
            if len(coords):
                coords = coords[rng.choice(len(coords), min(512,len(coords)), replace=False)]
                coords = candidate_order(coords, np.concatenate(list(selected.values())), shape)
        else:
            locations = selected[name]
            n = min(192,len(locations)) if name=="kidney" else min(1,len(locations))
            chosen = rng.choice(locations, size=n, replace=False)
            coords = np.column_stack(np.unravel_index(chosen,shape))
            if name=="kidney" and n:
                coords = candidate_order(coords, np.concatenate([selected["tumor"],selected["cyst"]]), shape)
        for center in coords:
            start, slices, pads = crop_slices(shape, center)
            if int(label[(0,)+tuple(map(int,center))]) != code:
                raise ValueError(f"Wrong indexed central label: {case}, {name}")
            mask = np.asarray(label[(0,)+slices])
            if name in ("kidney","background"):
                if mask.size < 0.45 * SIDE**3:
                    continue
                if int(mask.max()) > (1 if name=="kidney" else 0):
                    continue
            if split=="val":
                # Only the three KiTS foreground labels are counted; ignore padding.
                fg_counts = [int(np.count_nonzero(mask==k)) for k in (1,2,3)]
            else:
                fg_counts = None
            rows.append({"case":case,"split":split,"category":name,"center":list(map(int,center)),
                         "start":start,"valid_voxels":int(mask.size),"foreground_voxels":fg_counts,
                         "clinical":labels})
            patches.append(image_crop(image, slices, pads))
            break
        else:
            omitted.append({"case":case,"category":name,
                            "reason":"class_absent" if name!="background" and not len(selected[name]) else
                                     "no_admissible_center_in_fixed_candidate_set"})
    return rows,patches,omitted


def cohorts():
    data = Path(resolve_data_dir()).resolve()
    if not data.is_relative_to("/dev/shm/loop_v2_kits23"):
        raise ValueError("Published RAM-stage input required")
    fold = json.loads((DATASET/"splits_final.json").read_text())[0]
    train, val = set(fold["train"]), set(fold["val"])
    if len(train)!=391 or len(val)!=98 or train & val:
        raise ValueError("Unexpected KiTS23 split")
    rows = {x["case_id"]:x for x in json.loads(CLINICAL.read_text())}
    if not (train|val)<=rows.keys():
        raise ValueError("Incomplete clinical case index")
    stats = json.loads((DATASET/"COLIPRIPlans.json").read_text())["foreground_intensity_properties_per_channel"]["0"]
    bounds = [(x-stats["mean"])/stats["std"] for x in (-35,200)]
    # The 98 held-out patients' subtype/grade fields are never used.
    items = [(case,"train",rows[case]) for case in sorted(train)] + [(case,"val",None) for case in sorted(val)]
    return data,bounds,items


def produce(data,bounds,items):
    it = iter(items)
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = deque()
        for _ in range(8):
            entry=next(it,None)
            if entry is not None:
                pending.append(pool.submit(case_records,entry,data,bounds))
        while pending:
            value=pending.popleft().result()
            entry=next(it,None)
            if entry is not None:
                pending.append(pool.submit(case_records,entry,data,bounds))
            yield value
