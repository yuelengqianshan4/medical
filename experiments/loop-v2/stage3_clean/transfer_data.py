"""Patient-matched Task06 data, native COLIPRI spatial preprocessing, and patch selection."""
import fcntl
import hashlib
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

BASE = Path("/data2/primus-baseline/loop-v2")
OUT = BASE / "stage3-clean/Wave2"
LUNG = BASE / "datasets/Task06_Lung"
CACHE = OUT / "Task06_RAS_2mm_v1"
NODULE = BASE / "datasets/nodulemnist3d_64.npz"
SEED = 17


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def patient_split(root=LUNG):
    manifest = json.loads((root / "dataset.json").read_text())
    files = {}
    for row in manifest["training"]:
        image, mask = (root / row[key] for key in ("image", "label"))
        case = image.name.removesuffix(".nii.gz")
        if image.name != mask.name or case in files or not (image.is_file() and mask.is_file()):
            raise ValueError(f"Incomplete or duplicate Task06 image/mask pair for {case}")
        files[case] = (image, mask)
    if len(files) != manifest["numTraining"] or len(files) not in (63, 64):
        raise ValueError(f"Unexpected Task06 labeled cohort: {len(files)}")
    shuffled = np.random.default_rng(SEED).permutation(sorted(files)).tolist()
    return files, sorted(shuffled[:-13]), sorted(shuffled[-13:])


def prepare_case(item):
    import nibabel as nib
    from nibabel.processing import resample_from_to

    case, (ct_file, mask_file) = item
    directory = CACHE / case
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / "geometry.json").is_file():
            return
        ct = nib.as_closest_canonical(nib.load(ct_file))
        mask = nib.as_closest_canonical(nib.load(mask_file))
        if ct.shape != mask.shape or not np.allclose(ct.affine, mask.affine, atol=1e-4):
            raise ValueError(f"Native CT/label geometry mismatch for {case}")
        spacing = nib.affines.voxel_sizes(ct.affine)
        # TorchIO Resample uses ceil(shape * spacing / target_spacing) and anchors
        # the new voxel at half the spacing difference from the original origin.
        shape = np.maximum(1, np.ceil(np.asarray(ct.shape) * spacing / 2).astype(int))
        direction = ct.affine[:3, :3] / spacing
        affine = ct.affine.copy()
        affine[:3, :3] = direction * 2
        affine[:3, 3] += direction @ ((2 - spacing) / 2)
        target = tuple(shape.tolist()), affine
        ct_float = nib.Nifti1Image(ct.get_fdata(dtype=np.float32), ct.affine)
        image = np.asarray(resample_from_to(ct_float, target, order=1, cval=-1000).dataobj)
        labels = np.asarray(resample_from_to(mask, target, order=0, cval=0).dataobj) > 0
        if not np.isfinite(image).all():
            raise ValueError(f"Nonfinite CT values in {case}")
        np.clip(image, -1000, 1000, out=image)
        image /= 1000
        np.save(directory / "ct.npy", image.astype(np.float16), allow_pickle=False)
        np.save(directory / "mask.npy", labels.astype(np.uint8), allow_pickle=False)
        np.save(directory / "fg.npy", np.flatnonzero(labels).astype(np.int32), allow_pickle=False)
        write_json(directory / "geometry.json", {"shape": shape.tolist(), "affine": affine.tolist(),
                   "native_ras_shape": list(ct.shape), "native_ras_affine": ct.affine.tolist(),
                   "native_spacing_mm": spacing.tolist(), "native_mask_file": str(mask_file)})


def prepare(files):
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(prepare_case, files.items()))


@lru_cache(maxsize=256)
def volume(case, kind):
    return np.load(CACHE / case / f"{kind}.npy", mmap_mode="r", allow_pickle=False)


def bounds(shape, start, width):
    lo, hi = np.maximum(0, start), np.minimum(shape, np.asarray(start) + width)
    src = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    dst = tuple(slice(int(a-s), int(b-s)) for a, b, s in zip(lo, hi, start))
    return src, dst


def patch(array, start, width, fill):
    src, dst = bounds(array.shape, start, width)
    out = np.full((width,) * 3, fill, dtype=array.dtype)
    out[dst] = array[src]
    return out


def windows(shape, width=160):
    # A symmetrical offset for short axes keeps padded inference aligned with training.
    axes = []
    for n in shape:
        if n <= width:
            axes.append([-(int(width-n)//2)])
        else:
            count = int(np.ceil((n-width)/(width/2))) + 1
            axes.append(np.linspace(0,n-width,count).round().astype(int).tolist())
    return list(itertools.product(*axes))


def plan(train, steps=1500, batch=4):
    rng = np.random.default_rng(SEED)
    shape = {c: np.asarray(volume(c, "ct").shape) for c in train}
    fg = {c: volume(c, "fg") for c in train}
    positive = [c for c in train if len(fg[c])]
    if not positive:
        raise ValueError("No foreground survives nearest-neighbor resampling of the training split")
    rows = []
    for i in range(steps * batch):
        forced = ((i+1)*33 // 100) > (i*33 // 100)
        case = str(rng.choice(positive if forced else train))
        dims = shape[case]
        if forced:
            center = np.asarray(np.unravel_index(rng.choice(fg[case]), dims))
            start = np.clip(center-rng.integers(0,160,size=3), 0, np.maximum(0,dims-160))
        else:
            start = rng.integers(0, np.maximum(1, dims-159))
        start = np.where(dims < 160, -((160-dims)//2), start)
        flips = tuple(bool(x) for x in rng.integers(0,2,size=3))
        rows.append((case, tuple(int(x) for x in start), forced, flips))
    return rows


def paired_crops(case):
    """Find lungs with and without annotated cancer, matched for padding and lung content."""
    image = volume(case, "ct")
    mask = volume(case, "mask")
    fg = volume(case, "fg")
    if not len(fg):
        return [], "No resampled lesion voxels"
    dims = np.array(image.shape)
    # Plausible chest centers sampled within the volume, including both lungs.
    seed = int.from_bytes(hashlib.sha256(case.encode()).digest()[:4], "little")
    rng = np.random.default_rng([SEED, seed])
    centers = rng.integers(0, dims, size=(800, 3))
    lesion_center = np.asarray(np.unravel_index(fg[len(fg)//2], dims))
    centers = np.vstack((lesion_center, centers))
    field = 192
    # Bounding-box integral over the actual, unpadded lesion mask.
    integral = np.pad(np.asarray(mask,dtype=np.int32), ((1,0),)*3)
    for axis in range(3):
        np.cumsum(integral, axis=axis, dtype=np.int32, out=integral)
    positive, negative = [], []
    start = centers - field//2
    lo, hi = np.maximum(start,0), np.minimum(start+field,dims)
    a,b,c = lo.T
    x,y,z = hi.T
    count = (integral[x,y,z]-integral[a,y,z]-integral[x,b,z]-integral[x,y,c]+
             integral[a,b,z]+integral[a,y,c]+integral[x,b,c]-integral[a,b,c])
    for coord, low, high, hits in zip(start, lo, hi, count):
        valid = np.prod(high-low)/float(field**3)
        if valid < .45 or (0 < hits < .5*len(fg)):
            continue
        coarse = image[tuple(slice(i,j,8) for i,j in zip(low,high))]
        lung = float(((coarse>-.95) & (coarse<-.40)).mean())
        if lung < .05:
            continue
        dst = positive if hits else negative
        dst.append((coord.tolist(), float(valid), lung, int(hits)))
    if not positive or not negative:
        return [], "No eligible matched 192-cubed pair"
    p = np.array([v[1:3] for v in positive])
    n = np.array([v[1:3] for v in negative])
    gaps = np.abs(p[:,None,:]-n[None,:,:])
    cost = gaps[:,:,0]*2 + gaps[:,:,1]
    cost[(gaps[:,:,0]>.12) | (gaps[:,:,1]>.15)] = np.inf
    if not np.isfinite(cost).any():
        return [], "No pair within 0.12 valid-FOV and 0.15 lung-fraction calipers"
    i,j = np.unravel_index(cost.argmin(),cost.shape)
    return [dict(case=case, label=label, start=v[0], valid_fraction=v[1], lung_fraction=v[2],
                 lesion_voxels=v[3]) for label,v in ((1,positive[i]),(0,negative[j]))], None
