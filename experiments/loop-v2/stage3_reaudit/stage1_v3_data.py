"""Image-only, patient-locked Stage-I v3 CT stream and raw-volume leakage audit."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

DATA = Path("/data2/primus-baseline")
BASE = DATA / "loop-v2"
ROOT = BASE / "stage3-reaudit"
OUT = ROOT / "stage1_v3"
CACHE = ROOT / "cache/stage1_v3_ct"
CANDIDATE_PAUSE = BASE / "locks/PAUSE_IO"
SPLIT = DATA / "nnUNet_preprocessed/Dataset220_KiTS2023/splits_final.json"
CT_CATALOG = ROOT / "ctrate_source_manifest.json"
COUNTS = {"kits": (391, 98), "hepatic": (242, 61), "lung": (50, 13)}
WIDTH, SLOTS, SEED = 160, 16000, 17
PROTOCOL = "ras2mm-physical-hu-linear-uniform-body-center-v1"


def pause_io():
    while CANDIDATE_PAUSE.exists():
        time.sleep(1)


def atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".partial") as out:
        json.dump(payload, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
        name = out.name
    os.replace(name, path)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            pause_io()
            block = stream.read(8 << 20)
            if not block:
                return h.hexdigest()
            h.update(block)


def compact_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def train_manifest_sha(rows):
    return compact_sha(sorted((r["task"],r["patient_id"],r["sha256"])
                              for r in rows if r["split"]=="train"))


def local_patients():
    kits = read(SPLIT)[0]
    cohorts = {}
    for split in ("train", "val"):
        cohorts[("kits", split)] = {
            k: DATA / "kits23/dataset" / k / "imaging.nii.gz" for k in kits[split]}
    for task, directory, prefix in (("lung", "Task06_Lung", "lung_"),
                                    ("hepatic", "Task08_HepaticVessel", "hepaticvessel_")):
        images = {p.name.removesuffix(".nii.gz"): p for p in
                  (BASE / "datasets" / directory / "imagesTr").glob(prefix + "*.nii.gz")}
        order = np.random.default_rng(SEED).permutation(sorted(images)).tolist()
        nval = COUNTS[task][1]
        for split, keys in (("train", order[:-nval]), ("val", order[-nval:])):
            cohorts[task, split] = {k: images[k] for k in keys}
    rows = []
    for task, counts in COUNTS.items():
        for split, expected in zip(("train", "val"), counts):
            patients = cohorts[task, split]
            if len(patients) != expected:
                raise ValueError(f"Unexpected {task} {split} count {len(patients)}")
            for case, path in sorted(patients.items()):
                if not path.is_file():
                    raise FileNotFoundError(path)
                s = path.stat()
                rows.append(dict(task=task, split=split, patient_id=case, path=str(path),
                                 bytes=s.st_size, mtime_ns=s.st_mtime_ns))
    return rows


def inventory(workers):
    import nibabel as nib
    rows = local_patients()
    def inspect(row):
        path = Path(row["path"])
        work = CACHE / "headers" / (row["patient_id"] + ".json")
        if work.is_file():
            previous = read(work)
            if all(previous.get(k) == v for k, v in row.items()):
                return previous
        pause_io()
        raw = nib.load(str(path))
        if len(raw.shape) != 3 or np.any(nib.affines.voxel_sizes(raw.affine) <= 0):
            raise ValueError(f"Invalid raw CT geometry at {path}")
        result = dict(row, sha256=digest(path), shape=list(raw.shape),
                      spacing_mm=nib.affines.voxel_sizes(raw.affine).tolist(),
                      orientation=list(nib.aff2axcodes(raw.affine)), stored_dtype=str(raw.get_data_dtype()),
                      proxy_slope=float(raw.dataobj.slope), proxy_intercept=float(raw.dataobj.inter))
        if (path.stat().st_size, path.stat().st_mtime_ns) != (row["bytes"], row["mtime_ns"]):
            raise RuntimeError(f"Volume changed during hashing: {path}")
        atomic(work, result)
        return result
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(inspect, rows))
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    ids, hashes = {r["patient_id"] for r in train}, {r["sha256"] for r in train}
    if len(ids) != 683 or len(val) != 172:
        raise RuntimeError("Unexpected locked training patient ID or local validation count")
    by_raw_sha = defaultdict(list)
    for row in train:
        by_raw_sha[row["sha256"]].append(row["patient_id"])
    duplicates = {sha: sorted(patients) for sha, patients in by_raw_sha.items() if len(patients)>1}
    if ids & {r["patient_id"] for r in val} or hashes & {r["sha256"] for r in val}:
        raise RuntimeError("Local training and held-out patient or raw CT overlap")
    report = dict(status="complete", protocol=PROTOCOL, rows=rows, raw_bytes=sum(r["bytes"] for r in rows),
                  counts={t: dict(zip(("train", "val"), counts)) for t, counts in COUNTS.items()},
                  kits_split_sha256=digest(SPLIT), patient_manifest_sha256=compact_sha(rows),
                  training_patient_ids=len(ids), unique_training_raw_sha256=len(hashes),
                  within_training_byte_identical_images=duplicates,
                  raw_file_source="original compressed image NIfTI bytes")
    atomic(OUT / "source_inventory.json", report)
    return report


def leakage(inventory_report):
    import csv
    ct = read(CT_CATALOG)
    if ct.get("status") != "complete":
        raise RuntimeError("CT-RATE source hash catalogue is incomplete")
    rows = ct["rows"]
    if (ct.get("revision")!="9f7043ea46a5bfa1adc5f209be017fd085527b28" or
            ct.get("rows_sha256")!=compact_sha(rows) or
            ct["rows_sha256"]!="fd24ff625a174e47ba574124697b718e21c31ca4a79aa0f216b238e08fa65753"):
        raise ValueError("The pinned CT-RATE raw LFS hash catalogue has changed")
    names = {r["volume"] for r in rows}
    meta = BASE / "ct_rate_val/radgenome_meta/ct_rate_test_data.csv"
    with meta.open(encoding="utf-8-sig", newline="") as stream:
        expected = {r["VolumeName"] for r in csv.DictReader(stream)}
    if len(rows) != 1564 or len(names) != 1564 or expected != names:
        raise ValueError("CT-RATE catalogue differs from the 1,564-volume reference cohort")
    if len({r["patient_id"] for r in rows}) != 1304:
        raise ValueError("CT-RATE validation must cover 1,304 distinct patient keys")
    for r in rows:
        s = r["source_sha256"]
        if (r["patient_id"] != "_".join(r["volume"].split("_")[:2]) or len(s) != 64
                or set(s) - set("0123456789abcdef") or r["source_bytes"] <= 0):
            raise ValueError("Invalid CT-RATE patient or raw-file SHA-256")
    train = [r for r in inventory_report["rows"] if r["split"] == "train"]
    train_ids = {r["patient_id"] for r in train}
    train_hash = {r["sha256"] for r in train}
    held = {task: [(r["patient_id"], r["sha256"]) for r in inventory_report["rows"]
                   if r["task"] == task and r["split"] == "val"] for task in COUNTS}
    held["ctrate"] = [(r["patient_id"], r["source_sha256"]) for r in rows]
    checks = {}
    for task, pairs in held.items():
        ids, raw = map(set, zip(*pairs))
        shared_ids, shared_hash = sorted(train_ids & ids), sorted(train_hash & raw)
        if shared_ids or shared_hash:
            raise ValueError(f"Leakage into {task}: {shared_ids}, {shared_hash}")
        checks[task] = dict(patients=len(ids), volumes=len(pairs), patient_key_intersection=shared_ids,
                            raw_sha256_intersection=shared_hash)
    report = dict(status="complete", training_patient_ids=len(train_ids),
                  unique_training_raw_sha256=len(train_hash),
                  within_training_byte_identical_images=inventory_report["within_training_byte_identical_images"],
                  checks=checks,
                  patient_manifest_sha256=train_manifest_sha(inventory_report["rows"]),
                  all_source_entries_sha256=inventory_report["patient_manifest_sha256"],
                  ctrate_rows_sha256=ct["rows_sha256"], ctrate_revision=ct["revision"],
                  ctrate_catalog_path=str(CT_CATALOG), ctrate_catalog_sha256=digest(CT_CATALOG),
                  ctrate_metadata_sha256=digest(meta),
                  identity_scope="Checks compare source-issued patient keys and compressed NIfTI byte hashes. "
                                 "CT-RATE hashes identify the RadGenome published LPS/cropped/resampled NIfTIs; "
                                 "the restricted valid_fixed native reconstruction hashes are unavailable here. "
                                 "Different pseudonyms and re-encoded or reconstructed scans cannot be linked by this audit.")
    atomic(OUT / "leakage.json", report)
    return report


def quotas(train):
    rng = np.random.default_rng(SEED)
    order = []
    while len(order) < SLOTS:
        order.extend(rng.permutation(len(train)).tolist())
    slots = [[] for _ in train]
    for index, who in enumerate(order[:SLOTS]):
        slots[who].append(index)
    return slots


def build_patient(row, slots):
    import nibabel as nib
    from nibabel.processing import resample_from_to
    pause_io()
    path = Path(row["path"])
    if (path.stat().st_size, path.stat().st_mtime_ns) != (row["bytes"], row["mtime_ns"]):
        raise RuntimeError(f"Raw source changed after inventory: {path}")
    folder = CACHE / "images" / row["patient_id"]
    receipt, file = folder / "image.json", folder / "ct.npy"
    key = compact_sha([PROTOCOL, row["sha256"], slots])
    if receipt.is_file() and file.is_file():
        old = read(receipt)
        if old["cache_key"] == key and file.stat().st_size == old["file_bytes"]:
            return old
    raw = nib.load(str(path))
    canon = nib.as_closest_canonical(raw)
    hu = canon.get_fdata(dtype=np.float32)
    if nib.aff2axcodes(canon.affine) != ("R","A","S") or not np.isfinite(hu).all():
        raise ValueError(f"Nonfinite HU or invalid canonical axes at {path}")
    sample = np.ascontiguousarray(hu[::5, ::5, ::5]).ravel()
    faces = np.concatenate([np.take(hu, [0, hu.shape[axis]-1], axis=axis).ravel()[::16]
                            for axis in range(3)])
    soft = sample[(sample >= -150) & (sample <= 200)]
    low, high = float(hu.min()), float(hu.max())
    if low > -100 or high < 60 or len(soft) == 0:
        raise ValueError(f"Raw CT data is incompatible with physical HU at {path}: {[low, high]}")
    stats = dict(min_hu=low, max_hu=high, sampled_percentiles=np.percentile(sample,[.1,1,25,50,75,99,99.9]).tolist(),
                 nonpadding_native_boundary_percentiles=np.percentile(faces,[1,10,50,90,99]).tolist(),
                 air_band_fraction=float(np.mean((sample>=-1050) & (sample<=-950))),
                 soft_tissue_band_percentiles=np.percentile(soft,[10,50,90]).tolist(),
                 external_air_evidence=bool(np.min(faces)<=-950),
                 raw_proxy_slope=row["proxy_slope"], raw_proxy_intercept=row["proxy_intercept"])
    sp = nib.affines.voxel_sizes(canon.affine)
    direction = canon.affine[:3,:3] / sp
    target_shape = np.maximum(1,np.ceil(np.asarray(hu.shape)*sp/2).astype(int))
    affine = canon.affine.copy()
    affine[:3,:3] = direction*2
    affine[:3,3] += direction @ ((2-sp)/2)
    physical = np.asarray(resample_from_to(nib.Nifti1Image(hu,canon.affine),
                          (tuple(target_shape),affine),order=1,cval=-1000).dataobj)
    del hu, canon, raw
    candidates = np.flatnonzero(physical > -900)
    if not len(candidates):
        raise ValueError(f"No tissue candidates at {path}")
    samples = []
    for slot in slots:
        rng = np.random.default_rng([SEED, slot])
        center = np.asarray(np.unravel_index(candidates[rng.integers(len(candidates))],physical.shape))
        samples.append([slot, row["patient_id"], (center-WIDTH//2).tolist(), rng.integers(0,2,3).tolist()])
    del candidates
    np.clip(physical,-1000,1000,out=physical)
    physical /= 1000
    folder.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder,delete=False,suffix=".partial") as f:
        np.save(f,physical.astype(np.float16),allow_pickle=False)
        tmp=f.name
    os.replace(tmp,file)
    result = dict(patient_id=row["patient_id"], task=row["task"], cache_key=key, path=str(file),
                  file_bytes=file.stat().st_size, file_sha256=digest(file), source_sha256=row["sha256"],
                  shape=list(physical.shape), affine=affine.tolist(), padding=float(np.float16(physical.min())),
                  hu=stats, samples=samples)
    atomic(receipt,result)
    return result


def prepare(workers):
    source = read(OUT/"source_inventory.json") if (OUT/"source_inventory.json").exists() else inventory(workers)
    if [(r["path"],r["bytes"],r["mtime_ns"]) for r in source["rows"]] != [
            (r["path"],r["bytes"],r["mtime_ns"]) for r in local_patients()]:
        raise ValueError("Patient inventory changed since hashing")
    train = [r for r in source["rows"] if r["split"]=="train"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        prepared=list(pool.map(build_patient, train, quotas(train)))
    samples=sorted((a for r in prepared for a in r["samples"]),key=lambda x:x[0])
    if [s[0] for s in samples] != list(range(SLOTS)) or len({s[1] for s in samples})!=683:
        raise ValueError("Crop plan failed index or patient coverage")
    per_source = {}
    for task in COUNTS:
        group = [r for r in prepared if r["task"]==task]
        if not any(r["hu"]["external_air_evidence"] for r in group):
            raise ValueError(f"No native boundary air evidence in {task}")
        per_source[task] = dict(training_patients=len(group), crops=sum(len(r["samples"]) for r in group),
            patients_without_native_boundary_air=[r["patient_id"] for r in group if not r["hu"]["external_air_evidence"]],
            median_scan_soft_tissue_hu=float(np.median([r["hu"]["soft_tissue_band_percentiles"][1] for r in group])),
            raw_min_hu_range=[min(r["hu"]["min_hu"] for r in group),max(r["hu"]["min_hu"] for r in group)])
    report=dict(status="complete",protocol=PROTOCOL,seed=SEED,shape=[WIDTH]*3,samples=samples,
                patient_manifest_sha256=source["patient_manifest_sha256"],input_crop_stream_sha256=compact_sha(samples),
                schedule="Seed-17 patient permutations without replacement; per-slot unlabelled uniform center over all "
                         "resampled voxels above -900 HU, all connected components, independent three-axis flips; "
                         "offset = center - 80; out-of-grid voxels set to the normalized patient minimum.",
                per_source=per_source,images={r["patient_id"]:{k:r[k] for k in ("path","shape","padding","file_sha256","source_sha256")} for r in prepared})
    atomic(OUT/"crop_plan.json",report)
    return report


class CropStream:
    def __init__(self, plan):
        self.plan=plan

    def __len__(self):
        return len(self.plan["samples"])

    def __getitem__(self, index):
        pause_io()
        slot, patient, origin, flip = self.plan["samples"][index]
        if slot!=index:
            raise RuntimeError("Crop slots are out of order")
        info=self.plan["images"][patient]
        image=np.load(info["path"],mmap_mode="r",allow_pickle=False)
        start=np.asarray(origin);lo=np.maximum(0,start);hi=np.minimum(image.shape,start+WIDTH)
        src=tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))
        dst=tuple(slice(int(a-s),int(b-s)) for a,b,s in zip(lo,hi,start))
        out=np.full((WIDTH,)*3,info["padding"],dtype=np.float16)
        out[dst]=image[src]
        return np.ascontiguousarray(np.flip(out,axis=tuple(i for i,f in enumerate(flip) if f)))[None]


def cache_audit(workers):
    import nibabel as nib
    plan=read(OUT/"crop_plan.json")
    source=read(OUT/"source_inventory.json")
    train=[r for r in source["rows"] if r["split"]=="train"]
    def verify(row):
        pause_io()
        p=Path(plan["images"][row["patient_id"]]["path"])
        image=read(p.with_name("image.json"))
        if (digest(p)!=image["file_sha256"] or image["file_sha256"]!=plan["images"][row["patient_id"]]["file_sha256"]
                or row["sha256"]!=image["source_sha256"] or row["patient_id"]!=image["patient_id"]):
            raise ValueError(f"Physical-HU cache failed provenance check: {row['patient_id']}")
        pixels=np.load(p,mmap_mode="r",allow_pickle=False)
        affine=np.asarray(image["affine"],dtype=np.float64)
        if (pixels.dtype!=np.float16 or list(pixels.shape)!=image["shape"]
                or nib.aff2axcodes(affine)!=("R","A","S")
                or not np.allclose(nib.affines.voxel_sizes(affine),2.,rtol=0,atol=1e-5)
                or not -1.<=float(np.min(pixels))<=float(np.max(pixels))<=1.):
            raise ValueError(f"Image cache has invalid geometry or intensity scale: {row['patient_id']}")
        center_values=[]
        for sample in image["samples"]:
            slot,patient,origin,_=sample
            if plan["samples"][slot]!=sample or patient!=row["patient_id"]:
                raise ValueError("Per-patient crop does not match the locked stream")
            center_values.append(float(pixels[tuple(o+WIDTH//2 for o in origin)]))
        if min(center_values)<float(np.float16(-.9)):
            raise ValueError(f"An actual crop center is outside the qualified HU range: {row['patient_id']}")
        return {"task":row["task"], "patient_id":row["patient_id"],"raw_sha256":row["sha256"],
                "image_sha256":image["file_sha256"],"hu":image["hu"],"shape":image["shape"],
                "checked_eligible_centers":len(center_values),"min_stored_center_value":min(center_values),
                "image_bytes":p.stat().st_size,"image_mtime_ns":p.stat().st_mtime_ns,
                "source_spacing_mm":row["spacing_mm"]}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(verify,train))
    cohorts={}
    for task in COUNTS:
        data=[r["hu"] for r in rows if r["task"]==task]
        soft=np.median([r["soft_tissue_band_percentiles"] for r in data],axis=0)
        if not -125<=soft[1]<=150 or not any(r["min_hu"]<=-950 for r in data):
            raise ValueError(f"Unexpected soft tissue or missing physical-air signature in {task}")
        cohorts[task]={"n_training_ids":len(data),
                       "median_across_scans_of_sampled_hu_percentiles_0p1_1_25_50_75_99_99p9":
                           np.median([r["sampled_percentiles"] for r in data],axis=0).tolist(),
                       "median_across_scans_of_native_boundary_hu_percentiles_1_10_50_90_99":
                           np.median([r["nonpadding_native_boundary_percentiles"] for r in data],axis=0).tolist(),
                       "median_across_scans_of_soft_tissue_band_hu_percentiles_10_50_90":soft.tolist(),
                       "raw_min_hu_range":[min(r["min_hu"] for r in data),max(r["min_hu"] for r in data)],
                       "scans_with_native_boundary_min_at_most_minus950":sum(r["external_air_evidence"] for r in data)}
    stream=CropStream(plan)
    probes=[0,18,682,683,8191,15999]
    for index in probes:
        tile=stream[index]
        if (tile.shape!=(1,160,160,160) or tile.dtype!=np.float16 or not np.isfinite(tile).all()
                or tile.min() < -1 or tile.max()>1):
            raise ValueError(f"Invalid physical-HU crop at fixed position {index}")
        flips=plan["samples"][index][3]
        center=tuple(79 if flip else 80 for flip in flips)
        if float(tile[(0,*center)]) < -.901:
            raise ValueError(f"Stored crop center violates tissue threshold at {index}")
    eligible=sum(r["checked_eligible_centers"] for r in rows)
    if eligible!=SLOTS:
        raise ValueError("Not all 16,000 fixed centers were verified")
    result={"status":"complete","rows":rows,"cohorts":cohorts,"verified_image_payloads":len(rows),
            "verified_eligible_centers":eligible,"audit_source_sha256":digest(Path(__file__)),
            "training_patient_ids":len(train),"distinct_raw_sha256":len({r["sha256"] for r in train}),
            "within_training_byte_identical_images":source["within_training_byte_identical_images"],
            "patient_manifest_sha256":train_manifest_sha(source["rows"]),
            "input_crop_stream_sha256":plan["input_crop_stream_sha256"],"checked_crop_indices":probes,
            "sampling_inputs":"Source intensity image, affine/header, fold patient IDs, seed and slot only.",
            "normalization":"Canonical RAS, scaled NIfTI floating-point HU; linear 2-mm interpolation, clip to "
                            "[-1000,1000] / 1000. Centers uniform among all voxels above -900 HU."}
    atomic(OUT/"physical_hu.json",result)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("inventory","prepare","audit","cache-audit"))
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    if not 1<=args.workers<=8:
        raise ValueError("Use 1–8 CPU workers")
    if args.phase=="inventory":
        result=inventory(args.workers)
        print("INVENTORY",result["counts"],result["raw_bytes"],result["patient_manifest_sha256"],flush=True)
    elif args.phase=="prepare":
        result=prepare(args.workers)
        print("CROPS",result["per_source"],result["input_crop_stream_sha256"],flush=True)
    elif args.phase=="audit":
        result=leakage(read(OUT/"source_inventory.json"));print("LEAKAGE",result["checks"],flush=True)
    else:
        result=cache_audit(args.workers);print("PHYSICAL",result["cohorts"],flush=True)
