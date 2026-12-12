"""Stage the public RadGenome CT-RATE validation derivative on the data volume."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from threading import BoundedSemaphore, Condition
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import nibabel as nib
import numpy as np
import requests
from scipy import ndimage

BASE = Path("/data2/primus-baseline/loop-v2")
ROOT = BASE / "stage3-reaudit"
META = BASE / "ct_rate_val/radgenome_meta"
CACHE = ROOT / "ctrate_192_fp16"
RAW = ROOT / "ctrate_raw"
RECS = ROOT / "ctrate_records"
PAUSE = BASE / "locks/PAUSE_IO"
REPO = "RadGenome/RadGenome-ChestCT"
REV = "9f7043ea46a5bfa1adc5f209be017fd085527b28"
API = f"https://hf-mirror.com/api/datasets/{REPO}"
URL = f"https://hf-mirror.com/datasets/{REPO}/resolve/{REV}"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"}
CLASS_EXCLUDED = {"medical material", "lymphadenopathy"}
EXCLUSION_DIRS = ("","dataset","processed_code","dataset/radgenome_files","dataset/qa_templates")
SIZE = 192
SMOKE_WORKERS = 8
FULL_WORKERS = 24
RESAMPLE_SLOTS = BoundedSemaphore(4)
QUOTA = 24_000_000_000
FINDINGS = "Findings_EN"


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def store(path, obj):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".partial") as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            f.flush()
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def wait_io():
    while PAUSE.exists():
        time.sleep(1)


@contextmanager
def io_section():
    # The timing worker can take this file exclusively after publishing PAUSE_IO.
    # Rechecking the marker under the shared lock closes admission of a new disk/CPU section.
    while True:
        wait_io()
        lease=(ROOT/"ctrate_io.lock").open("a+")
        fcntl.flock(lease,fcntl.LOCK_SH)
        if not PAUSE.exists():
            break
        lease.close()
    try:
        yield
    finally:
        lease.close()


class RawReservations:
    def __init__(self,capacity):
        self.capacity=capacity
        self.free=capacity
        self.condition=Condition()
        self.peak=0

    @contextmanager
    def hold(self,size):
        if size>self.capacity:
            raise ValueError("Source file cannot fit within the staging budget")
        with self.condition:
            self.condition.wait_for(lambda: self.free>=size)
            self.free-=size
            self.peak=max(self.peak,self.capacity-self.free)
        try:
            yield
        finally:
            with self.condition:
                self.free+=size
                self.condition.notify_all()


def name_parts(name):
    m = re.fullmatch(r"(valid_\d+)_([a-z]+)_(\d+)\.nii\.gz", name)
    if not m:
        raise ValueError(f"Unexpected CT-RATE filename: {name}")
    return m.group(1), m.group(2), int(m.group(3))


def metadata():
    with (META/"ct_rate_test_data.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        classes = list(reader.fieldnames[5:])
        rows = {}
        for r in reader:
            name = r["VolumeName"]
            patient, acq, recon = name_parts(name)
            if recon != 1 or name in rows or not r[FINDINGS].strip():
                raise ValueError(f"Unexpected fixed acquisition or missing Findings: {name}")
            labels = [int(r[c]) for c in classes]
            if set(labels) - {0, 1}:
                raise ValueError(f"Invalid abnormality labels: {name}")
            rows[name] = {"volume":name, "patient_id":patient, "acquisition":f"{patient}_{acq}", "reconstruction":recon,
                          "repository_path":f"dataset/valid_preprocessed/{patient}/{patient}{acq}/{name}",
                          "findings":r[FINDINGS], "labels":labels}
    if (len(rows), len({r["patient_id"] for r in rows.values()}), len({r["acquisition"] for r in rows.values()}),len(classes)) != (1564,1304,1564,18):
        raise ValueError("Public fixed-validation census differs from the registered cohort")
    return classes, rows


def api_page(url):
    for delay in (0, 1, 3, 8):
        time.sleep(delay)
        wait_io()
        try:
            r = requests.get(url, headers=HEADERS, timeout=(12, 50))
            r.raise_for_status()
            data = r.json()
            return data, r.links.get("next", {}).get("url")
        except (requests.RequestException, ValueError) as exc:
            last = exc
    raise RuntimeError(f"Cannot query public RadGenome index: {url}") from last


def tree(path, recursive=False):
    url = f"{API}/tree/{REV}" + (f"/{path}" if path else "") + f"?recursive={str(recursive).lower()}&limit=1000"
    while url:
        # HF pagination can return the upstream hostname behind the mirror.
        bits = urlsplit(url)
        url = urlunsplit(("https","hf-mirror.com",bits.path,bits.query,""))
        data, url = api_page(url)
        yield from data


def source_manifest(rows):
    p = ROOT/"ctrate_source_manifest.json"
    if p.exists():
        obj = read(p)
        if (obj["revision"] == REV and set(x["volume"] for x in obj["rows"]) == set(rows) and
                digest(obj["rows"]) == obj["rows_sha256"] and
                obj["no_chest_public_file_search"]["directories"]==[p or "/" for p in EXCLUSION_DIRS]):
            return obj
    repo, _ = api_page(API)
    if repo["private"] or repo["gated"]:
        raise ValueError("Unexpected public RadGenome revision or access status")
    entries = {item["path"]: item for item in tree("dataset/valid_preprocessed", True) if item["type"] == "file"}
    indexed = []
    for name, row in rows.items():
        item = entries[row["repository_path"]]
        lfs = item["lfs"]
        if not re.fullmatch("[0-9a-f]{64}", lfs["oid"]) or int(lfs["size"]) != item["size"]:
            raise ValueError(f"Missing original compressed SHA-256 or size: {name}")
        indexed.append({k:row[k] for k in ("volume","patient_id","acquisition","repository_path")} |
                       {"source_sha256":lfs["oid"], "source_bytes":item["size"]})
    repo_lists = []
    for folder in EXCLUSION_DIRS:
        repo_lists.extend(x["path"] for x in tree(folder) if x["type"]=="file" and x["path"].lower().endswith("no_chest_valid.txt"))
    excluded = []
    for path in repo_lists:
        response = requests.get(f"{URL}/{path}", headers=HEADERS, timeout=30)
        response.raise_for_status()
        for line in response.text.splitlines():
            field = line.strip().split("/")[-1]
            if field in rows:
                excluded.append(field)
            elif field and field+".nii.gz" in rows:
                excluded.append(field+".nii.gz")
            elif field:
                raise ValueError(f"Unrecognized published exclusion entry: {field}")
    obj = {"status":"complete","repository":REPO,"revision":REV,"gated":False,"patients":1304,"acquisitions":1564,
           "source_sha_basis":"Hugging Face LFS SHA-256 of compressed bytes; independently checked on each download",
           "volume_selection":"One reconstruction (_1) per public acquisition; original alternate reconstruction dimensions unavailable in this derivative",
           "metadata_sha256":sha_file(META/"ct_rate_test_data.csv"),
           "radgenome_preprocess_sha256":sha_file(META/"preprocess_ctrate_valid.py"),"rows_sha256":digest(indexed),"rows":indexed,
           "no_chest_public_file_search":{"repository":REPO,"revision":REV,"directories":[p or "/" for p in EXCLUSION_DIRS],
                                       "matches":repo_lists,"excluded":sorted(set(excluded))}}
    store(p,obj)
    return obj


def smoke_selection(rows, classes):
    names = sorted(rows)
    idx = [j for j,c in enumerate(classes) if c.lower() not in CLASS_EXCLUDED]
    y = np.asarray([rows[n]["labels"] for n in names],dtype=float)[:,idx]
    target = np.clip(64*y.mean(axis=0),2,62)
    # Seeded greedy minimization of the standardized positive-count discrepancy, one acquisition per patient.
    generator = np.random.default_rng(17)
    tie = generator.uniform(0,1e-8,size=len(names))
    valid = np.ones(len(names),dtype=bool)
    patients = np.array([rows[n]["patient_id"] for n in names])
    chosen, counts = [], np.zeros(len(idx))
    for step in range(1,65):
        errors = ((counts+y-target*step/64)**2 / (target*(1-target/64))).sum(axis=1) + tie
        i = np.argmin(np.where(valid,errors,np.inf))
        chosen.append(names[i])
        counts += y[i]
        valid &= patients != patients[i]
    if np.any((counts < 1) | (counts >= 64)):
        raise ValueError("64-acquisition stratification lacks a positive/negative label")
    return chosen


def resample_lps(array):
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError("Invalid native CT")
    ras = np.ascontiguousarray(array[::-1,::-1,:])
    canonical = nib.as_closest_canonical(nib.Nifti1Image(array, np.diag([-1.,-1.,3.,1.])))
    if not np.array_equal(ras, np.asanyarray(canonical.dataobj)):
        raise ValueError("The two physical LPS→RAS transforms disagree")
    spacing = np.array([1.,1.,3.])
    target = np.ceil(np.array(ras.shape)*spacing/2.).astype(int)
    # TorchIO/SimpleITK starts half the old-to-new spacing difference from the original voxel center.
    image = ndimage.affine_transform(ras, np.diag(2./spacing), offset=(2.-spacing)/(2.*spacing),
                                     output_shape=tuple(target), order=1, mode="constant", cval=-1000., prefilter=False)
    np.clip(image,-1000.,1000.,out=image)
    image /= 1000.
    # TorchIO puts the extra odd crop/pad voxel on the lower-index side.
    crop = np.maximum(0, target-SIZE)
    pads = np.maximum(0, SIZE-target)
    value = float(image.min())
    image = image[tuple(slice((x+1)//2, n-x//2) for x,n in zip(crop,target))]
    image = np.pad(image,[(int((x+1)//2),int(x//2)) for x in pads],constant_values=value)
    if image.shape != (SIZE,)*3:
        raise ValueError("Unexpected output shape after CropOrPad")
    return np.ascontiguousarray(image,dtype=np.float16),value,target.tolist()


def acquire(src):
    name=src["volume"]
    staged=META/name
    if staged.is_file():
        if staged.stat().st_size!=src["source_bytes"] or sha_file(staged)!=src["source_sha256"]:
            raise ValueError(f"Existing public source differs: {name}")
        return staged,False
    raw=RAW/name
    if raw.is_file() and raw.stat().st_size==src["source_bytes"] and sha_file(raw)==src["source_sha256"]:
        return raw,True
    partial=RAW/(name+".partial")
    for delay in (0,1,3,8,16):
        time.sleep(delay)
        wait_io()
        try:
            with requests.get(f'{URL}/{src["repository_path"]}',headers=HEADERS,stream=True,timeout=(15,90)) as response:
                response.raise_for_status()
                h=hashlib.sha256()
                count=0
                with partial.open("wb") as f:
                    for chunk in response.iter_content(1<<20):
                        wait_io()
                        count += len(chunk)
                        if count > src["source_bytes"]:
                            raise ValueError(f"Unexpected object size: {name}")
                        with io_section():
                            h.update(chunk)
                            f.write(chunk)
                if count!=src["source_bytes"] or h.hexdigest()!=src["source_sha256"]:
                    raise ValueError(f"Incomplete or wrong public object: {name}")
                partial.replace(raw)
                return raw,True
        except (requests.RequestException, OSError, ValueError) as exc:
            last=exc
            partial.unlink(missing_ok=True)
    raise RuntimeError(f"Download failed for {name}") from last


def stage(src):
    name=src["volume"]
    rec=RECS/(name+".json")
    target=CACHE/(name.removesuffix(".nii.gz")+".npy")
    wait_io()
    if rec.is_file() and target.is_file():
        result=read(rec)
        if result["source_sha256"]==src["source_sha256"] and target.stat().st_size==result["cache_bytes"]:
            return result
    raw, owned=acquire(src)
    temp=target.with_suffix(".partial")
    try:
        with RESAMPLE_SLOTS, io_section():
            source=nib.load(raw)
            if not np.allclose(source.affine,np.eye(4),atol=1e-5):
                raise ValueError(f"Public RadGenome identity-header convention changed: {name}")
            arr=source.get_fdata(dtype=np.float32)
            fov=(np.asarray(arr.shape)*[1,1,3]).tolist()
            air=float(np.mean((arr>=-980.) & (arr<=-650.)))
            image,pad,resampled_shape=resample_lps(arr)
            with temp.open("wb") as f:
                np.save(f,image,allow_pickle=False)
            temp.replace(target)
        with io_section():
            cache_sha=sha_file(target)
        result=dict(src, cache=target.name,cache_bytes=target.stat().st_size,cache_sha256=cache_sha,
                    source_shape=list(arr.shape),field_of_view_mm=fov,lung_air_fraction=air,
                    hu_min=float(arr.min()),hu_max=float(arr.max()),resampled_shape=resampled_shape,pad_value=pad,
                    heuristic_non_chest=air<.03 and max(fov[:2])<260)
        store(rec,result)
        return result
    finally:
        temp.unlink(missing_ok=True)
        if owned:
            raw.unlink(missing_ok=True)


def cohort(names, rows):
    first={}
    for n in names:
        first.setdefault(rows[n]["findings"].strip(),n)
    reps=list(first.values())
    return {"ct_to_report":names,"report_to_ct":reps,"ct_to_report_n":len(names),"report_to_ct_n":len(reps),
            "ct_to_report_sha256":digest(names),"report_to_ct_sha256":digest(reps),
            "verbatim_unique_before_outer_whitespace_trim":len({rows[n]["findings"] for n in names}),
            "dedup_key":"Findings_EN.strip() only; first acquisition in fixed CSV order. Raw Findings_EN preserved in rows."}


def prepare(full):
    for d in (ROOT,CACHE,RAW,RECS):
        d.mkdir(exist_ok=True,parents=True)
    with (ROOT/"ctrate_prepare.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        classes,rows=metadata()
        locked=smoke_selection(rows,classes)
        name_sha=digest(locked)
        protocol={"seed":17,"acquisitions":locked,"acquisition_list_sha256":name_sha,"classes":classes,
                  "threshold":.73,"axis_order":"RAS","alternate_axis_order":"SAR","selection":"Unique patients; seeded proportional 16-label stratification",
                  "positive_counts":[sum(rows[n]["labels"][j] for n in locked) for j in range(len(classes))]}
        store(ROOT/"ctrate_smoke_lock.json",protocol)
        if full:
            gate=read(ROOT/"ctrate_smoke.json")
            if not (gate["status"]=="complete" and gate["axis_order"]=="RAS" and gate["macro_auroc_16"]>=.73 and
                    gate["n_volumes"]==64 and gate["acquisition_list_sha256"]==name_sha):
                raise RuntimeError("Full streaming requires the registered RAS Official_CRM 64-volume gate")
        source=source_manifest(rows)
        indexed={s["volume"]:s for s in source["rows"]}
        names=list(rows) if full else locked
        # Reserve the final size of every NPY before admitting any raw transfers, and a separate
        # allowance for small manifests and pooled features. Each in-flight LFS object is booked by size.
        reserved=1564*(SIZE**3*2+256)+80_000_000
        quota=RawReservations(QUOTA-reserved-1)
        workers=FULL_WORKERS if full else SMOKE_WORKERS
        def budgeted(src):
            with quota.hold(src["source_bytes"]):
                return stage(src)
        # Only this process owns names under RAW and partial NPYs. Discard interrupted temporary objects.
        raw_names=set(rows)|{n+".partial" for n in rows}
        cached_partials={n.removesuffix(".nii.gz")+".partial" for n in rows}
        for path in RAW.iterdir():
            if path.is_file() and path.name in raw_names:
                path.unlink()
        for path in CACHE.glob("*.partial"):
            if path.name in cached_partials:
                path.unlink()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pool_jobs={pool.submit(budgeted,indexed[n]):n for n in names}
            for i,future in enumerate(as_completed(pool_jobs),1):
                future.result()
                if i%8==0 or i==len(names):
                    print(f"staged {i}/{len(names)}",flush=True)
        details={n:read(RECS/(n+".json")) for n in names}
        records=[dict(rows[n],**{k:v for k,v in details[n].items() if k not in rows[n]}) for n in names]
        pub=set(source["no_chest_public_file_search"]["excluded"])
        chest=[n for n in names if n not in pub and not details[n]["heuristic_non_chest"]]
        result={"status":"complete","n_volumes":len(names),"patient_count":len({rows[n]["patient_id"] for n in names}),
                "classes":classes,"report_field":"Findings_EN","rows":records,"acquisition_list_sha256":digest(names),
                "source_manifest_sha256":source["rows_sha256"],"revision":REV,"axis_order":"RAS","spacing_mm":[2,2,2],
                "precision":"float16","shape":[192]*3,"peak_staging_upper_bound_bytes":reserved+quota.peak,
                "peak_concurrent_raw_reserved_bytes":quota.peak,"download_workers":workers,
                "smoke_acquisition_list_sha256":name_sha,"unfiltered":cohort(names,rows),"chest_filtered":cohort(chest,rows),
                "exclusions":{"public_file_search":source["no_chest_public_file_search"],
                              "heuristic":"lung_air_fraction <0.03 and max in-plane field-of-view <260 mm",
                              "heuristic_flagged":[n for n in names if details[n]["heuristic_non_chest"]],
                              "paper_expected_counts":{"ct_to_report":1551,"report_to_ct":1493}},
                "processing":"Physical LPS 1x1x3 mm to RAS; 2-mm linear half-voxel grid, outside=-1000 HU; clip [-1000,1000]/1000; center crop or minimum pad."}
        if full and result["unfiltered"]["report_to_ct_n"]!=1503:
            raise ValueError("Unexpected count of independent Findings_EN after outer-whitespace trimming")
        result["locked_evaluation_manifests"]={}
        for table,selected in (("Table2_16_label",[c for c in classes if c.lower() not in CLASS_EXCLUDED]),("D1_18_label",classes)):
            j=[classes.index(c) for c in selected]
            result["locked_evaluation_manifests"][table]={"n":len(chest),"labels":selected,
                "acquisition_sha256":digest(chest),"acquisition_label_sha256":digest([[n,[rows[n]["labels"][i] for i in j]] for n in chest])}
        result["locked_evaluation_manifests"]["D5_retrieval"]={k:v for k,v in result["chest_filtered"].items() if not isinstance(v,list)}
        store(ROOT/("ctrate_manifest.json" if full else "ctrate_smoke_inputs.json"),result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke-only",action="store_true")
    g.add_argument("--full",action="store_true")
    prepare(p.parse_args().full)
