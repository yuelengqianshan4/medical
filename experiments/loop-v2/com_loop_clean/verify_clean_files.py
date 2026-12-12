"""Audit every native image, raw CT, conversion cache and CT-RATE evaluation tensor."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import sys
import time

if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CPU only with assertions enabled")
sys.path.insert(0, str(Path(__file__).resolve().parent / "conversion"))
from folddata import OUT, ORG, PREP, SRC, read, sha, split, write


def verify(item):
    category, path, expected = item
    before = path.stat()
    actual = sha(path)
    after = path.stat()
    if (actual != expected or (before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_ino, after.st_size, after.st_mtime_ns)):
        raise ValueError(f"Byte mismatch or changed during audit: {path}")
    return category, actual, after.st_size


def run():
    start = time.monotonic()
    by, _, _ = split()
    inv = {x["patient_id"]: x for x in read(SRC / "source_inventory.json")["rows"]}
    work, aliases, valid = [], Counter(), set()
    for task, name in zip(ORG, ("KiTS23", "Hepatic", "Lung")):
        meta = read(PREP / f"prepare_{name}.json")
        tree = PREP / "nnUNet_raw" / Path(meta["path"]).name / "imagesTr"
        valid.update(inv[k]["sha256"] for k in meta["val"])
        for k in meta["val"] + meta["train"]:
            row = inv[k]
            assert task == row["task"]
            orig = Path(row["path"])
            canonical = tree / f"{k}_0000.nii.gz"
            work.append((task + "_raw", orig, row["sha256"]))
            if orig.samefile(canonical):
                aliases[task] += 1
            else:
                work.append((task + "_native_copy", canonical, row["sha256"]))
    for k, x in by.items():
        assert inv[k]["sha256"] == x["sha"]
        work.append(("conversion_fp16", Path(x["path"]), x["sha_npy"]))
    ct = read(SRC.parent / "ctrate_manifest.json")["rows"]
    for x in ct:
        work.append(("CT-RATE_fp16", SRC.parent / "ctrate_192_fp16" / x["cache"], x["cache_sha256"]))
    assert len(inv) == 855 and len(ct) == 1564 and len(by) == 682
    assert not {x["sha"] for x in by.values()} & valid
    data = dict(status="checking", files=len(work), bytes_read=0, verified=0, counts=Counter(),
                aliases=aliases, patients_sha256=sha(OUT / "clean_patients.json"), source_sha256=sha(__file__))
    receipt = "stage_b_native_file_audit.json"
    digests = hashlib.sha256()
    try:
        with ThreadPoolExecutor(2) as pool:
            for i in range(0, len(work), 50):
                for category, digest, size in pool.map(verify, work[i:i+50]):
                    data["verified"] += 1
                    data["bytes_read"] += size
                    data["counts"][category] += 1
                    digests.update(bytes.fromhex(digest))
                data.update(seconds=time.monotonic()-start)
                write(receipt, data)
        assert data["verified"] == len(work)
        data.update(status="complete", ordered_digest_sha256=digests.hexdigest())
    except Exception as exc:
        data.update(status="failed", error=str(exc))
        raise
    finally:
        write(receipt, data)


if __name__ == "__main__":
    run()
