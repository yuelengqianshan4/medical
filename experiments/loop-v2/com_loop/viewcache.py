"""CoM-Loop B1. Build one immutable train-fold stream and replay it on every arm."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

SEED, BATCH, STEPS, WIDTH = 17, 4, 500, 192
N = BATCH * STEPS
SHAPE = (BATCH, 1, WIDTH, WIDTH, WIDTH)
STEP_BYTES = 2 * int(np.prod(SHAPE))
ROOT = Path("/data2/primus-baseline/loop-v2/com_loop")
MANIFEST = "stage_b1_teacher_cache.json"
VIEWS = "stage_b1_student_192.f16"
TARGETS = "stage_b1_targets.npz"
DEVICE = "cuda:0"  # runtime binds the single physical B8:00.0 GPU before importing torch


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(obj):
    return _sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _plan(patients, hold):
    cases = [p["case"] for p in patients]
    hashes = [p["sha"] for p in patients]
    if (len(cases) != 682 or len(set(cases)) != 682 or len(set(hashes)) != 682
            or not all(hashes) or len(hold) != 24 or len(set(hold)) != 24):
        raise ValueError("Require 682 unique training patients and source hashes, 24 held out")
    audit = [i for i, c in enumerate(cases) if c in hold]
    if Counter(patients[i]["task"] for i in audit) != {"kits": 8, "hepatic": 8, "lung": 8}:
        raise ValueError("Unexpected training-only holdout")
    domains = ("kits", "hepatic", "lung")
    population = {d: [i for i,p in enumerate(patients) if p["task"] == d and i not in audit]
                  for d in domains}
    if [len(population[d]) for d in domains] != [383, 233, 42]:
        raise ValueError("Require 391 KiTS, 241 deduplicated Hepatic and 50 Lung")
    rng = np.random.Generator(np.random.PCG64(SEED))
    bags = {d: [] for d in domains}
    slots = []
    for step in range(STEPS):
        batch = []
        j = step % 5
        layout = (0, 1, 2, j % 2) if j < 4 else (0, 1, 0, 1)
        for d in (domains[k] for k in layout):
            if not bags[d]:
                bags[d] = rng.permutation(population[d]).tolist()
            # At a cycle boundary, leave a repeated ID in the new bag for later.
            k = next(k for k, v in enumerate(bags[d]) if v not in batch)
            batch.append(bags[d].pop(k))
        slots.extend(batch)
    if len(slots) != N or set(slots) != set(range(682)) - set(audit):
        raise RuntimeError("Training stream coverage or isolation failure")
    return slots, audit


def _mask(cases, hashes, slots, audit):
    # The 24 held-out keys are auditable rows only. Never include them in either softmax.
    ids = np.asarray(cases)
    shas = np.asarray(hashes)
    active = ~np.isin(ids, ids[audit]) & ~np.isin(shas, shas[audit])
    return active[None, :] & (ids[slots, None] != ids[None, :]) & (shas[slots, None] != shas[None, :])


def _crop(x, start, pad, flip, width=WIDTH):
    start = np.asarray(start)
    lo, hi = np.maximum(start, 0), np.minimum(start + width, x.shape)
    out = np.full((width,) * 3, pad, dtype=np.float16)
    src = tuple(slice(a,b) for a,b in zip(lo, hi))
    dst = tuple(slice(a,b) for a,b in zip(lo-start, hi-start))
    # Assign to a flipped view, so returned memory is contiguous without an extra copy.
    np.flip(out, axis=tuple(np.flatnonzero(flip)))[dst] = x[src]
    return out


def _window(slot, p, audit=False):
    x = np.load(p["path"], mmap_mode="r", allow_pickle=False)
    if x.ndim != 3 or x.dtype != np.float16 or not -1 <= p["padding"] <= 1:
        raise ValueError("Bad physical 2-mm CT metadata")
    rng = np.random.default_rng([SEED, slot, 1])
    # Rejection sampling gives a uniform draw among eligible voxels without a volume scan.
    for _ in range(4096):
        center = rng.integers(0, x.shape)
        if float(x[tuple(center)]) > -.9:
            break
    else:
        raise ValueError("No valid tissue center found in " + p["case"])
    flip = rng.integers(0, 2, 3)
    jitter = rng.integers(-1, 2, 3) * 2
    origin = center - WIDTH // 2
    clean = _crop(x, origin, p["padding"], flip)
    student = None if audit else _crop(x, origin + jitter, p["padding"], flip)
    info = dict(case=p["case"], slot=slot, teacher_origin=origin.tolist(), flip=flip.tolist())
    if not audit:
        info.update(student_origin=(origin+jitter).tolist(),
                    student_minus_sub_voxels=(jitter*(1-2*flip)).tolist())
    return clean, student, info


def _choices(stats, first):
    # stats [B,3,13,13,13], C-order implements lexicographic tie-breaking.
    if not np.isfinite(stats).all():
        raise FloatingPointError("Nonfinite ROI statistics")
    starts, counts = [], []
    for b, (frac, mean, second) in enumerate(stats):
        valid = np.flatnonzero(frac.ravel() >= .5)
        counts.append(len(valid))
        if not len(valid):
            starts.append([6,6,6])
            continue
        if (first + b + 1) % 2 == 0:
            variance = (second - mean * mean).ravel()
            ranked = np.argsort(-variance[valid], kind="stable")
            valid = valid[ranked[:(len(valid)+3)//4]]
        rng = np.random.default_rng([SEED, first+b, 2])
        starts.append([int(i) for i in np.unravel_index(rng.choice(valid), frac.shape)])
    return starts, counts


def _regions(ct, first, patch=8):
    # Compute moments at patch resolution and reduce only 24^3 cells for each moment.
    ct = ct.float()
    def pools(x):
        return F.avg_pool3d(F.avg_pool3d(x, patch, patch), 12, 1)
    moments = torch.cat([pools((ct > -.9).float()), pools(ct), pools(ct.square())], 1)
    starts, counts = _choices(moments.cpu().numpy(), first)
    roi = torch.stack([x[:, a*patch:(a+12)*patch, b*patch:(b+12)*patch, c*patch:(c+12)*patch]
                       for x, (a,b,c) in zip(ct, starts)])
    return roi, starts, counts


def _indices(starts):
    offsets = np.indices((12,12,12), dtype=np.int64).reshape(3, -1)
    strides = np.array([576,24,1], dtype=np.int64)
    return (np.asarray(starts, dtype=np.int64) @ strides)[:, None] + (strides @ offsets)[None, :]


def cpu_test(patients, hold):
    """No I/O, CUDA, or mutation of the global NumPy/PyTorch random streams."""
    slots, audit = _plan(patients, hold)
    assert (slots, audit) == _plan(patients, hold)
    cases, hashes = [[p[k] for p in patients] for k in ("case","sha")]
    mask = _mask(cases, hashes, slots, audit)
    assert (mask.sum(1) == 657).all() and not mask[:, audit].any()
    assert not mask[np.arange(N), slots].any()
    duplicate = _mask(["a","b","c","d"], ["1","1","2","3"], [0], [3])
    assert duplicate.tolist() == [[False,False,True,False]]
    for i in range(0, N, 20):
        assert Counter(patients[s]["task"] for s in slots[i:i+20]) == {"kits":8,"hepatic":8,"lung":4}
    assert all(len(set(slots[i:i+4])) == 4 for i in range(0, N, 4))
    toy = np.arange(125).reshape(5,5,5)
    patch = _crop(toy, [-1,1,1], -1, [1,0,1], width=4)
    assert (patch[-1] == -1).all() and patch[0,0,0] == toy[2,1,4]
    vol = torch.arange(24**3, dtype=torch.float32, device="cpu").reshape(1,1,24,24,24)
    vol = torch.cat((vol / 24**3, torch.zeros_like(vol), -torch.ones_like(vol)))
    roi, starts, counts = _regions(vol, 0, patch=1)
    assert counts == [13**3, 13**3, 0] and starts[2] == [6,6,6]
    assert np.ravel_multi_index(starts[1], (13,13,13)) < (13**3+3)//4
    idx = torch.from_numpy(_indices(starts))
    assert torch.equal(roi.flatten(1), vol.flatten(1).gather(1, idx))
    assert _indices([[12,12,12]])[0,-1] == 24**3-1
    return dict(status="passed", slots=N, trained_patients=len(set(slots)),
                holdout_only_keys=len(audit), valid_keys=657, slot_sha256=_digest(slots),
                roi_subgrid_alignment=True, batch_distinct=True, per_20=[8,8,4])


def _identity(model):
    """Bind to the actual module weights, or the caller's immutable model ID for wrappers."""
    obj = getattr(model, "__self__", model)
    fingerprint = hashlib.sha256()
    if hasattr(obj, "state_dict"):
        for name, t in sorted(obj.state_dict().items()):
            fingerprint.update(str((name, t.shape, t.dtype)).encode())
            fingerprint.update(t.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
    else:
        fingerprint.update(str(getattr(model, "model_id", "Official_CRM-7e5c122c")).encode())
    source = inspect.getsourcefile(type(obj) if hasattr(obj, "state_dict") else model)
    if source:
        fingerprint.update(Path(source).read_bytes())
    return fingerprint.hexdigest()


def _unit(head, z, n):
    if z.shape != (BATCH, n, 864):
        raise ValueError(f"Incorrect teacher token grid {z.shape} versus {n}")
    h = head(z).float()
    if h.shape != (BATCH,768):
        raise ValueError(f"Incorrect semantic head shape {h.shape}")
    return F.normalize(h, dim=-1)


def _write_batch(out, clean, student):
    data = memoryview(student).cast("B")
    if len(data) != STEP_BYTES or out.write(data) != STEP_BYTES:
        raise IOError("Student view write incomplete")
    return [_sha(clean), _sha(data)]


def _receipt(root):
    rec = json.loads((root / MANIFEST).read_text())
    lock = rec.pop("cache_sha256")
    if _digest(rec) != lock or rec["status"] != "complete":
        raise ValueError("Teacher cache manifest digest mismatch")
    if (root / VIEWS).stat().st_size != STEPS * STEP_BYTES:
        raise ValueError("Student replay truncated")
    if _sha((root / TARGETS).read_bytes()) != rec["targets_sha256"]:
        raise ValueError("Teacher targets changed")
    rec["cache_sha256"] = lock
    return rec


@torch.no_grad()
def prepare(root, patients, hold, teacher, head, check):
    root = Path(root).resolve()
    if not root.is_relative_to(ROOT):
        raise ValueError("All teacher cache writes must be under " + str(ROOT))
    check()
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    slots, audit = _plan(patients, hold)
    cases, hashes = [[p[k] for p in patients] for k in ("case","sha")]
    inputs = []
    for p in patients:
        st = Path(p["path"]).stat()
        inputs.append([p["task"],p["case"],p["sha"],str(p["path"]),st.st_size,
                       st.st_mtime_ns,float(p["padding"])])
    key = dict(teacher=_identity(teacher), head=_identity(head), seed=SEED,
               source_manifest_sha256=_digest(inputs), code_sha256=_sha(Path(__file__).read_bytes()),
               slots_sha256=_digest(slots), holdout=sorted(hold), torch=str(torch.__version__),
               numpy=np.__version__, grids=[24,12], precision="fp16-storage/bf16-flash/fp32-unit")
    if (root / MANIFEST).exists():
        old = _receipt(root)
        if key != old["inputs"]:
            raise RuntimeError("Different input provenance. Preserve the existing locked cache.")
        return old
    mask = _mask(cases, hashes, slots, audit)
    if not (mask.sum(1) == 657).all() or mask[:,audit].any():
        raise RuntimeError("Invalid patient exclusion mask")
    interim = root / (VIEWS + ".partial")
    views, held, digests = [], [], []
    bank = torch.empty((682,768), dtype=torch.float32, device="cpu")
    targets = torch.empty((N,3,768), dtype=torch.float32, device="cpu")
    first_key = {}
    report = dict(status="building", inputs=key, n_train_views=N, training_patients=658,
                  holdout_patients=24, bank_rows=682, valid_kl_keys=657,
                  per_task=dict(Counter(patients[i]["task"] for i in slots)),
                  roi_rule="> -900 HU fraction >= .50; odd uniform; even uniform top variance quartile; center fallback",
                  bank_rule="first clean t for 658, audit-only separate windows for 24; hold, self and equal SHA masked",
                  views_shape=[N,1,WIDTH,WIDTH,WIDTH], student_bytes=N*STEP_BYTES)
    cursor = 0
    jobs = []
    with interim.open("wb") as out, ThreadPoolExecutor(max_workers=4) as loader, \
            ThreadPoolExecutor(max_workers=1) as writer, sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        # Two batches of lookahead, ordered consumption independent of I/O completion.
        for first in range(0, N, BATCH):
            while cursor < min(N, first + BATCH * 3):
                jobs.append(loader.submit(_window, cursor, patients[slots[cursor]]))
                cursor += 1
            batch = [jobs.pop(0).result() for _ in range(BATCH)]
            clean = np.stack([row[0] for row in batch])[:, None]
            student = np.stack([row[1] for row in batch])[:, None]
            check()
            write = writer.submit(_write_batch, out, clean, student)
            ct = torch.from_numpy(clean).to(DEVICE, dtype=torch.float32)
            shifted = torch.from_numpy(student).to(DEVICE, dtype=torch.float32)
            roi, starts, counts = _regions(shifted, first)
            # The shifts are at most two voxels, less than half of an 8-voxel patch.
            # Hence the nearest clean teacher sub-grid has exactly the same patch indices.
            idx = torch.from_numpy(_indices(starts)).to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = teacher(ct)
                t = _unit(head, z, 24**3)
                sub = z.gather(1, idx.unsqueeze(-1).expand(-1,-1,864))
                tsub = _unit(head, sub, 12**3)
                tloc = _unit(head, teacher(roi), 12**3)
            triplet = torch.stack((t,tloc,tsub), dim=1).cpu()
            if not torch.all((triplet.norm(dim=-1)-1).abs() < 1e-5):
                raise FloatingPointError(f"Nonfinite or zero teacher target at slot {first}")
            targets[first:first+BATCH] = triplet
            for b, (_, _, info) in enumerate(batch):
                k = slots[first+b]
                if k not in first_key:
                    first_key[k] = first+b
                    bank[k] = triplet[b,0]
                info.update(roi_start=starts[b], n_eligible=counts[b], bank_row=k)
                views.append(info)
            digests.append(write.result())
            n = first + BATCH
            if n == 32 or n % 100 == 0:
                elapsed = time.monotonic()-started
                print("B1", n, "views elapsed_s", round(elapsed,2),
                      "projected_s", round(elapsed*(N+len(audit))/n,2), flush=True)
        if len(first_key) != 658 or set(first_key).intersection(audit):
            raise RuntimeError("Teacher bank includes held training-only patients before audit")
        for first in range(0, len(audit), BATCH):
            check()
            rows = audit[first:first+BATCH]
            pending = [loader.submit(_window, N+first+b, patients[k], True) for b,k in enumerate(rows)]
            batch = [f.result() for f in pending]
            held.extend(r[2] for r in batch)
            ct = torch.from_numpy(np.stack([r[0] for r in batch])[:,None]).to(DEVICE,dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                bank[rows] = _unit(head, teacher(ct), 24**3).cpu()
            if not torch.all((bank[rows].norm(dim=-1)-1).abs() < 1e-5):
                raise FloatingPointError("Nonfinite or zero held-out key")
        out.flush()
        os.fsync(out.fileno())
    if interim.stat().st_size != STEPS * STEP_BYTES:
        raise IOError("Incomplete B1 stream")
    idx = _indices([v["roi_start"] for v in views])
    tmp = root / (TARGETS+".partial")
    with tmp.open("wb") as f:
        np.savez(f, bank=bank.numpy(), targets=targets.numpy(), idx=idx, mask=mask)
        f.flush()
        os.fsync(f.fileno())
    report.update(status="complete", targets_sha256=_sha(tmp.read_bytes()),
                  bank_sha256=_sha(bank.numpy()), mask_sha256=_sha(mask),
                  aligned_views_sha256=_digest(views), holdout_windows=held, train_windows=views,
                  per_step_clean_student_sha256=digests, student_hash_list_sha256=_digest([d[1] for d in digests]),
                  fallback_views=sum(v["n_eligible"]==0 for v in views),
                  bank_case_order=cases, wall_seconds=time.monotonic()-started)
    report["cache_sha256"] = _digest(report)
    interim.replace(root / VIEWS)
    tmp.replace(root / TARGETS)
    tmp = root / (MANIFEST+".partial")
    tmp.write_text(json.dumps(report, allow_nan=False, sort_keys=True)+"\n")
    tmp.replace(root / MANIFEST)
    return _receipt(root)


class ViewStream:
    """Read-only, one-based random access, with a digest check on every batch."""
    def __init__(self, root):
        root = Path(root)
        self.receipt = _receipt(root)
        self.path = root / VIEWS
        self.sha256 = self.receipt["cache_sha256"]
        with np.load(root / TARGETS, allow_pickle=False) as a:
            self.bank, self.targets, self.idx, self.mask = [
                torch.from_numpy(a[key]).to(DEVICE) for key in ("bank","targets","idx","mask")]
        if (self.bank.shape != (682,768) or self.bank.dtype != torch.float32
                or self.targets.shape != (N,3,768) or self.idx.shape != (N,1728)
                or self.mask.shape != (N,682) or not (self.mask.sum(1)==657).all()):
            raise ValueError("Invalid B1 payload metadata")

    def batch(self, step):
        if not 1 <= step <= STEPS:
            raise IndexError("Stage I has exactly 500 one-based steps")
        chunk = slice((step-1)*BATCH, step*BATCH)
        data = np.fromfile(self.path, dtype=np.float16, count=STEP_BYTES//2, offset=(step-1)*STEP_BYTES)
        if _sha(data) != self.receipt["per_step_clean_student_sha256"][step-1][1]:
            raise IOError(f"Stage I stream corrupt at step {step}")
        ct = torch.from_numpy(data.reshape(SHAPE)).to(DEVICE, dtype=torch.float32)
        t, tloc, tsub = self.targets[chunk].unbind(1)
        return ct, t, tloc, tsub, self.idx[chunk], self.mask[chunk]
