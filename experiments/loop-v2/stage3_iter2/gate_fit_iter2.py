"""Fit the KiTS gate on frozen, real sliding-window residuals and independent calibration patients."""
import argparse
import json
import math
import os
import random
import time
from types import SimpleNamespace

from iter2_runtime import CACHE, ROOT, atomic_json, bootstrap, file_sha

DIRECTORY = ROOT / "E2_V2"
SEED = 17
FIT_BATCH = 16
WINDOW_BATCH = 8
EPOCHS = 6
POLICY_QUANTILES = {"three_tier_L8_balanced": .50, "three_tier_L8_fast": .65,
                    "three_tier_L12_balanced": .55}


def gate_split(fold):
    train, val = fold["train"], fold["val"]
    if (len(train) != 391 or len(set(train)) != 391 or len(val) != 98
            or len(set(val)) != 98 or set(train).intersection(val)):
        raise ValueError("Unexpected official KiTS23 fold-0 patient split")
    sampled = random.Random(SEED).sample(sorted(train), 96)
    return {"gate_train": sampled[:64], "gate_calibration": sampled[64:], "validation": sorted(val)}


def gate_data(fv):
    from data_stage import resolve_data_dir
    data, val = fv.check_data(SimpleNamespace(data_dir=resolve_data_dir(), calibration_cases=False,
                             cases=None, limit=None, mode="fast_1view"))
    split = gate_split(json.loads((fv.DATA / "splits_final.json").read_text())[0])
    if sorted(val) != split["validation"]:
        raise ValueError("Evaluator and gate use different KiTS folds")
    return data, split


def gate_model(checkpoint, device):
    import torch
    import e1_models
    from models_iter2 import ElasticLoopV2
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    student = ElasticLoopV2(e1_models.official())
    student.load_state_dict(saved["model"], strict=True)
    return student.eval().requires_grad_(False).to(device), saved


def gate_window_loss(logits, truth):
    """Native three-region BCE and negative soft Dice computed separately for each window."""
    import torch.nn.functional as F
    logits = logits.float()
    labels = truth.float()
    axes = tuple(range(2, logits.ndim))
    prob = logits.sigmoid()
    overlap = (prob * labels).sum(axes)
    soft_dice = (2 * overlap + 1e-5) / (prob.sum(axes) + labels.sum(axes) + 1e-5)
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none").mean((1, *axes))
    return bce - soft_dice.mean(1)


def gate_shard(model, fv, data, case, cache, device):
    import blosc2
    import numpy as np
    import torch
    from blackwell_opt import _targets
    blob, manifest = cache / (case + ".bin"), cache / (case + ".json")
    files = [data / (case + suffix) for suffix in (".b2nd", "_seg.b2nd", ".pkl")]
    inputs = [[str(path), path.stat().st_size, path.stat().st_mtime_ns] for path in files]
    if blob.exists() and manifest.exists():
        info = json.loads(manifest.read_text())
        if info["inputs"] == inputs and blob.stat().st_size == info["bytes"]:
            return info
    _, _, image, _, _ = fv.read_case(data, case, True)
    labels = torch.from_numpy(np.ascontiguousarray(blosc2.open(str(files[1]), mode="r")[:]))
    if labels.shape != image.shape or labels.min().item() < -1 or labels.max().item() > 3:
        raise ValueError(f"Invalid paired KiTS image and labels for {case}")
    ct, coords, _ = fv.pad_and_steps(image, device)
    seg, seg_coords, _ = fv.pad_and_steps(labels, device)
    if coords != seg_coords:
        raise ValueError(f"Image/label window geometry differs for {case}")
    info = {"case": case, "coords": coords, "inputs": inputs, "has_fg": [], "has_masses": [],
            "loss_L8": [], "loss_L12": [], "loss_L16": [], "gap8": [], "gap12": []}
    temp = blob.with_suffix(".partial")
    with temp.open("wb") as stream:
        for offset in range(0, len(coords), WINDOW_BATCH):
            regions = [fv.region(c) for c in coords[offset:offset + WINDOW_BATCH]]
            x = torch.stack([ct[r] for r in regions])
            y = torch.stack([seg[r] for r in regions])
            target = _targets(y)
            states, rope, grid = model.cycle_states(x)
            h6 = states[0].contiguous()
            dtype = str(h6.dtype).split(".")[-1]
            shape = list(h6.shape[1:])
            if dtype not in ("bfloat16", "float16", "float32") or shape != [8000, 864]:
                raise ValueError(f"Unexpected h6 for {case}: {dtype}, {shape}")
            info.update(dtype=dtype, feature_shape=shape)
            # Store the native residual bits, including FP32 when the model emits FP32.
            h6.cpu().view(torch.uint8).numpy().tofile(stream)
            losses = [gate_window_loss(model.decode(model.exit_tokens(s, rope), grid), target)
                      for s in states]
            maximum = y.flatten(1).amax(1)
            table = torch.stack(((maximum > 0).float(), (maximum >= 2).float(), *losses,
                                 losses[0] - losses[2], losses[1] - losses[2]), dim=1)
            values = table.cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite window target for {case}")
            for col, name in enumerate(("has_fg", "has_masses", "loss_L8", "loss_L12",
                                        "loss_L16", "gap8", "gap12")):
                column = values[:, col].astype(bool) if col < 2 else values[:, col]
                info[name].extend(column.tolist())
            del states, h6, x, y, target
    info["bytes"] = len(coords) * math.prod(shape) * torch.empty((), dtype=getattr(torch, dtype)).element_size()
    if temp.stat().st_size != info["bytes"]:
        raise IOError(f"Truncated residual shard for {case}")
    os.replace(temp, blob)
    atomic_json(manifest, info)
    return info


def gate_preload(shards, cache, n, shape, dtype, row_bytes, report):
    import torch
    bank = torch.empty((n, *shape), dtype=torch.bfloat16)
    block = max(1, min(n, (128 << 20) // row_bytes))
    scratch = None if dtype == bank.dtype else torch.empty((block, *shape), dtype=dtype)
    base = 0
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(12, os.cpu_count() or 1))
        for index, shard in enumerate(shards):
            count = len(shard["coords"])
            case = shard["case"]
            with (cache / (case + ".bin")).open("rb", buffering=0) as stream:
                for row in range(0, count, block):
                    size = min(block, count - row)
                    dest = bank[base + row:base + row + size]
                    native = dest if scratch is None else scratch[:size]
                    raw = memoryview(native.view(torch.uint8).numpy()).cast("B")
                    if stream.readinto(raw) != size * row_bytes:
                        raise IOError(f"Short feature read at {case} window {row}")
                    if scratch is not None:
                        dest.copy_(native)
                if stream.read(1):
                    raise IOError(f"Unexpected trailing feature bytes for {case}")
            base += count
            report("preloading_gate_features", {"patients": index + 1, "windows": base, "total_windows": n})
    finally:
        torch.set_num_threads(threads)
    return bank


def gate_optimize(student, shards, cache, device, report):
    import numpy as np
    import torch
    import torch.nn.functional as F
    if not shards or any(len(entry[key]) != len(entry["coords"]) for entry in shards
                         for key in ("has_fg", "has_masses", "gap8")):
        raise ValueError("Feature windows and gate targets do not align within each patient")
    def flatten(key):
        return np.concatenate([entry[key] for entry in shards])
    fg, mass, gap8 = flatten("has_fg").astype(bool), flatten("has_masses").astype(bool), flatten("gap8")
    if not fg.any() or not mass.any() or fg.all() or np.any(mass & ~fg) or not np.isfinite(gap8).all():
        raise ValueError("Gate training lacks a valid foreground/background/masses distribution")
    cutoff = float(np.median(gap8[fg]))
    targets = torch.from_numpy(np.stack((fg, mass, gap8 > cutoff), axis=1)).float().to(device)
    schema = {(x["dtype"], tuple(x["feature_shape"])) for x in shards}
    if len(schema) != 1:
        raise ValueError("Inconsistent residual layout across training patients")
    dtype_name, shape = schema.pop()
    dtype = getattr(torch, dtype_name)
    row_bytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    gate = student.gate.train().requires_grad_(True)
    if {id(p) for p in student.parameters() if p.requires_grad} != {id(p) for p in gate.parameters()}:
        raise RuntimeError("Trainable parameters escaped the gate")
    n = len(fg)
    batches = math.ceil(n / FIT_BATCH)
    cuda = device.type == "cuda"
    optimizer = torch.optim.AdamW(gate.parameters(), lr=.002, weight_decay=.01, fused=cuda)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * batches)
    generator = np.random.default_rng(SEED)
    epochs = []
    load_start = time.monotonic()
    host = gate_preload(shards, cache, n, shape, dtype, row_bytes, report)
    preload_seconds = time.monotonic() - load_start
    bank_bytes = host.numel() * host.element_size()
    gpu_bank = None
    h2d_seconds = 0.
    uploaded_bytes = 0
    upload_start = time.monotonic()
    if cuda:
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(device)
        if free >= bank_bytes + (8 << 30):
            try:
                gpu_bank = torch.empty_like(host, device=device)
            except torch.cuda.OutOfMemoryError:
                pass
        staging = torch.empty((min(n, FIT_BATCH), *shape), dtype=host.dtype, pin_memory=True)
        device_batch = torch.empty_like(staging, device=device)
        transfer_start = torch.cuda.Event(enable_timing=True)
        transfer_done = torch.cuda.Event(enable_timing=True)
        if gpu_bank is not None:
            for lo in range(0, n, len(staging)):
                chunk = host[lo:lo + len(staging)]
                stage = staging[:len(chunk)]
                stage.copy_(chunk)
                transfer_start.record()
                gpu_bank[lo:lo + len(chunk)].copy_(stage, non_blocking=True)
                transfer_done.record()
                transfer_done.synchronize()
                h2d_seconds += transfer_start.elapsed_time(transfer_done) / 1000.
            uploaded_bytes = bank_bytes
            del chunk, host
    bank_location = "cuda" if gpu_bank is not None else "cpu"
    upload_seconds = time.monotonic() - upload_start if gpu_bank is not None else 0.
    report("gate_features_ready", {"preload_seconds": preload_seconds, "upload_wall_seconds": upload_seconds,
                                   "h2d_seconds": h2d_seconds, "bank_bytes": bank_bytes,
                                   "bank_device": bank_location, "pinned_allocations": int(cuda)})
    fit_start = time.monotonic()
    for epoch in range(EPOCHS):
        started = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        order = torch.from_numpy(generator.permutation(n))
        device_order = order.to(device)
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        for lo in range(0, n, FIT_BATCH):
            ids = device_order[lo:lo + FIT_BATCH]
            if gpu_bank is not None:
                h6 = device_batch[:len(ids)]
                torch.index_select(gpu_bank, 0, ids, out=h6)
            elif cuda:
                stage = staging[:len(ids)]
                torch.index_select(host, 0, order[lo:lo + FIT_BATCH], out=stage)
                h6 = device_batch[:len(ids)]
                transfer_start.record()
                h6.copy_(stage, non_blocking=True)
                transfer_done.record()
                transfer_done.synchronize()
                h2d_seconds += transfer_start.elapsed_time(transfer_done) / 1000.
                uploaded_bytes += stage.numel() * stage.element_size()
            else:
                h6 = host.index_select(0, ids).float()
            batch_target = targets.index_select(0, ids)
            batch_fg, batch_mass, batch_hard = batch_target.unbind(1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                fg_logit, mass_logit, hard_logit = gate(h6).float().unbind(1)
            fg_loss = F.binary_cross_entropy_with_logits(fg_logit, batch_fg, weight=1 + 3*batch_mass)
            mass_loss = F.binary_cross_entropy_with_logits(mass_logit, batch_mass)
            hard_terms = F.binary_cross_entropy_with_logits(hard_logit, batch_hard, reduction="none")
            hard_sum = (hard_terms * batch_fg).sum()
            loss = fg_loss + mass_loss + hard_sum / batch_fg.sum().clamp_min(1)
            torch._assert_async(torch.isfinite(loss), "Nonfinite gate fit objective")
            loss.backward()
            optimizer.step()
            schedule.step()
            totals += torch.stack((fg_loss.detach()*len(ids), mass_loss.detach()*len(ids),
                                   hard_sum.detach())).double()
        means = (totals / totals.new_tensor([n, n, int(fg.sum())])).tolist()
        record = {"epoch": epoch+1, "batches": batches, "windows": n,
                  "lr_start": lr, "lr_end": optimizer.param_groups[0]["lr"],
                  "weighted_fg_bce": means[0], "masses_bce": means[1], "hard_foreground_bce": means[2],
                  "wall_seconds": time.monotonic() - started}
        epochs.append(record)
        report("training_gate", record)
    fit_seconds = time.monotonic() - fit_start
    if any(p.grad is not None for name, p in student.named_parameters() if not name.startswith("gate.")):
        raise RuntimeError("Frozen backbone received a gradient")
    gate.eval().requires_grad_(False)
    return {"epochs": epochs, "windows": n, "gt_foreground": int(fg.sum()), "gt_masses": int(mass.sum()),
            "pure_background_fraction": float((~fg).mean()), "gap8_median_on_foreground": cutoff,
            "hard_foreground_windows": int(np.sum(fg & (gap8 > cutoff))), "non_gate_gradients": 0,
            "row_bytes": row_bytes, "shard_bytes": sum(e["bytes"] for e in shards),
            "feature_bank_dtype": "bfloat16", "bank_bytes": bank_bytes, "bank_device": bank_location,
            "preload_seconds": preload_seconds, "upload_wall_seconds": upload_seconds,
            "h2d_seconds": h2d_seconds, "h2d_bytes": uploaded_bytes,
            "pinned_allocations": int(cuda), "fit_seconds": fit_seconds,
            "loss": "weighted foreground BCE + masses BCE + hard BCE averaged over foreground",
            "optimizer": "AdamW", "batch": FIT_BATCH, "lr": .002, "weight_decay": .01,
            "lr_schedule": "cosine per update", "gate_parameters": sum(p.numel() for p in gate.parameters())}


def calibration_window_targets(window):
    """Whole-window and core KiTS foreground/masses indicators on the inference grid."""
    import numpy as np
    if window.shape != (160, 160, 160):
        raise ValueError(f"Expected a 160-voxel KiTS window on each axis; got {window.shape}")
    largest = window.max()
    fg, masses = bool(largest > 0), bool(largest >= 2)
    core_fg = fg and (np.any(window[32:128, 32:128, 32:128] > 0) or np.count_nonzero(window > 0) >= 512)
    core_masses = masses and (np.any(window[24:136, 24:136, 24:136] >= 2)
                              or np.count_nonzero(window >= 2) >= 64)
    return fg, masses, bool(core_fg), bool(core_masses)


def gate_calibration(model, cases, data, fv, device, check=lambda: None):
    import blosc2
    import numpy as np
    import torch
    from sklearn.metrics import roc_auc_score
    from models_iter2 import route_scores, select_thresholds
    from pilot_runner import _diameters
    if len(cases) != 32 or len(set(cases)) != 32:
        raise ValueError("Calibration requires the 32 distinct preselected patients")
    pa, pb, label_rows, oracle = [], [], [], []
    case_windows = {}
    for case in cases:
        check()
        _, _, image, _, _ = fv.read_case(data, case, True)
        raw = np.ascontiguousarray(blosc2.open(str(data / (case + "_seg.b2nd")), mode="r")[:])
        if raw.shape != tuple(image.shape) or raw.min() < -1 or raw.max() > 3:
            raise ValueError(f"Invalid calibration segmentation for {case}")
        seg, label_coords, _ = fv.pad_and_steps(torch.from_numpy(raw), torch.device("cpu"))
        volume, coords, _ = fv.pad_and_steps(image, device)
        if coords != label_coords:
            raise ValueError(f"Calibration geometry differs for {case}")
        seg = seg[0].numpy()
        values = np.asarray([calibration_window_targets(seg[fv.region(c)[1:]]) for c in coords], dtype=bool)
        label_rows.append(values)
        case_windows[case] = len(coords)
        diameter = _diameters().get(case)
        if (len(oracle) < 2 and diameter is not None and float(diameter) <= 4
                and (~values[:, 0]).any() and np.any(seg == 2)):
            oracle.append(case)
        del raw, seg
        for offset in range(0, len(coords), WINDOW_BATCH):
            x = torch.stack([volume[fv.region(c)] for c in coords[offset:offset+WINDOW_BATCH]])
            h6, _, _ = model.prefix(x)
            non_bg, deep = route_scores(model.gate(h6))
            pa.append(non_bg.cpu().numpy())
            pb.append(deep.cpu().numpy())
        del h6, x, volume, image
    p, d = np.concatenate(pa), np.concatenate(pb)
    f, m, core_fg, core_masses = np.concatenate(label_rows).T
    if not np.isfinite(d).all() or not (~f).any():
        raise ValueError("Invalid deep scores or no independent negative controls")
    tau = select_thresholds(p, f, m)
    # A mass can occupy the wider central box or meet its smaller count cutoff alone.
    tau_core = select_thresholds(p, core_fg, core_masses, core=True)
    core_skip = p < tau_core
    core_fg_recall = float((~core_skip[core_fg]).mean())
    core_mass_recall = float((~core_skip[core_masses]).mean())
    if core_fg_recall < .990 or core_mass_recall < .992:
        raise RuntimeError("Core threshold violates the two calibration recall bounds")
    skip = p < tau
    fg_recall, mass_recall = float((~skip[f]).mean()), float((~skip[m]).mean())
    if fg_recall < .995 or mass_recall < .998:
        raise RuntimeError("Selected calibration threshold violates its empirical recall bounds")
    auc = float(roc_auc_score(f, p))
    if len(oracle) != 2:
        raise ValueError("Calibration cohort lacks two small-tumor patients with truly empty windows")
    return {"fold": 0, "split": "train", "seed": SEED, "cases": cases, "case_windows": case_windows,
            "oracle_cases": oracle, "windows": len(p), "gt_fg_windows": int(f.sum()),
            "gt_masses_windows": int(m.sum()), "fg_auroc": auc, "tau_bg": tau,
            "tau_bg_core": tau_core, "tau_deep_core": float(np.quantile(d[f], .55)),
            "core_calibration": {
                "foreground_center": [32, 128], "foreground_min_voxels": 512,
                "masses_center": [24, 136], "masses_min_voxels": 64,
                "gt_core_fg_windows": int(core_fg.sum()), "gt_core_masses_windows": int(core_masses.sum()),
                "core_masses_outside_core_fg_windows": int((core_masses & ~core_fg).sum()),
                "target_core_fg_recall": .990, "target_core_masses_recall": .992,
                "core_fg_recall": core_fg_recall, "core_masses_recall": core_mass_recall,
                "whole_fg_recall": float((~core_skip[f]).mean()), "whole_masses_recall": float((~core_skip[m]).mean()),
                "tier0_windows": int(core_skip.sum()), "tier0_fraction_of_all_windows": float(core_skip.mean()),
                "pure_background_windows_skipped": int((core_skip & ~f).sum()),
                "background_skip_fraction_of_all_windows": float((core_skip & ~f).mean()),
                "background_skip_recall_among_empty": float(core_skip[~f].mean()),
                "deep_quantile": .55, "deep_quantile_condition": "ground-truth whole-window foreground"},
            "tau_deep": {name: float(np.quantile(d[f], q)) for name, q in POLICY_QUANTILES.items()},
            "deep_quantiles": POLICY_QUANTILES, "deep_quantile_condition": "ground-truth foreground window",
            "fg_window_recall": fg_recall, "masses_window_recall": mass_recall,
            "tier0_windows": int(skip.sum()), "gt_empty_windows": int((~f).sum()),
            "pure_background_windows_skipped": int((skip & ~f).sum()),
            "tier0_fraction_of_all_windows": float(skip.mean()),
            "background_skip_fraction_of_all_windows": float((skip & ~f).mean()),
            "background_skip_recall_among_empty": float(skip[~f].mean()),
            "target_auroc_reached": auc >= .96,
            "target_safe_skip_fraction_reached": float((skip & ~f).mean()) >= .38}


def read_gate_manifests(cache, cases, data):
    """Validate the source CT identity and the token/target layout without opening the large binaries."""
    import numpy as np
    shards = []
    for case in cases:
        info = json.loads((cache / (case + ".json")).read_text())
        blob = cache / (case + ".bin")
        files = [data / (case + suffix) for suffix in (".b2nd", "_seg.b2nd", ".pkl")]
        inputs = [[str(path), path.stat().st_size, path.stat().st_mtime_ns] for path in files]
        n = len(info["coords"])
        width = {"float32": 4, "float16": 2, "bfloat16": 2}[info["dtype"]]
        if (info["case"] != case or info["inputs"] != inputs or n < 1 or info["feature_shape"] != [8000, 864]
                or info["bytes"] != n * 8000 * 864 * width or blob.stat().st_size != info["bytes"]
                or len({tuple(row) for row in info["coords"]}) != n):
            raise ValueError(f"Incompatible cached features for {case}")
        for key in ("has_fg", "has_masses", "loss_L8", "loss_L12", "loss_L16", "gap8", "gap12"):
            values = np.asarray(info[key])
            if values.shape != (n,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {case} cached {key}")
        shards.append(info)
    return shards


def cached_gate_training_set(source_sha, cases, data, require_cached):
    directories = CACHE / "gate_h6"
    candidates = sorted(d for d in directories.glob(source_sha + "-*") if d.is_dir())
    errors = []
    for candidate in candidates:
        try:
            return candidate, read_gate_manifests(candidate, cases, data)
        except (ValueError, KeyError, OSError) as exc:
            errors.append(f"{candidate.name}: {exc}")
    if require_cached:
        raise RuntimeError(f"Complete cache for {source_sha} required; checked {errors}")
    return directories / (source_sha + "-h6-v1"), []


def run(require_cached=False):
    import fast_val as fv
    import torch
    from train_stream import CACHED_STEPS, PREFIX_STREAM_SHA
    began = time.monotonic()
    device = torch.device("cuda", 0)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Gate fitting needs one scheduler-assigned CUDA device")
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    data, split = gate_data(fv)
    checkpoint = DIRECTORY / "backbone_final.pt"
    source_sha = file_sha(checkpoint)
    train = json.loads((DIRECTORY / "train.json").read_text())
    if (train.get("status") != "complete" or train.get("checkpoint_sha256") != source_sha
            or train.get("steps") != CACHED_STEPS or train.get("sample_stream_sha256") != PREFIX_STREAM_SHA):
        raise RuntimeError("The backbone checkpoint and its matched 3,750-step training receipt disagree")
    student, original = gate_model(checkpoint, device)
    if (original.get("arm") != "E2_V2" or original.get("steps") != CACHED_STEPS
            or original.get("seed") != SEED or original.get("sample_stream_sha256") != PREFIX_STREAM_SHA
            or original.get("shared_core_grad_divisor") != 1):
        raise ValueError("Got a different supervised endpoint than the seed-17 E2-V2 backbone")
    cache, shards = cached_gate_training_set(source_sha, split["gate_train"], data, require_cached)
    cached_count = len(shards)
    def progress(phase, details):
        atomic_json(DIRECTORY / "gate_fit.progress.json", {"status": phase, "wall_seconds": time.monotonic()-began,
                                                         **details})
        print(f"{phase} {details}", flush=True)
    if cached_count:
        progress("reusing_windows", {"cache": str(cache), "patients": cached_count,
                                    "windows": sum(len(e["coords"]) for e in shards), "backbone_forwards": 0})
    else:
        cache.mkdir(parents=True, exist_ok=True)
        with fv.sdpa_scope("flash"), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i, case in enumerate(split["gate_train"]):
                shards.append(gate_shard(student, fv, data, case, cache, device))
                progress("collecting_windows", {"completed_patients": i+1, "case": case,
                                              "windows": len(shards[-1]["coords"])})
    optimization = gate_optimize(student, shards, cache, device, progress)
    with fv.sdpa_scope("flash"), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        calibration = gate_calibration(student, split["gate_calibration"], data, fv, device)
    output = DIRECTORY / "checkpoint_final.pt"
    keys = {"gate." + k: v.detach().cpu() for k, v in student.gate.state_dict().items()}
    if set(keys) != {k for k in original["model"] if k.startswith("gate.")}:
        raise RuntimeError("Fitted gate keys differ from the supervised checkpoint")
    # Copy all non-gate tensors straight from the original on-disk CPU checkpoint.
    combined = {**original, "schema": "stage3-iter2-fitted-gate-v1", "backbone_sha256": source_sha,
                "gate_seed": SEED, "gate_epochs": EPOCHS, "model": {**original["model"], **keys}}
    temp = output.with_suffix(".partial")
    torch.save(combined, temp)
    os.replace(temp, output)
    evidence = {"status": "complete", "seed": SEED, "fold": 0, "checkpoint": str(output),
                "checkpoint_sha256": file_sha(output), "backbone_checkpoint": str(checkpoint),
                "backbone_sha256": source_sha, "data": str(data), "split": split,
                "window_geometry": {"patch": list(fv.PATCH), "step_fraction": .5, "views": 1},
                "optimization": optimization, "calibration": calibration,
                "cache_reuse": {"path": str(cache), "reused_patients": cached_count,
                                "new_training_patients_forwarded": len(shards) - cached_count,
                                "source_backbone_sha256": source_sha, "shards_retained": True},
                "target_definition": "FP32 per-window (BCE - mean three-region soft Dice); hard8 = gap8 > median(gap8[has_fg])",
                "per_window_targets": {e["case"]: {k: e[k] for k in ("coords", "has_fg", "has_masses",
                     "loss_L8", "loss_L12", "loss_L16", "gap8", "gap12")} for e in shards},
                "elapsed_seconds": time.monotonic()-began, "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device)}
    atomic_json(DIRECTORY / "gate_fit.json", evidence)
    progress("complete", {"checkpoint_sha256": evidence["checkpoint_sha256"], "gate_cal_auroc": calibration["fg_auroc"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-existing-cache", action="store_true",
                        help="Reject incomplete caches before any training-patient forward")
    args = parser.parse_args()
    bootstrap()
    try:
        run(require_cached=args.require_existing_cache)
    except Exception as error:
        atomic_json(DIRECTORY / "gate_fit.error.json", {"status": "failed", "type": type(error).__name__,
                                                        "error": str(error)})
        raise
