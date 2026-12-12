"""Paired full-volume organ inference and surface metrics on each native CT grid."""

import json
import time

import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_from_to
from torch.nn.attention import SDPBackend, sdpa_kernel

from iter2_runtime import io_slot
from organ_data import BATCH, WIDTH, bounds, read_windows, windows, write_json
from pilot_runner import _surface_impl


NSD_MM = 2.0


def gaussian():
    coord = (torch.arange(WIDTH, device="cuda", dtype=torch.float32) - (WIDTH - 1) / 2) / (WIDTH / 8)
    one = torch.exp(-.5 * coord.square())
    return (one[:, None, None] * one[None, :, None] * one[None, None, :]).clamp_min(1e-7)


@torch.inference_mode()
def warm(net, arm, channels, calibration):
    with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for b in range(1, BATCH + 1):
            ct = torch.zeros(b, 1, WIDTH, WIDTH, WIDTH, device="cuda", dtype=torch.bfloat16)
            if arm == "E2":
                state = net.prefix(ct)
                for depth in (8, 12, 16):
                    net.finish(*state, depth)
                net.route(ct, calibration["tau_bg"], calibration["tau_deep"], out_channels=channels)
            else:
                net(ct)
    torch.cuda.synchronize()


@torch.inference_mode()
def predict(net, study, arm, case, shape, weight, mode, calibration):
    origins = windows(shape)
    channels = len(study.regions)
    torch.cuda.synchronize()
    start = time.monotonic()
    scores = torch.zeros((channels, *shape), dtype=torch.float32, device="cuda")
    denom = torch.zeros(shape, dtype=torch.float32, device="cuda")
    counts = torch.zeros(3, dtype=torch.long, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for offset in range(0, len(origins), BATCH):
            batch = origins[offset:offset + BATCH]
            images, _ = read_windows(study, [(case, s) for s in batch])
            inp = torch.from_numpy(images).to(device="cuda", dtype=torch.bfloat16)
            if mode == "routed":
                y, tier = net.route(inp, calibration["tau_bg"], calibration["tau_deep"],
                                    shallow_depth=8, out_channels=channels)
                counts += torch.stack([(tier == i).sum() for i in range(3)])
            elif arm == "E2":
                y = net.fixed(inp, 12 if mode == "fixed_L12" else 16)[:, :channels]
            else:
                y = net(inp)[:, :channels]
            for i, origin in enumerate(batch):
                dst, src = bounds(shape, origin, WIDTH)
                w = weight[src]
                scores[(slice(None), *dst)] += y[(i, slice(None), *src)].float() * w
                denom[dst] += w
    if not bool((denom > 0).all() & torch.isfinite(scores).all()):
        raise ValueError(f"Uncovered voxels or non-finite predictions in {case}")
    positive = scores.div_(denom.unsqueeze(0)) > 0
    labels = positive[0].to(torch.uint8)
    if channels == 2:
        # In native label space tumor is class 2, hence also part of the union region.
        labels.masked_fill_(positive[1], 2)
    mask = labels.cpu().numpy()
    torch.cuda.synchronize()
    routing = counts.tolist() if mode == "routed" else None
    if routing is not None and sum(routing) != len(origins):
        raise RuntimeError("Routed tier counts do not cover every input window")
    return mask, dict(sliding_seconds=time.monotonic() - start, windows=len(origins), tier_counts=routing)


def region_stats(pred, truth, spacing, surface):
    pred_count, true_count = int(pred.sum()), int(truth.sum())
    tp = int(np.count_nonzero(pred & truth))
    denominator = pred_count + true_count
    dice = 2 * tp / denominator if denominator else 1.0
    if pred_count and true_count:
        distance, nsd_at = surface
        nsd = float(nsd_at(distance(truth, pred, spacing), NSD_MM))
    else:
        nsd = float(denominator == 0)
    if not np.isfinite(nsd):
        raise RuntimeError("Non-finite native surface Dice")
    return dict(dice=dice, nsd=nsd, pred_voxels=pred_count, true_voxels=true_count,
                true_positive_voxels=tp)


def summarize(study, cases):
    summary = {}
    for mode, records in cases.items():
        values = list(records.values())
        by_region = {}
        for name in study.regions:
            rows = [r["regions"][name] for r in values]
            present = [r for r in rows if r["true_voxels"]]
            nonempty = [r for r in rows if r["pred_voxels"] or r["true_voxels"]]
            by_region[name] = dict(dice=float(np.mean([r["dice"] for r in rows])),
                                   nsd=float(np.mean([r["nsd"] for r in rows])),
                                   positive_reference_cases=len(present), both_empty_cases=len(rows) - len(nonempty),
                                   positive_reference_dice=float(np.mean([r["dice"] for r in present])) if present else None,
                                   positive_reference_nsd=float(np.mean([r["nsd"] for r in present])) if present else None,
                                   nonempty_union_dice=float(np.mean([r["dice"] for r in nonempty])) if nonempty else None,
                                   nonempty_union_nsd=float(np.mean([r["nsd"] for r in nonempty])) if nonempty else None,
                                   missed_positive_cases=sum(r["pred_voxels"] == 0 for r in present))
        seconds = sum(r["seconds_to_native_mask"] for r in values)
        summary[mode] = dict(regions=by_region, mean_fg_dice=float(np.mean([r["dice"] for r in by_region.values()])),
                             mean_fg_nsd=float(np.mean([r["nsd"] for r in by_region.values()])),
                             seconds_to_native_masks=seconds, mean_native_seconds_per_case=seconds / len(values),
                             sliding_seconds=sum(r["sliding_seconds"] for r in values),
                             windows=sum(r["windows"] for r in values))
        if mode == "routed":
            summary[mode]["tier_counts"] = np.sum([r["tier_counts"] for r in values], axis=0).tolist()
    if "routed" in summary:
        summary["routed"]["speedup_vs_fixed_L16_native"] = (
            summary["fixed_L16"]["seconds_to_native_masks"] / summary["routed"]["seconds_to_native_masks"]
        )
    return summary


def evaluate(net, study, arm, val, directory, calibration):
    modes = ["fixed_L16", "fixed_L12", "routed"] if arm == "E2" else ["fixed_L16" if arm == "S0" else "fixed_L8"]
    cases = {mode: {} for mode in modes}
    net.zero_grad(set_to_none=True)
    net.eval().requires_grad_(False)
    weight = gaussian()
    warm(net, arm, len(study.regions), calibration)
    with io_slot():
        surface = _surface_impl()
    for i, case in enumerate(val):
        # One patient is one I/O slot. No work is prefetched across an exclusive KiTS benchmark.
        with io_slot():
            meta = json.loads((study.cache / case / "geometry.json").read_text())
            native = nib.as_closest_canonical(nib.load(meta["native_mask_file"]))
            if (list(native.shape) != meta["native_ras_shape"]
                    or not np.allclose(native.affine, meta["native_ras_affine"], rtol=0, atol=1e-5)):
                raise ValueError(f"Native grid changed after preparation for {case}")
            truth = np.asarray(native.dataobj, dtype=np.uint8)
            order = modes[i % len(modes):] + modes[:i % len(modes)]
            for mode in order:
                start = time.monotonic()
                mask, row = predict(net, study, arm, case, tuple(meta["shape"]), weight, mode, calibration)
                predicted = nib.Nifti1Image(mask, np.asarray(meta["affine"]))
                native_pred = np.asarray(resample_from_to(predicted, (native.shape, native.affine),
                                                         order=0, cval=0).dataobj)
                row["seconds_to_native_mask"] = time.monotonic() - start
                row["regions"] = {}
                for j, name in enumerate(study.regions):
                    p = native_pred > 0 if j == 0 else native_pred == 2
                    y = truth > 0 if j == 0 else truth == 2
                    row["regions"][name] = region_stats(p, y, meta["native_spacing_mm"], surface)
                cases[mode][case] = row
            write_json(directory / "eval_cases" / f"{case}.json",
                       dict(case=case, policy_order=order, metrics={m: cases[m][case] for m in modes}))
        if (i + 1) % 5 == 0 or i + 1 == len(val):
            print(study.dataset, arm, f"native-grid evaluation {i+1}/{len(val)}", flush=True)
    return dict(cases=cases, means=summarize(study, cases), nsd_tolerance_mm=NSD_MM,
                grid="Case-native RAS+ reference geometry; nearest-neighbor resampling of the final labels",
                blending="Half-patch stride, Gaussian-weighted pre-sigmoid logits, regions thresholded at zero",
                empty_case_convention="Both empty = 1; exactly one empty = 0. Positive-reference and nonempty-union means also supplied.",
                timing="Synchronized sliding inference and latency through native label resampling; scores excluded. Paired rotated policy order.")
