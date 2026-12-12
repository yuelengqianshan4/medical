"""Paired fast_1view KiTS23 inference, on one scheduler-assigned physical GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

DATA = Path("/data2/primus-baseline/loop-v2")
ROOT = DATA / "stage3-clean"
PAUSE = DATA / "locks/PAUSE_IO"
BATCH = 8
EXPECTED_WINDOWS = 9949
QUANTILES = {"three_tier_conservative": .35, "three_tier_balanced": .50,
             "three_tier_fast": .65}


def blend_window(canvas, counts, region, logits, gauss):
    """Accumulate one real window into the FP16 Gaussian canvas in source order."""
    spatial = region[1:] if len(region) == canvas.ndim else region
    canvas[(slice(None), *spatial)].add_(logits.to(canvas.dtype) * gauss)
    counts[spatial].add_(gauss)


def test_blend():
    import torch
    # Two overlapping windows, one routed to background. Unequal weights
    # distinguish an omitted denominator update from the correct mean.
    gauss = torch.tensor([[[.25, 1.]]])
    canvas = torch.zeros(3, 1, 1, 3)
    counts = torch.zeros(1, 1, 3)
    blank = torch.full((3, 1, 1, 2), -8.)
    fg = torch.tensor([1., 2., 4.]).view(3, 1, 1, 1).expand_as(blank)
    blend_window(canvas, counts, (..., slice(0, 2)), blank, gauss)
    expected = blank * gauss
    torch.testing.assert_close(canvas[..., :2], expected, rtol=0, atol=0)
    torch.testing.assert_close(counts[..., :2], gauss, rtol=0, atol=0)
    blend_window(canvas, counts, (..., slice(1, 3)), fg, gauss)
    target = torch.tensor([.25, 1.25, 1.]).view_as(counts)
    torch.testing.assert_close(counts, target, rtol=0, atol=0)
    stitched = (canvas / counts)[:, 0, 0, 1]
    torch.testing.assert_close(stitched, (-8 + .25 * fg[:, 0, 0, 0]) / 1.25)
    return {"tier0_logits": [-8., -8., -8.], "overlap_denominator": float(counts[0, 0, 1]),
            "overlap_logits": stitched.tolist(), "passed": True}


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                   text=True, timeout=8).strip()


class ExclusiveGPU:
    """The parent owns the flock and PAUSE_IO. Sample other CUDA contexts during work."""
    def __init__(self, benchmark):
        self.benchmark = benchmark
        self.index = os.environ.get("CUDA_VISIBLE_DEVICES")
        if self.index not in ("0", "1"):
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the single locked physical GPU index")
        self.stop = threading.Event()
        self.error = None
        self.samples = 0
        self.first = self.last = None

    def sample(self):
        if self.benchmark and not PAUSE.is_file():
            raise RuntimeError(f"Benchmark requires the scheduler's {PAUSE}")
        rows = smi("-i", self.index, "--query-compute-apps=gpu_uuid,pid")
        for line in rows.splitlines():
            uuid, pid = (field.strip() for field in line.split(","))
            if uuid.lower() != self.uuid.lower() or int(pid) != os.getpid():
                raise RuntimeError(f"GPU {self.index} exclusivity lost: {line}")
        self.last = time.time()
        self.samples += 1

    def _poll(self):
        while not self.stop.wait(2):
            try:
                self.sample()
            except Exception as exc:
                self.error = exc
                return

    def check(self):
        if self.error is not None:
            raise RuntimeError("Exclusive GPU monitoring failed") from self.error

    def __enter__(self):
        values = smi("-i", self.index, "--query-gpu=index,uuid,name,memory.used,utilization.gpu")
        index, self.uuid, self.name, memory, utilization = (s.strip() for s in values.split(","))
        if index != self.index or "RTX PRO 6000" not in self.name.upper():
            raise RuntimeError(f"Unexpected benchmark GPU: {values}")
        limit = 2000 if index == "0" else 2500
        if int(memory) >= limit or (index == "0" and int(utilization) != 0):
            raise RuntimeError(f"Assigned GPU failed idle admission: {values}")
        self.sample()
        self.first = self.last
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, value, traceback):
        self.stop.set()
        self.thread.join()
        if kind is None:
            self.check()
            self.sample()

    def evidence(self):
        return {"physical_gpu": int(self.index), "uuid": self.uuid, "name": self.name,
                "pid": os.getpid(), "sample_interval_s": 2, "num_samples": self.samples,
                "first_sample_unix": self.first, "last_sample_unix": self.last}


@dataclass
class LabelWindows:
    coords: list
    foreground: object
    masses: object
    tumor_windows: object
    tumor_mask: object
    tumor_box_intersections: list
    tumor_voxels: int

    def audit(self, ids):
        import numpy as np
        if len(ids) != len(self.coords):
            raise ValueError("Routes and annotation windows disagree")
        ids = np.asarray(ids)
        skipped = ids == 0
        left = 0
        if np.any(skipped & self.tumor_windows):
            cover = np.zeros_like(self.tumor_mask)
            for route, intersection in zip(ids, self.tumor_box_intersections):
                if route != 0 and intersection is not None:
                    cover[intersection] = True
            left = int(np.count_nonzero(self.tumor_mask & ~cover))
        return {"gt_fg_windows_skipped": int(np.count_nonzero(skipped & self.foreground)),
                "gt_tumor_windows_skipped": int(np.count_nonzero(skipped & self.tumor_windows)),
                "gt_tumor_voxels_uncovered": left, "gt_tumor_voxels": self.tumor_voxels}


def label_windows(data, case, fv):
    import blosc2
    import numpy as np
    import torch
    from pilot_runner import _bounds
    label = np.asarray(blosc2.open(str(data / (case + "_seg.b2nd")), mode="r")[:])
    if label.ndim != 4 or label.shape[0] != 1:
        raise ValueError(f"Invalid segmentation for {case}: {label.shape}")
    # Apply exactly the CT's symmetric padding and nnUNet step calculation.
    padded, coords, _ = fv.pad_and_steps(torch.from_numpy(label), torch.device("cpu"))
    seg = padded[0].numpy()
    if seg.min() < -1 or seg.max() > 3:
        raise ValueError(f"Unexpected preprocessed label values in {case}")
    tumor = seg == 2
    box = _bounds(tumor)
    cropped = tumor[box].copy() if box is not None else np.zeros((0, 0, 0), dtype=bool)
    max_label, tumor_windows, intersections = [], [], []
    for c in coords:
        spatial = fv.region(c)[1:]
        max_label.append(seg[spatial].max())
        intersection = None
        if box is not None:
            local = tuple(slice(max(w.start, b.start) - b.start, min(w.stop, b.stop) - b.start)
                          for w, b in zip(spatial, box))
            if all(s.stop > s.start for s in local):
                intersection = local
        intersections.append(intersection)
        tumor_windows.append(intersection is not None and cropped[intersection].any())
    maximum = np.asarray(max_label)
    return LabelWindows(coords, maximum > 0, maximum >= 2, np.asarray(tumor_windows),
                        cropped, intersections, int(cropped.sum()))


def select_thresholds(probabilities, foreground, masses):
    import numpy as np
    p = np.asarray(probabilities, dtype=np.float64)
    fg, mass = np.asarray(foreground, bool), np.asarray(masses, bool)
    if p.shape != (len(fg), 2) or not fg.any() or not mass.any() or not np.isfinite(p).all():
        raise ValueError("Calibration cohort lacks valid foreground and lesion scores")
    # The routing rule skips strictly below tau. Ties at the allowable order
    # statistic therefore keep their full recall, including for small cohorts.
    def bound(mask, recall_per_thousand):
        scores = np.sort(p[mask, 0])
        allowed_misses = len(scores) * (1000 - recall_per_thousand) // 1000
        return scores[allowed_misses]
    tau_bg = float(min(.15, bound(fg, 995), bound(mass, 998)))
    return {"tau_bg": tau_bg,
            "tau_deep": {k: float(np.quantile(p[fg, 1], q)) for k, q in QUANTILES.items()},
            "windows": len(p), "gt_fg_windows": int(fg.sum()), "gt_masses_windows": int(mass.sum()),
            "fg_window_recall": float(np.mean(p[fg, 0] >= tau_bg)),
            "masses_window_recall": float(np.mean(p[mass, 0] >= tau_bg))}


def calibrate(model, train, data, fv, dev, guard):
    import numpy as np
    import torch
    from pilot_runner import _diameters
    chosen = random.Random(17).sample(sorted(train), 32)
    p, fg, masses, oracle = [], [], [], []
    for case in chosen:
        guard.check()
        _, _, image, _, _ = fv.read_case(data, case, True)
        labels = label_windows(data, case, fv)
        volume, coords, _ = fv.pad_and_steps(image, dev)
        if coords != labels.coords:
            raise ValueError(f"Train CT/label window mismatch: {case}")
        diameter = _diameters().get(case)
        if (diameter is not None and float(diameter) <= 4 and labels.tumor_voxels
                and (~labels.foreground).any() and len(oracle) < 2):
            oracle.append(case)
        for start in range(0, len(coords), BATCH):
            x = torch.stack([volume[fv.region(c)] for c in coords[start:start+BATCH]])
            h6, _, _ = model.prefix(x)
            p.append(model.gate(h6).float().sigmoid().cpu().numpy())
        fg.append(labels.foreground)
        masses.append(labels.masses)
        del h6, x, volume, image
    if len(oracle) != 2:
        raise ValueError("Need two training cases with small tumors and real empty windows")
    thresholds = select_thresholds(np.concatenate(p), np.concatenate(fg), np.concatenate(masses))
    return {**thresholds, "fold": 0, "split": "train", "seed": 17, "cases": chosen,
            "deep_quantile_condition": "ground-truth foreground window", "oracle_cases": oracle}


@dataclass(frozen=True)
class Policy:
    name: str
    run: object
    depth: int = 0
    oracle: bool = False


def forward_volume(policy, ct, fv, dev, gauss, truth=None):
    import torch
    from e1_eval import event
    volume, coords, revert = fv.pad_and_steps(ct, dev)
    if truth is not None and coords != truth.coords:
        raise ValueError("CT and audit spatial windows differ")
    start = event(torch)
    canvas = torch.zeros((3, *volume.shape[1:]), dtype=gauss.dtype, device=dev)
    counts = torch.zeros_like(canvas[0])
    codes = []
    for offset in range(0, len(coords), BATCH):
        windows = coords[offset:offset+BATCH]
        x = torch.stack([volume[fv.region(c)] for c in windows])
        if policy.oracle:
            keep = truth.foreground[offset:offset+len(windows)]
            logits = gauss.new_full((len(windows), 3, *fv.PATCH), -8.)
            if keep.any():
                ix = torch.as_tensor(keep.nonzero()[0], device=dev)
                logits.index_copy_(0, ix, policy.run(x.index_select(0, ix)).to(logits.dtype))
            codes.append(torch.as_tensor(keep, device=dev).long() * 2)
        elif policy.depth:
            logits = policy.run(x)
        else:
            logits, ids = policy.run(x)
            codes.append(ids)
        if tuple(logits.shape) != (len(windows), 3, *fv.PATCH):
            raise ValueError(f"Bad window logits for {policy.name}: {logits.shape}")
        for i, c in enumerate(windows):
            blend_window(canvas, counts, fv.region(c), logits[i], gauss)
        del x, logits
    blended = canvas.div_(counts)[(slice(None), *revert)]
    end = event(torch)
    return blended, coords, (torch.cat(codes) if codes else None), (start, end)


def run_case(policy, case, data, fv, dev, gauss, geometry, transfer, truth):
    from e1_eval import seconds
    began = time.perf_counter()
    _, props, ct, _, read_s = fv.read_case(data, case, True)
    logits, coords, codes, events = forward_volume(policy, ct, fv, dev, gauss, truth)
    result = fv.copy_for_export(logits, props, geometry, dev, transfer, "gpu")
    host, _, end = result["native"]
    end.synchronize()
    wall = time.perf_counter() - began
    counts = {"total": len(coords)}
    if codes is None:
        ids = [1 if policy.depth == 8 else 2] * len(coords)
        counts[f"fixed_L{policy.depth}"] = len(coords)
    else:
        ids = codes.tolist()
        if any(i not in (0, 1, 2) for i in ids):
            raise ValueError("Unknown routing decision")
        counts.update(tier0_bg_skip=ids.count(0), tier1_L8=ids.count(1), tier2_L16=ids.count(2))
        if policy.name == "two_tier" and counts["tier1_L8"]:
            raise ValueError("Two-tier ablation took a shallow exit")
    return host, props, {"tier_window_counts": counts, "tier0_false_skip_audit": truth.audit(ids),
                         "timing": {"infer_and_restore_wall_s": wall, "gpu_model_s": seconds(events),
                                    "data_read_s": read_s, "restore_gpu_s": seconds(result["restore_events"])}}


def score(case, pred, props, record):
    from e1_eval import background_counts
    from pilot_runner import native_case_metrics
    began = time.perf_counter()
    clinical = native_case_metrics(case, pred.numpy(), props)
    record["metrics"] = clinical
    record["background"] = background_counts(pred.shape, clinical)
    record["timing"]["metric_eval_s"] = time.perf_counter() - began
    return record


def oracle_test(model, cases, data, fv, dev, gauss, geometry, transfer, guard, audit_file):
    from pilot_runner import atomic_json
    baseline = Policy("fixed_L16", partial(model.fixed, depth=16), 16)
    skip = Policy("oracle", baseline.run, oracle=True)
    rows = {}
    for case in cases:
        guard.check()
        truth = label_windows(data, case, fv)
        metrics = {}
        for policy in (baseline, skip):
            host, props, row = run_case(policy, case, data, fv, dev, gauss, geometry, transfer, truth)
            result = score(case, host, props, row)
            metrics[policy.name] = {"tumor_dice": result["metrics"]["regions"]["tumor"]["dice"],
                                    "background_fp": result["background"]["fp_voxels"],
                                    "spatial_windows": result["tier_window_counts"]}
        delta = 100 * (metrics["oracle"]["tumor_dice"] - metrics["fixed_L16"]["tumor_dice"])
        passed = (abs(delta) < .03 and metrics["oracle"]["background_fp"] <= metrics["fixed_L16"]["background_fp"]
                  and metrics["oracle"]["spatial_windows"]["tier0_bg_skip"] > 0)
        rows[case] = {"policies": metrics, "tumor_dice_delta_pp": delta, "passed": passed}
    passed = len(rows) == 2 and all(row["passed"] for row in rows.values())
    evidence = {"split": "train", "cases": rows, "passed": passed}
    atomic_json(audit_file, evidence)
    if not passed:
        raise RuntimeError(f"Oracle empty-window test failed: {evidence}")
    return evidence


@contextmanager
def compile_policy():
    from torch._inductor import config
    keys = [k for k in config.get_config_copy()
            if k.rsplit(".", 1)[-1] in ("mix_order_reduction", "mix_order_reductions")]
    if not keys:
        raise RuntimeError("Installed Inductor lacks a mix_order_reduction setting")
    with config.patch({k: False for k in keys}):
        yield keys


def compile_model_paths(model, s0, arm_b):
    import torch

    def compile_fn(fn):
        return torch.compile(fn, dynamic=True, fullgraph=True,
                             options={"triton.cudagraphs": False})

    def ct_path(fn):
        graph = compile_fn(fn)
        def invoke(ct):
            for dim in range(1, ct.ndim):
                torch._dynamo.mark_static(ct, dim)
            return graph(ct)
        return invoke

    if arm_b:
        return ct_path(model), None
    model.prefix = ct_path(model.prefix)
    # All fixed and routed real windows share these exact prefix and suffix graphs.
    graphs = {depth: compile_fn(partial(model.finish, depth=depth)) for depth in (8, 12, 16)}
    def finish(tokens, rope, grid, depth):
        for dim in range(1, tokens.ndim):
            torch._dynamo.mark_static(tokens, dim)
        if rope is not None:
            torch._dynamo.mark_static(rope)
        return graphs[depth](tokens, rope, grid)
    model.finish = finish
    return partial(model.fixed, depth=16), ct_path(s0)


def warm_shapes(model, full, s0, arm_b, fv, dev, guard):
    import torch
    records = []
    for n in range(1, BATCH+1):
        guard.check()
        t = time.monotonic()
        ct = torch.zeros(n, 1, *fv.PATCH, device=dev)
        if arm_b:
            full(ct)
        else:
            s0(ct)
            state = model.prefix(ct)
            model.gate(state[0])
            for d in (8, 12, 16):
                model.finish(*state, d)
            # Force the same branch used by mixed groups with contiguous,
            # index-selected residuals. All compact widths 1..B-1 are warmed.
            if n > 1:
                ids = torch.zeros(n, device=dev, dtype=torch.long)
                for code in (1, 2):
                    ids[:-1] = code
                    model.route_state(state, ids)
            model.route_state(state, torch.zeros(n, device=dev, dtype=torch.long))
            del state
        torch.cuda.synchronize(dev)
        records.append({"batch": n, "wall_s": time.monotonic()-t})
    return records


def summarize(rows):
    from pilot_runner import aggregate_case_metrics
    from e1_eval import aggregate_background
    clinical = aggregate_case_metrics({c: r["metrics"] for c, r in rows.items()})
    if clinical["cases"] != 98:
        raise ValueError("Incomplete clinical cohort")
    background = aggregate_background(rows)
    totals = {}
    for key in ("tier_window_counts", "timing", "tier0_false_skip_audit"):
        totals[key] = {k: sum(r[key].get(k, 0) for r in rows.values())
                       for k in set().union(*(r[key] for r in rows.values()))}
    counts = totals["tier_window_counts"]
    if counts["total"] != EXPECTED_WINDOWS or sum(v for k, v in counts.items() if k != "total") != EXPECTED_WINDOWS:
        raise ValueError(f"Expected {EXPECTED_WINDOWS} real windows: {counts}")
    if "tier0_bg_skip" in counts:
        blocks = 6*counts["tier0_bg_skip"] + 8*counts["tier1_L8"] + 16*counts["tier2_L16"]
        totals["mean_blocks_per_window"] = blocks / EXPECTED_WINDOWS
        totals["decoder_window_inputs"] = EXPECTED_WINDOWS - counts["tier0_bg_skip"]
    else:
        depth = next(k for k in counts if k.startswith("fixed_L"))
        totals["mean_blocks_per_window"] = int(depth.split("L")[-1])
        totals["decoder_window_inputs"] = EXPECTED_WINDOWS
    skipped = totals["tier0_false_skip_audit"]
    skipped["gt_tumor_voxel_recall_after_tier0"] = 1.0 - skipped["gt_tumor_voxels_uncovered"] / skipped["gt_tumor_voxels"]
    metrics = {"mean_fg_dice": clinical["mean_fg_dice"], "mean_nsd": clinical["mean_nsd"],
               "kidney_masses_dice": clinical["regions"]["kidney_and_masses"]["dice"],
               "masses_dice": clinical["regions"]["masses"]["dice"],
               "tumor_dice": clinical["regions"]["tumor"]["dice"],
               "boundary_1p15_5mm_recall": clinical["boundary_recall"],
               "bg_fpr_pct": 100*background["pooled_rate"]}
    safety = {"small_tumor_le4cm": clinical["small_tumor"], "cyst_positive": clinical["cyst_positive"],
              "zero_overlap_tumor_cc": clinical["zero_overlap_tumor_components"],
              "gt_tumor_cc": clinical["tumor_components"], "zero_overlap_tumor_cases": clinical["zero_overlap_tumor_cases"],
              "case_00417": clinical["case_00417"],
              "sentinel_tumor_dice": {c: rows[c]["metrics"]["regions"]["tumor"]["dice"]
                                     for c in ("case_00180", "case_00424", "case_00417")}}
    return {**totals, "n_cases": len(rows), "mean_fg_dice": clinical["mean_fg_dice"],
            "metrics_all_98": metrics, "safety_subgroups": safety, "clinical": clinical,
            "background": background}


def evaluate(args, guard, directory):
    import numpy as np
    import torch
    from torch._dynamo.utils import counters
    from clean_models import build_clean, build_arm_b
    from data_stage import resolve_data_dir
    import evaluate as legacy
    import fast_val as fv
    import pilot_runner as pilot
    from e1_eval import checkpoint_model
    from e1_train import file_sha

    dev = torch.device("cuda", 0)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("An exclusive run requires a single visible device")
    torch.cuda.set_device(dev)
    actual_uuid = str(torch.cuda.get_device_properties(dev).uuid)
    if actual_uuid.lower().removeprefix("gpu-") != guard.uuid.lower().removeprefix("gpu-"):
        raise ValueError("CUDA device UUID and physical nvidia-smi device disagree")
    torch.manual_seed(17)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)

    data, val = fv.check_data(SimpleNamespace(data_dir=resolve_data_dir(), calibration_cases=False,
                             cases=None, limit=None, mode="fast_1view"))
    split = json.loads((fv.DATA/"splits_final.json").read_text())[0]
    train = set(split["train"])
    if len(train) != 391 or len(val) != 98 or set(val) != set(split["val"]) or train & set(val):
        raise ValueError("Unexpected KiTS23 fold 0 cohort")
    order = fv.workload_order(val, data)
    if len(order) != 98 or set(order) != set(val):
        raise ValueError("Invalid validation case order")
    arm_b = args.command == "arm_b_eval"
    model = build_arm_b() if arm_b else build_clean(bridges=args.bridges)
    path = directory / "checkpoint_final.pt"
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state["model"], strict=True)
    del state
    model = model.to(dev).eval().requires_grad_(False)
    checkpoint = {"path": str(path), "sha256": file_sha(path)}
    s0 = s0_ckpt = None
    if not arm_b:
        s0, s0_ckpt = checkpoint_model(torch, "S0", DATA/"stage2/S0", dev)
    geometry = legacy.plans(fv)
    gauss, transfer = fv.gaussian(dev), torch.cuda.Stream(device=dev)
    pilot._surface_impl()
    pilot._diameters()
    evidence = {"schema": "kits23-stage3-interleaved-v1", "status": "preparing", "arm": directory.name,
                "checkpoint": checkpoint, "s0_checkpoint": s0_ckpt, "hardware": guard.evidence(),
                "configuration": {"protocol": "fast_1view", "batch": BATCH, "views": 1,
                    "step_fraction": .5, "real_window_batch": "exact sizes, no tail padding",
                    "precision": "BF16 autocast, Flash SDPA, FP16 Gaussian canvas",
                    "compile": "Inductor, full graph, dynamic batch, CUDA graphs disabled",
                    "end_to_end_clock": "Sum of individually measured CT read through native D2H per case, excludes audit/scoring",
                    "gpu_model_clock": "CUDA events around window extraction, model, route, blend and normalization",
                    "metric_clock": "Elapsed native CPU scoring summed across cases, overlaps GPU work",
                    "metric_units": "fractions except fields with pct (%) or pp (percentage points)",
                    "route_audit_grid": "preprocessed model input; clinical metrics computed on native grid",
                    "case_order": order, "data_dir": str(data), "seed": 17}}
    pilot.atomic_json(directory/"eval.progress.json", evidence)
    per_case = directory/"eval_cases"
    per_case.mkdir(exist_ok=True)
    with compile_policy() as keys, torch.inference_mode(), fv.sdpa_scope("flash"), torch.autocast("cuda", dtype=torch.bfloat16):
        evidence["configuration"]["disabled_inductor_keys"] = keys
        full, s0_path = compile_model_paths(model, s0, arm_b)
        evidence["warmup"] = warm_shapes(model, full, s0_path, arm_b, fv, dev, guard)
        policies = [Policy("fixed_L16", full, 16)]
        if not arm_b:
            calibration = calibrate(model, train, data, fv, dev, guard)
            evidence["calibration"] = calibration
            pilot.atomic_json(directory/"calibration.json", calibration)
            evidence["oracle"] = oracle_test(model, calibration["oracle_cases"], data, fv, dev, gauss,
                                             geometry, transfer, guard, directory/"oracle.json")
            policies += [Policy("S0_L16", s0_path, 16),
                         Policy("fixed_L12", partial(model.fixed, depth=12), 12),
                         Policy("fixed_L8", partial(model.fixed, depth=8), 8)]
            for name, deep in {"two_tier": -float("inf"), **calibration["tau_deep"]}.items():
                policies.append(Policy(name, partial(model.route, tau_bg=calibration["tau_bg"], tau_deep=deep)))
        # Rotate a seed-locked order so the first/last position cycles over every policy.
        random.Random(17).shuffle(policies)
        evidence["policy_rotation"] = [p.name for p in policies]
        graphs = int(counters["stats"]["unique_graphs"])
        by_policy = {p.name: {} for p in policies}
        with ThreadPoolExecutor(max_workers=3) as scorer:
            for i, case in enumerate(order):
                guard.check()
                truth = label_windows(data, case, fv)
                offset = i % len(policies)
                rotation = policies[offset:] + policies[:offset]
                jobs = {}
                for policy in rotation:
                    guard.check()
                    host, props, record = run_case(policy, case, data, fv, dev, gauss, geometry, transfer, truth)
                    jobs[policy.name] = scorer.submit(score, case, host, props, record)
                case_rows = {name: job.result() for name, job in jobs.items()}
                for name, row in case_rows.items():
                    by_policy[name][case] = row
                pilot.atomic_json(per_case/(case+".json"), {"case": case, "policy_order": list(jobs),
                                                            "policies": case_rows})
                pilot.atomic_json(directory/"eval.progress.json", {"status": "evaluating",
                       "complete_cases": i+1, "n_cases": 98, "last_case": case, "hardware": guard.evidence()})
                print(f"{directory.name}: {i+1}/98 {case}", flush=True)
        summaries = {name: summarize(rows) for name, rows in by_policy.items()}
        new_graphs = int(counters["stats"]["unique_graphs"]) - graphs
    fixed = summaries["fixed_L16"]
    if not arm_b:
        for name, result in summaries.items():
            tm = result["timing"]
            for key, ref in (("fixed_L16", fixed), ("S0_L16", summaries["S0_L16"])):
                tm["speedup_gpu_vs_"+key] = ref["timing"]["gpu_model_s"] / tm["gpu_model_s"]
                tm["speedup_e2e_vs_"+key] = ref["timing"]["infer_and_restore_wall_s"] / tm["infer_and_restore_wall_s"]
            result["mean_fg_drop_from_fixed_L16_pp"] = 100*(fixed["mean_fg_dice"]-result["mean_fg_dice"])
            if name == "two_tier" or name in QUANTILES:
                result["criteria_observed"] = (tm["speedup_e2e_vs_S0_L16"] >= 1.4 and
                    tm["speedup_gpu_vs_S0_L16"] >= 1.5 and result["mean_fg_drop_from_fixed_L16_pp"] <= .5
                    and result["clinical"]["zero_overlap_tumor_cases"] <= 7)
                result["steady_state_criteria_passed"] = result["criteria_observed"] if new_graphs == 0 else None
    if not np.isfinite(fixed["mean_fg_dice"]):
        raise ValueError("Fixed L16 Dice was nonfinite")
    evidence.update(status="complete", fixed_L16_mean_fg_dice=fixed["mean_fg_dice"], policies=summaries,
                    new_compiled_graphs_during_timing=new_graphs, case_files=str(per_case/"case_*.json"),
                    hardware=guard.evidence())
    return evidence


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("benchmark", "arm_b_eval", "test_blend"))
    cli.add_argument("--bridges", action="store_true")
    args = cli.parse_args()
    if args.bridges and args.command != "benchmark":
        cli.error("--bridges applies to benchmark only")
    if args.command == "test_blend":
        print(json.dumps(test_blend()))
        return
    here = Path(__file__).resolve().parent
    sys.path.extend(str(here.parent / p) for p in ("infra", "stage1", "stage2", ".", "v3"))
    import pilot_runner as pilot
    pilot.CACHE, pilot.BENCH = ROOT/"cache", ROOT/"infra"
    pilot.setup_env()
    arm = "Arm_B" if args.command == "arm_b_eval" else ("E2_BridgedPrefix" if args.bridges else "E2_Clean")
    directory = ROOT / arm
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with ExclusiveGPU(args.command == "benchmark") as guard:
            result = evaluate(args, guard, directory)
        result["hardware"] = guard.evidence()
        pilot.atomic_json(directory/"eval.json", result)
    except Exception as exc:
        pilot.atomic_json(directory/"eval.error.json", {"status": "failed", "error": str(exc),
                                                       "type": type(exc).__name__})
        raise


if __name__ == "__main__":
    main()
