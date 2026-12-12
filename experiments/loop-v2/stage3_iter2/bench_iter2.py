"""Exclusive ten-policy KiTS23 fold-0 benchmark for the fitted Iteration-2 gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, partial
import json
import os
import random
import threading
import time

from gate_fit_iter2 import DIRECTORY, POLICY_QUANTILES, SEED, gate_calibration, gate_data, gate_model
from iter2_runtime import DATA, PAUSE_IO, atomic_json, bootstrap, file_sha


@contextmanager
def bench_exclusive(legacy):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("The KiTS Iteration-2 timing benchmark is assigned to physical GPU 1")
    legacy.PAUSE = PAUSE_IO
    owner = PAUSE_IO.read_text()
    if not owner.strip():
        raise RuntimeError("The benchmark pause barrier has no scheduler owner")

    def check_owner():
        try:
            current_owner = PAUSE_IO.read_text()
        except FileNotFoundError:
            current_owner = None
        if current_owner != owner:
            raise RuntimeError("The scheduler lost its PAUSE_IO barrier during the benchmark")

    class Guard(legacy.ExclusiveGPU):
        def __init__(self):
            super().__init__(True)
            self.evidence_lock = threading.Lock()
            self.external_pids = set()
            self.ignored_pids = set()

        def contexts(self):
            check_owner()
            rows = legacy.smi("-i", self.index, "--query-compute-apps=gpu_uuid,pid,used_memory")
            peers = {}
            for line in rows.splitlines():
                guid, pid, memory = (field.strip() for field in line.split(","))
                if guid.lower() == self.uuid.lower() and int(pid) != os.getpid():
                    try:
                        peers[int(pid)] = int(memory)
                    except ValueError as exc:
                        raise RuntimeError(f"Unknown GPU {self.index} memory for external PID {pid}: {memory}") from exc
                    if peers[int(pid)] < 0:
                        raise RuntimeError(f"Unknown GPU {self.index} memory for external PID {pid}: {memory}")
            with self.evidence_lock:
                self.external_pids.update(peers)
                self.last = time.time()
                self.samples += 1
            return peers

        def sample(self):
            previous = {}
            while True:
                peers = self.contexts()
                disappeared = {pid: mib for pid, mib in previous.items() if pid not in peers}
                if disappeared:
                    with self.evidence_lock:
                        self.ignored_pids.update(disappeared)
                    print(f"GPU {self.index} transient probes disappeared after 1 s (PID: MiB): {disappeared}", flush=True)
                for pid, mib in peers.items():
                    if mib >= 256 or pid in previous:
                        raise RuntimeError(f"GPU {self.index} exclusivity lost: PID {pid}, {mib} MiB")
                if not peers:
                    return
                previous = peers
                time.sleep(1)

        def check(self):
            check_owner()
            if self.error is not None:
                raise RuntimeError(str(self.error)) from self.error

        def evidence(self):
            with self.evidence_lock:
                return {**super().evidence(), "pause_io": str(PAUSE_IO), "pause_owner": owner.strip(),
                        "other_compute_pids_observed": sorted(self.external_pids),
                        "transient_probe_pids_ignored": sorted(self.ignored_pids),
                        "transient_probe_limit_mib": 256, "transient_probe_recheck_s": 1,
                        "admission_utilization_pct": 0}

    for attempt in range(8):
        util = int(legacy.smi("-i", "1", "--query-gpu=utilization.gpu"))
        if util == 0:
            break
        if attempt == 7:
            raise RuntimeError(f"GPU 1 did not become idle at benchmark admission ({util}%)")
        time.sleep(1)
    with Guard() as guard:
        yield guard


def bench_compile_gate(gate):
    import torch
    compiled = torch.compile(gate.forward, dynamic=True, fullgraph=True, options={"triton.cudagraphs": False})
    def forward(h6):
        torch._dynamo.mark_static(h6, 1)
        torch._dynamo.mark_static(h6, 2)
        return compiled(h6)
    gate.forward = forward


def bench_warm(legacy, model, full, s0, fv, dev, guard):
    import torch
    records = legacy.warm_shapes(model, full, s0, False, fv, dev, guard)
    for n in range(1, legacy.BATCH+1):
        guard.check()
        x = torch.zeros(n, 1, *fv.PATCH, device=dev)
        state = model.prefix(x)
        # Warm the actual compact L12 finish for widths 1..7 and a homogeneous L12 batch of 8.
        mixed = torch.ones(n, dtype=torch.long, device=dev)
        if n > 1:
            mixed[-1] = 2
        model.route_state(state, mixed, shallow_depth=12)
        model.route_state(state, torch.ones_like(mixed), shallow_depth=12)
        if n > 2:
            model.route_state(state, torch.arange(n, device=dev) % 3, shallow_depth=12)
        torch.cuda.synchronize(dev)
        records[n-1]["l12_compaction_warmed"] = True
    # Latency of the actual post-h6 detector, isolated from transformer and decoder kernels.
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(32):
        model.gate(state[0])
    end.record()
    end.synchronize()
    return records, {"batch": legacy.BATCH, "repetitions": 32, "mean_cuda_ms": begin.elapsed_time(end) / 32}


def bench_case(policy, case, data, fv, dev, gauss, geometry, transfer, truth, legacy, shallow_depth):
    import numpy as np
    from e1_eval import seconds
    began = time.perf_counter()
    _, props, ct, _, read_s = fv.read_case(data, case, True)
    logits, coords, codes, events = legacy.forward_volume(policy, ct, fv, dev, gauss, truth)
    restored = fv.copy_for_export(logits, props, geometry, dev, transfer, "gpu")
    host, _, ready = restored["native"]
    ready.synchronize()
    wall = time.perf_counter() - began
    n = len(coords)
    counts = {"total": n}
    if codes is None:
        ids = np.full(n, 2, dtype=np.int8)
        counts[f"fixed_L{policy.depth}"] = n
    else:
        ids = codes.cpu().numpy()
        if ids.shape != (n,) or not np.isin(ids, (0, 1, 2)).all():
            raise RuntimeError(f"Invalid routing codes for {case}, {policy.name}")
        shallow = int((ids == 1).sum())
        if policy.name in ("two_tier", "oracle") and shallow:
            raise RuntimeError(f"{policy.name} selected a shallow exit")
        counts.update(tier0_bg_skip=int((ids == 0).sum()), tier1_L8=shallow if shallow_depth == 8 else 0,
                      tier1_L12=shallow if shallow_depth == 12 else 0, tier2_L16=int((ids == 2).sum()))
    skipped = ids == 0
    audit = truth.audit(ids)
    audit.update(gt_fg_windows=int(truth.foreground.sum()), gt_masses_windows=int(truth.masses.sum()),
                 gt_masses_windows_skipped=int((truth.masses & skipped).sum()),
                 gt_background_windows=int((~truth.foreground).sum()),
                 gt_background_windows_skipped=int((~truth.foreground & skipped).sum()),
                 gt_tumor_windows=int(truth.tumor_windows.sum()))
    row = {"tier_window_counts": counts, "tier0_false_skip_audit": audit,
           "tier0_fraction_of_all_windows": float(skipped.mean()),
           "timing": {"infer_and_restore_wall_s": wall, "gpu_model_s": seconds(events),
                      "data_read_s": read_s, "restore_gpu_s": seconds(restored["restore_events"])}}
    return host, props, row


def bench_oracle(legacy, model, cases, data, fv, dev, gauss, geometry, transfer, guard):
    fixed = legacy.Policy("fixed_L16", partial(model.fixed, depth=16), 16)
    skipped = legacy.Policy("oracle", fixed.run, oracle=True)
    rows = {}
    for case in cases:
        guard.check()
        truth = legacy.label_windows(data, case, fv)
        metrics = {}
        for policy in (fixed, skipped):
            pred, props, record = bench_case(policy, case, data, fv, dev, gauss, geometry, transfer, truth,
                                            legacy, shallow_depth=8)
            scored = legacy.score(case, pred, props, record)
            metrics[policy.name] = {"tumor_dice": scored["metrics"]["regions"]["tumor"]["dice"],
                                    "background_fp": scored["background"]["fp_voxels"],
                                    "spatial_windows": record["tier_window_counts"]}
        delta = 100 * (metrics["oracle"]["tumor_dice"] - metrics["fixed_L16"]["tumor_dice"])
        fp_change = metrics["oracle"]["background_fp"] - metrics["fixed_L16"]["background_fp"]
        rows[case] = {"policies": metrics, "tumor_dice_delta_pp": delta, "background_fp_voxel_delta": fp_change,
                      "passed": bool(abs(delta) < .03 and metrics["oracle"]["spatial_windows"]["tier0_bg_skip"] > 0),
                      "background_fp_nonincreasing": fp_change <= 0}
    return {"status": "complete", "split": "gate_calibration (fold-0 training patients)",
            "comparison": "ground-truth-empty windows contribute -8.0 for all three logits, with full Gaussian weight",
            "threshold_pp": .03, "cases": rows, "passed": len(rows) == 2 and all(r["passed"] for r in rows.values())}


def bench_summarize(legacy, rows):
    result = legacy.summarize(rows)
    counts = result["tier_window_counts"]
    if "tier0_bg_skip" in counts:
        result["mean_blocks_per_window"] = (6 * counts["tier0_bg_skip"] + 8 * counts["tier1_L8"]
                                  + 12 * counts["tier1_L12"] + 16 * counts["tier2_L16"]) / counts["total"]
    audit = result["tier0_false_skip_audit"]
    for group in ("fg", "masses", "tumor"):
        total, skipped = audit[f"gt_{group}_windows"], audit[f"gt_{group}_windows_skipped"]
        audit[group + "_window_recall_after_tier0"] = 1 - skipped / total if total else None
    audit["empty_window_skip_recall"] = audit["gt_background_windows_skipped"] / audit["gt_background_windows"]
    audit["background_skip_fraction_of_all_windows"] = audit["gt_background_windows_skipped"] / counts["total"]
    result["tier0_fraction_of_all_windows"] = counts.get("tier0_bg_skip", 0) / counts["total"]
    return result


class BenchNewGraph(RuntimeError):
    pass


def core_policies(policy, route, calibration):
    tau = calibration["tau_bg_core"]
    policies = []
    for depth in (8, 12):
        run = partial(route, tau_bg=tau, tau_deep=calibration["tau_deep_core"], shallow_depth=depth)
        policies.append(policy(f"three_tier_core_L{depth}", run))
    return policies


def bench_measure(legacy, policies, order, data, fv, dev, gauss, geometry, transfer, guard, graph_count, attempt):
    import pilot_runner as pilot
    per_case = DIRECTORY / "eval_cases"
    per_case.mkdir(parents=True, exist_ok=True)
    initial_graphs = graph_count()
    rows = {p.name: {} for p in policies}
    with ThreadPoolExecutor(max_workers=3) as scorer:
        for i, case in enumerate(order):
            guard.check()
            truth = legacy.label_windows(data, case, fv)
            offset = i % len(policies)
            rotation = policies[offset:] + policies[:offset]
            predictions = {}
            for p in rotation:
                guard.check()
                shallow = 12 if p.name in ("three_tier_L12_balanced", "three_tier_core_L12") else 8
                predictions[p.name] = bench_case(p, case, data, fv, dev, gauss, geometry, transfer, truth,
                                                 legacy, shallow)
                if graph_count() != initial_graphs:
                    raise BenchNewGraph(f"Timed {p.name} on {case} created a graph (trial {attempt})")
            # All native masks belong to this single case. Metric CPU/I/O activity starts
            # only after its last timer closes and completes before the next case starts.
            pilot._native_label(pilot.DROOT / "kits23/dataset" / case / "segmentation.nii.gz")
            jobs = {name: scorer.submit(legacy.score, case, *parts) for name, parts in predictions.items()}
            case_rows = {name: job.result() for name, job in jobs.items()}
            for name, row in case_rows.items():
                rows[name][case] = row
            atomic_json(per_case / (case + ".json"), {"case": case, "timing_attempt": attempt, "benchmark_pid": os.getpid(),
                           "policy_order": list(predictions), "policies": case_rows})
            atomic_json(DIRECTORY / "eval.progress.json", {"status": "evaluating", "completed_cases": i+1,
                        "total_cases": len(order), "last_case": case, "timing_attempt": attempt,
                        "new_compiled_graphs_during_timing": graph_count()-initial_graphs,
                        "hardware": guard.evidence()})
            print(f"eval {i+1}/{len(order)} {case}", flush=True)
            del predictions, jobs, case_rows, truth
    if graph_count() != initial_graphs:
        raise BenchNewGraph("New compiled graph detected at timing-session close")
    return {name: bench_summarize(legacy, values) for name, values in rows.items()}


def run(legacy, guard):
    import fast_val as fv
    import evaluate as historical
    import pilot_runner as pilot
    import torch
    from e1_eval import checkpoint_model
    from torch._dynamo.utils import counters
    dev = torch.device("cuda", 0)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The timing process must see a single GPU")
    torch.cuda.set_device(dev)
    uuid = str(torch.cuda.get_device_properties(dev).uuid).lower().removeprefix("gpu-")
    if uuid != guard.uuid.lower().removeprefix("gpu-"):
        raise RuntimeError("CUDA device UUID differs from the guarded physical GPU")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)
    path = DIRECTORY / "checkpoint_final.pt"
    fit = json.loads((DIRECTORY / "gate_fit.json").read_text())
    data, split = gate_data(fv)
    sha = file_sha(path)
    if fit["status"] != "complete" or fit["checkpoint_sha256"] != sha or fit["split"] != split:
        raise ValueError("The fitted checkpoint and its recorded patient split do not match")
    fit_ids, cal_ids, val_ids = (set(split[k]) for k in ("gate_train", "gate_calibration", "validation"))
    if ((len(fit_ids), len(cal_ids), len(val_ids)) != (64, 32, 98)
            or fit_ids & cal_ids or fit_ids & val_ids or cal_ids & val_ids):
        raise ValueError("Gate fit, threshold calibration, and validation must be disjoint patient cohorts")
    model, state = gate_model(path, dev)
    if state.get("backbone_sha256") != fit["backbone_sha256"]:
        raise ValueError("Checkpoint and gate receipt refer to different frozen backbones")
    del state
    s0, s0_info = checkpoint_model(torch, "S0", DATA / "loop-v2/stage2/S0", dev)
    geometry = historical.plans(fv)
    gauss, transfer = fv.gaussian(dev), torch.cuda.Stream(device=dev)
    pilot._surface_impl()
    pilot._diameters()
    # All policies compare against the same immutable read-only native label for a given patient.
    pilot._native_label = lru_cache(maxsize=1)(pilot._native_label)
    base = {"schema": "kits23-stage3-iter2-interleaved-v1", "arm": "E2_V2",
            "checkpoint": {"path": str(path), "sha256": sha}, "s0_checkpoint": s0_info,
            "parameter_counts": {"E2_V2": sum(p.numel() for p in model.parameters()),
                                 "S0": sum(p.numel() for p in s0.parameters())},
            "configuration": {"protocol": "fast_1view", "views": 1, "batch": 8,
               "patch": list(fv.PATCH), "step_fraction": .5, "seed": SEED,
               "precision": "BF16 autocast, Flash SDPA, FP16 Gaussian canvas",
               "gpu_model_clock": "CUDA events around real-window extraction, inference, routing, blending and normalization",
               "end_to_end_clock": "CT read through native restoration and synchronized D2H, casewise measured",
               "metric_clock": "All ten policy inference timers close before native scoring begins for a patient",
               "route_audit_grid": "preprocessed input grid, metrics on native grid",
               "data_dir": str(data), "real_window_batch": "exact final width, no tail padding"}}
    atomic_json(DIRECTORY / "eval.progress.json", {**base, "status": "warming", "hardware": guard.evidence()})
    with legacy.compile_policy() as keys, torch.inference_mode(), fv.sdpa_scope("flash"), torch.autocast("cuda", dtype=torch.bfloat16):
        full, s0_path = legacy.compile_model_paths(model, s0, False)
        bench_compile_gate(model.gate)
        base["configuration"]["disabled_inductor_keys"] = keys
        base["warmup"], base["gate_latency"] = bench_warm(legacy, model, full, s0_path, fv, dev, guard)
        cal = gate_calibration(model, split["gate_calibration"], data, fv, dev, guard.check)
        cal.update(status="complete", checkpoint_sha256=sha, gate_train_patients=split["gate_train"],
                   calibration_validation_overlap=len(cal_ids & val_ids), calibration_gate_train_overlap=len(cal_ids & fit_ids),
                   score_path="benchmark-compiled prefix and gate, real calibration windows, batch 1..8")
        atomic_json(DIRECTORY / "calibration.json", cal)
        order = fv.workload_order(split["validation"], data)
        if len(order) != 98 or set(order) != val_ids:
            raise ValueError("Invalid 98-patient evaluation order")
        base["configuration"]["case_order"] = order
        oracle = bench_oracle(legacy, model, cal["oracle_cases"], data, fv, dev, gauss, geometry, transfer, guard)
        oracle["checkpoint_sha256"] = sha
        atomic_json(DIRECTORY / "oracle.json", oracle)
        policies = [legacy.Policy("S0_L16", s0_path, 16), legacy.Policy("fixed_L16", full, 16),
                    legacy.Policy("fixed_L12", partial(model.fixed, depth=12), 12),
                    legacy.Policy("fixed_L8", partial(model.fixed, depth=8), 8),
                    legacy.Policy("two_tier", partial(model.route, tau_bg=cal["tau_bg"], tau_deep=-float("inf")))]
        for name, cutoff in cal["tau_deep"].items():
            depth = 12 if name == "three_tier_L12_balanced" else 8
            policies.append(legacy.Policy(name, partial(model.route, tau_bg=cal["tau_bg"],
                                                        tau_deep=cutoff, shallow_depth=depth)))
        if len(policies) != 8 or set(cal["tau_deep"]) != set(POLICY_QUANTILES):
            raise ValueError("Incomplete eight-policy benchmark")
        policies.extend(core_policies(legacy.Policy, model.route, cal))
        if len(policies) != 10 or len({p.name for p in policies}) != 10:
            raise ValueError("Expected ten distinct benchmark policies")
        random.Random(SEED).shuffle(policies)
        base["policy_rotation"] = [p.name for p in policies]
        def graphs():
            return int(counters["stats"]["unique_graphs"])
        discarded = []
        for attempt in (1, 2):
            before = graphs()
            try:
                summaries = bench_measure(legacy, policies, order, data, fv, dev, gauss, geometry,
                                          transfer, guard, graphs, attempt)
            except BenchNewGraph as error:
                discarded.append({"trial": attempt, "reason": str(error), "new_graphs": graphs()-before})
                atomic_json(DIRECTORY / "timing_restart.json", {"discarded_trials": discarded})
                if attempt == 2:
                    raise
                continue
            break
        base.update(discarded_timing_trials=discarded, new_compiled_graphs_during_timing=graphs()-before)
    if base["new_compiled_graphs_during_timing"] != 0:
        raise RuntimeError("The timed cohort contains new compiled graphs")
    fixed = summaries["fixed_L16"]
    for name, item in summaries.items():
        timing = item["timing"]
        for ref in ("fixed_L16", "S0_L16"):
            t = summaries[ref]["timing"]
            timing["speedup_gpu_vs_" + ref] = t["gpu_model_s"] / timing["gpu_model_s"]
            timing["speedup_e2e_vs_" + ref] = t["infer_and_restore_wall_s"] / timing["infer_and_restore_wall_s"]
        item["mean_fg_drop_from_fixed_L16_pp"] = 100 * (fixed["mean_fg_dice"] - item["mean_fg_dice"])
        if name in POLICY_QUANTILES or name in ("two_tier", "three_tier_core_L8", "three_tier_core_L12"):
            item["e2e_and_mean_fg_target_reached"] = (timing["speedup_e2e_vs_S0_L16"] >= 1.5
                                                       and item["mean_fg_drop_from_fixed_L16_pp"] <= .5)
    return {**base, "status": "complete", "policies": summaries, "calibration": cal, "oracle": oracle,
            "n_cases": len(order), "spatial_windows_per_policy": legacy.EXPECTED_WINDOWS,
            "case_files": str(DIRECTORY / "eval_cases/case_*.json"), "fixed_L16_mean_fg_dice": fixed["mean_fg_dice"],
            "fixed_L16_77pct_target_reached": fixed["mean_fg_dice"] >= .77}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    bootstrap()
    import bench_clean
    try:
        with bench_exclusive(bench_clean) as guard:
            result = run(bench_clean, guard)
        result["hardware"] = guard.evidence()
        atomic_json(DIRECTORY / "eval.json", result)
        atomic_json(DIRECTORY / "eval.progress.json", {"status": "complete", "n_cases": result["n_cases"],
                                                      "hardware": result["hardware"]})
    except Exception as error:
        atomic_json(DIRECTORY / "eval.error.json", {"status": "failed", "type": type(error).__name__,
                                                  "error": str(error)})
        raise
