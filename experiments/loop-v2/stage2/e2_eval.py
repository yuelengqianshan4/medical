"""Conditional E2 endpoint. Each policy runs its own complete, timed native-grid evaluation."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from e1_eval import (EXPECTED_WINDOWS, aggregate_background, compact_case, event,
                     score_native)
from e1_train import (N_STEPS, SEED, STAGE2_ROOT, device_setup,
                      file_sha, json_atomic, signature, utc)


POLICIES = (("fixed_L16", None), ("tau_0.05", .05), ("tau_0.10", .10), ("tau_0.20", .20))
SPEED_GATE = 1.4
DROP_GATE_PP = .5
BOUNDARY_TOL = 1e-12


def load_endpoint(torch, job, device):
    from e2_models import build

    directory = job.directory
    train = json.loads((directory / "train.json").read_text())
    path = directory / "checkpoint_final.pt"
    fitted = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (train.get("arm") != "E2" or train.get("status") != "complete"
            or train.get("steps") != N_STEPS or train.get("train_patches") != 15000
            or train.get("seed") != SEED or train.get("e1_decision_sha256") != job.decision_sha256
            or fitted.get("schema") != "e2-prefix-supervised-1" or fitted.get("arm") != "E2"
            or fitted.get("seed") != SEED or fitted.get("steps") != N_STEPS
            or fitted.get("decision_sha256") != job.decision_sha256
            or fitted.get("train_patches") != 15000 or not fitted.get("sample_stream_sha256")
            or fitted["sample_stream_sha256"] != train.get("sample_stream_sha256")):
        raise ValueError("A completed, matched E2 double-exit training endpoint is required")
    model = build(device, initialization=False)
    model.load_state_dict(fitted["model"], strict=True)
    return model.eval().requires_grad_(False), {
        "path": str(path), "sha256": file_sha(path), "schema": fitted["schema"],
        "train_patches": fitted["train_patches"], "steps": fitted["steps"], "seed": fitted["seed"],
        "sample_stream_sha256": fitted["sample_stream_sha256"], "e1_decision_sha256": job.decision_sha256,
        "strict_load": True,
    }


def static_nonbatch(torch, tensor):
    # Keep spatial/feature dimensions static while Dynamo may symbolize the real window count.
    for dim in range(1, tensor.ndim):
        torch._dynamo.mark_static(tensor, dim)


class RoutedEncoder:
    def __init__(self, torch, model):
        from e2_models import select_state

        self.torch = torch
        self.select = select_state
        options = dict(mode="default", fullgraph=True, dynamic=True)
        self.full = torch.compile(model, **options)
        self.shallow = torch.compile(model.shallow, **options)
        self.deep = torch.compile(model.continue_from, **options)

    def finish(self, state):
        static_nonbatch(self.torch, state.tokens)
        if state.rope is not None:
            self.torch._dynamo.mark_static(state.rope)
        return self.deep(state)

    def group(self, ct, tau):
        torch = self.torch
        n = ct.shape[0]
        static_nonbatch(torch, ct)
        if tau is None:
            return self.full(ct), 0, n

        logits, state = self.shallow(ct)
        # Sigmoid is monotone. Reduce all 3 raw foreground regions before one FP32 sigmoid per window.
        maximum = logits.amax(dim=(1, 2, 3, 4)).float()
        torch._assert_async(torch.isfinite(maximum).all(), "Nonfinite L8 routing statistic")
        retained = torch.nonzero(maximum.sigmoid() >= tau, as_tuple=False).flatten()
        n_deep = retained.numel()
        if n_deep == 0:
            return logits, n, 0
        if n_deep == n:
            del logits
            return self.finish(state), 0, n
        late = self.finish(self.select(state, retained))
        logits.index_copy_(0, retained, late)
        return logits, n - n_deep, n_deep

    def prepare(self, job, dev, batch):
        """Warm the singleton and general batch paths once, shared by all four strategies."""
        torch = self.torch
        from torch._dynamo.utils import counters

        prepare_started = time.monotonic()
        rows = []
        dummy = torch.zeros((batch, 1, 160, 160, 160), device=dev, dtype=torch.float32)
        for n in (1, batch):
            job.check()
            torch.cuda.synchronize(dev)
            started = time.monotonic()
            before = int(counters['stats']['unique_graphs'])
            # Match the owning, contiguous float32 tensor produced by the real window stack.
            ct = dummy[:n].clone()
            static_nonbatch(torch, ct)
            torch.compiler.cudagraph_mark_step_begin()
            y = self.full(ct)
            if tuple(y.shape) != (n, 3, 160, 160, 160):
                raise ValueError("Invalid fixed L16 E2 logit shape")
            del y
            torch.compiler.cudagraph_mark_step_begin()
            y, state = self.shallow(ct)
            if tuple(y.shape) != (n, 3, 160, 160, 160) or state.tokens.shape[0] != n:
                raise ValueError("Invalid E2 shallow exit or batched continuation state")
            del y
            # Also exercise the contiguous state representation produced by real compaction.
            state = self.select(state, torch.arange(n, device=dev))
            y = self.finish(state)
            if tuple(y.shape) != (n, 3, 160, 160, 160):
                raise ValueError("Invalid E2 continuation logit shape")
            del state, y
            torch.cuda.synchronize(dev)
            rows.append({"real_batch_shape": n, "wall_seconds": time.monotonic() - started,
                         "new_dynamo_graphs": int(counters['stats']['unique_graphs']) - before})
        return {"synthetic_inputs": "zero CT; no patient CT or annotation", "sizes": rows,
                "shape_policy": "One singleton and one maximum batch for the symbolic general-batch graph.",
                "calls_per_size": {"fixed_L16": 1, "shallow_L8": 1, "continuation": 1},
                "wall_seconds": time.monotonic() - prepare_started}


def predict_volume(torch, fv, router, ct, gauss, dev, batch, tau, job):
    volume, coords, revert = fv.pad_and_steps(ct, dev)
    canvas = torch.zeros((3, *volume.shape[1:]), dtype=torch.float16, device=dev)
    counts = torch.zeros_like(canvas[0])
    exits = continued = 0
    groups, deep_groups = collections.Counter(), collections.Counter()
    expected_groups = math.ceil(len(coords) / batch)
    for offset in range(0, len(coords), batch):
        job.check()
        locations = coords[offset:offset + batch]
        n = len(locations)
        images = torch.stack([volume[fv.region(c)] for c in locations]).to(dtype=torch.float32).contiguous()
        torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, stopped, late = router.group(images, tau)
        if tuple(logits.shape) != (n, 3, *fv.PATCH) or stopped + late != n:
            raise ValueError("E2 changed sample count or window logit geometry")
        exits += stopped
        continued += late
        groups[n] += 1
        deep_groups[late] += 1
        weighted = logits.to(dtype=torch.float16, copy=True).mul_(gauss)
        for i, loc in enumerate(locations):
            sl = fv.region(loc)
            canvas[sl].add_(weighted[i])
            counts[sl[1:]].add_(gauss)
        del images, logits, weighted
    if sum(groups.values()) != expected_groups or exits + continued != len(coords):
        raise ValueError("Invalid real-window route accounting")
    canvas.div_(counts)
    return canvas[(slice(None), *revert)], {
        "spatial_windows": len(coords), "padded_window_inputs": len(coords), "extra_padding_windows": 0,
        "exited_windows": exits, "continued_windows": continued,
        "fixed_forward_calls": sum(groups.values()) if tau is None else 0,
        "shallow_forward_calls": sum(groups.values()) if tau is not None else 0,
        "continuation_forward_calls": sum(count for size, count in deep_groups.items() if size) if tau is not None else 0,
        "window_group_size_histogram": dict(sorted(groups.items())),
        "full_depth_windows_per_group_histogram": dict(sorted(deep_groups.items())),
    }


def evaluate_policy(torch, fv, pilot, router, geom, gauss, transfer, data, order, job,
                    dev, batch, workers, policy, tau, case_dir, progress):
    from torch._dynamo.utils import counters

    case_dir.mkdir(parents=True, exist_ok=False)
    evidence = {}
    waiting = collections.deque()

    def seal():
        case, routes, read_s, task = waiting.popleft()
        row = {**routes, **task.result(), "read_seconds": read_s}
        json_atomic(case_dir / f"{case}.json", row)
        evidence[case] = row
        if len(evidence) % 5 == 0 or len(evidence) == len(order):
            progress({"strategy": policy, "completed_cases": len(evidence),
                      "elapsed_seconds": time.monotonic() - started})

    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    before = int(counters['stats']['unique_graphs'])
    last_export_ready = None
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as reader, ThreadPoolExecutor(max_workers=workers) as scorer:
        pending_read = reader.submit(fv.read_case, data, order[0], True)
        for i, expected in enumerate(order):
            job.check()
            case, props, ct, _, read_s = pending_read.result()
            if case != expected:
                raise RuntimeError(f"Expected {expected}, received {case}")
            if i + 1 < len(order):
                pending_read = reader.submit(fv.read_case, data, order[i+1], True)
            dispatch = time.monotonic()
            begin = event(torch)
            logits, routes = predict_volume(torch, fv, router, ct, gauss, dev, batch, tau, job)
            end = event(torch)
            exported = fv.copy_for_export(logits, props, geom, dev, transfer, 'gpu')
            task = scorer.submit(score_native, case, props, exported, (begin, end), dispatch)
            waiting.append((case, routes, read_s, task))
            if i == len(order) - 1:
                exported['native'][2].synchronize()
                last_export_ready = time.monotonic() - started
            del logits, ct, exported
            if len(waiting) >= 2:
                seal()
        while waiting:
            seal()
    torch.cuda.synchronize(dev)
    if len(evidence) != 98 or set(evidence) != set(order) or last_export_ready is None:
        raise RuntimeError("E2 policy failed to finish the original 98 distinct cases")
    windows = sum(r['spatial_windows'] for r in evidence.values())
    exits = sum(r['exited_windows'] for r in evidence.values())
    continued = sum(r['continued_windows'] for r in evidence.values())
    if windows != EXPECTED_WINDOWS or exits + continued != windows or (tau is None and exits):
        raise ValueError(f"Invalid E2 cohort window totals for {policy}")
    clinical = pilot.aggregate_case_metrics({case: row['metrics'] for case, row in evidence.items()})
    clinical['nonkidney_background_false_positive'] = aggregate_background(evidence)
    if clinical['cases'] != 98:
        raise ValueError("Incomplete E2 clinical cohort")
    cases = {case: {**compact_case(row), "exited_windows": row['exited_windows'],
                    "continued_windows": row['continued_windows'],
                    'window_group_size_histogram': row['window_group_size_histogram'],
                    'full_depth_windows_per_group_histogram': row['full_depth_windows_per_group_histogram']}
             for case, row in sorted(evidence.items())}
    calls = {key: sum(row[key] for row in evidence.values())
             for key in ('fixed_forward_calls', 'shallow_forward_calls', 'continuation_forward_calls')}
    if not all(map(math.isfinite, (clinical['mean_fg_dice'], clinical['regions']['tumor']['dice']))):
        raise FloatingPointError("E2 produced a nonfinite cohort Dice")
    seconds = time.monotonic() - started
    return {"status": "complete", "tau": tau, "n_cases": 98, "real_windows": windows,
            "exited_windows": exits, "exit_fraction": exits / windows, "continued_windows": continued,
            "actual_suffix_windows": continued, "resumed_from_compacted_or_full_prefix_state": continued if tau is not None else 0,
            "prefix_window_inputs": windows, "prefix_replays": 0, "model_calls": calls, "padded_windows": 0,
            "complete_98_case_wall_seconds": seconds, "through_last_native_copy_wall_seconds": last_export_ready,
            "new_dynamo_graphs_during_timed_pass": int(counters['stats']['unique_graphs']) - before,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(dev),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(dev), "metrics": clinical,
            "mean_fg_dice": clinical['mean_fg_dice'], "tumor_dice": clinical['regions']['tumor']['dice'],
            "cases": cases}


def compare(full, routed):
    speed = full['complete_98_case_wall_seconds'] / routed['complete_98_case_wall_seconds']
    difference = (full['mean_fg_dice'] - routed['mean_fg_dice']) * 100
    full_graphs = full['new_dynamo_graphs_during_timed_pass']
    routed_graphs = routed['new_dynamo_graphs_during_timed_pass']
    comparable = full_graphs == 0 and routed_graphs == 0
    speed_met = speed >= SPEED_GATE - BOUNDARY_TOL
    quality_met = difference <= DROP_GATE_PP + BOUNDARY_TOL
    deployment_met = speed_met and quality_met
    # The quality criterion can rule out any speedup. A new graph prevents clean attribution
    # of a passing quality result to the speed of two equally warmed model paths.
    steady_met = deployment_met if comparable else (None if quality_met else False)
    return {"baseline": "fixed_L16", "complete_endpoint_speedup": speed,
            "through_last_native_copy_speedup": (full['through_last_native_copy_wall_seconds'] /
                                                   routed['through_last_native_copy_wall_seconds']),
            "mean_fg_drop_pp": difference, "tumor_delta_pp": (routed['tumor_dice'] - full['tumor_dice']) * 100,
            "quality_criterion_passed": quality_met,
            "observed_deployment_speed_criterion_passed": speed_met,
            "observed_deployment_criterion_passed": deployment_met,
            "timed_new_dynamo_graphs": {"fixed_L16": full_graphs, "routed": routed_graphs},
            "comparable_after_shared_warmup": comparable,
            "timing_attribution": ("Neither timed pass captured a new Dynamo graph." if comparable else
                                   "At least one independent timed pass captured a new Dynamo graph. Its actual wall includes this work; steady-state speed is unresolved."),
            "steady_speed_criterion_passed": speed_met if comparable else None,
            "criterion_passed": steady_met}


def sample_gpu(hardware):
    """Take one observational snapshot outside the cohort clock, with no effect on eligibility."""
    row = {'utc': utc(), 'physical_gpu': hardware['physical_gpu'], 'uuid': hardware['uuid']}
    try:
        command = ['nvidia-smi', '-i', str(hardware['physical_gpu']), '-q', '-x']
        value = subprocess.run(command, capture_output=True, check=True, text=True, timeout=5)
        gpu = ET.fromstring(value.stdout).find('gpu')
        if gpu is None or gpu.findtext('uuid', '').lower().removeprefix('gpu-') != str(hardware['uuid']).lower().removeprefix('gpu-'):
            raise ValueError('nvidia-smi returned a different GPU identity')
        row.update(memory_used=gpu.findtext('fb_memory_usage/used'), memory_free=gpu.findtext('fb_memory_usage/free'),
                   utilization=gpu.findtext('utilization/gpu_util'),
                   power=gpu.findtext('gpu_power_readings/instant_power_draw') or gpu.findtext('power_readings/power_draw'))
        processes = []
        for item in gpu.findall('processes/process_info'):
            pid = item.findtext('pid', '')
            kind = item.findtext('type', '')
            if 'C' in kind and pid.isdecimal() and int(pid) != os.getpid():
                processes.append({'pid': int(pid), 'memory': item.findtext('used_memory'), 'type': kind})
        row['other_compute_processes'] = processes
    except (OSError, subprocess.SubprocessError, ValueError, ET.ParseError) as exc:
        row['unavailable'] = str(exc)
    return row


def evaluate(args, job):
    from e2_train import environment

    pilot = environment()
    import torch
    import evaluate as historical
    import fast_val as fv
    from data_stage import stage_status

    if Path(job.directory).resolve() != (STAGE2_ROOT / 'E2').resolve():
        raise ValueError("E2 evaluation requires its separate E2 budget")
    dev, hardware = device_setup(torch, job)
    model, checkpoint = load_endpoint(torch, job, dev)
    stage = stage_status()
    source = Path(stage['data_dir']).resolve()
    if not stage.get('staged') or not source.is_relative_to('/dev/shm/loop_v2_kits23'):
        raise RuntimeError('E2 requires the verified original staged fold')
    data, cases = fv.check_data(SimpleNamespace(data_dir=str(source), calibration_cases=False,
                                cases=None, limit=None, mode='fast_1view'))
    order = fv.workload_order(cases, data)
    if len(order) != 98 or set(order) != set(cases) or len(set(order)) != 98:
        raise RuntimeError('E2 requires a permutation of the original 98 distinct validation cases')
    geometry = historical.plans(fv)
    gauss, transfer = fv.gaussian(dev), torch.cuda.Stream(device=dev)
    pilot._surface_impl()  # Materialize the pinned metric implementation before every policy clock.
    pilot._diameters()
    decision_file = STAGE2_ROOT / 'e1_decision.json'
    if file_sha(decision_file) != job.decision_sha256:
        raise ValueError('E1 decision receipt changed after the E2 budget gate opened')
    output = job.directory / 'eval.json'
    report = {"schema": "kits23-stage2-e2-prefix-routed-1", "arm": "E2", "status": "preparing",
              "seed": SEED, "started_utc": utc(), "hardware": hardware, "checkpoint": checkpoint,
              "decision": {"path": str(decision_file), "sha256": job.decision_sha256},
              "configuration": {"protocol": "fast_1view", "physical_gpu": hardware['physical_gpu'],
                  "case_order": order, "case_order_sha256": signature(order), "staged_data_dir": str(data),
                  "staged_inventory_sha256": stage['source_inventory_sha256'], "policies": dict(POLICIES),
                  "reference": "fixed L16 on the identical trained E2 checkpoint, without shallow decoder",
                  "routing": "Exit when sigmoid(max native L8 logit across all three foreground regions and voxels) < tau. Equality continues.",
                  "continuation": "Compact only retained post-prefix residuals with shared spatial RoPE; no repeat of any prefix block.",
                  "max_window_batch": args.batch_size, "batch_policy": "Exact unpadded batches for every strategy and subset",
                  "tta_views": [[]], "stride_fraction": .5, "gaussian_sigma_scale": .125,
                  "precision": "BF16 autocast, FlashAttention, original FP16 Gaussian canvas", "compile_mode": "default",
                  "compile_fullgraph": True, "dynamic_window_batch": True, "metric_workers": args.metric_workers,
                  "primary_wall": "Independent contiguous monotonic wall including first CT read, transfer, routing synchronization and state selection, encoder and decoder, Gaussian blending, native restoration and D2H, full native clinical scoring, per-case persistence, and final sync. Common setup and synthetic compilation are separate.",
                  "copy_wall": "Same start until last native mask is on the host; earlier case scoring overlaps the bounded pipeline.",
                  "cache_and_load": "All strategies use the same staged CT in RAM. Native-label filesystem pages are retained in their normal state and may warm across strategies. GPU boundary snapshots fall outside each strategy clock and do not track intervening activity.",
                  "gate": {"end_to_end_speedup_at_least": SPEED_GATE, "mean_fg_drop_pp_at_most": DROP_GATE_PP,
                           "inclusive_boundary_absolute_tolerance": BOUNDARY_TOL,
                           "interpretation": "Observed deployment uses both complete walls as measured. Attribution after common warmup is unresolved if either pass captures a new graph, unless quality alone rules out the joint criterion."}},
              "strategies": {}, "comparisons": {}}
    json_atomic(output, report)
    with torch.inference_mode(), fv.sdpa_scope('flash'):
        router = RoutedEncoder(torch, model)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            report['compile_preparation'] = router.prepare(job, dev, args.batch_size)
        report['shared_setup_wall_seconds'] = time.monotonic() - job.started
        report['status'] = 'evaluating'
        json_atomic(output, report)
        for label, tau in POLICIES:
            job.check()
            report['current_policy'] = label
            json_atomic(output, report)
            before = sample_gpu(hardware)
            strategy = evaluate_policy(torch, fv, pilot, router, geometry, gauss, transfer, data,
                                       order, job, dev, args.batch_size, args.metric_workers, label, tau,
                                       job.directory / 'eval_cases' / label,
                                       lambda row: json_atomic(job.directory / 'eval.progress.json', row))
            strategy['gpu_at_policy_boundaries'] = {'before': before, 'after': sample_gpu(hardware)}
            report['strategies'][label] = strategy
            if tau is None:
                report['first_deployment_including_shared_setup'] = {
                    'strategy': label, 'wall_seconds': time.monotonic() - job.started,
                    'scope': 'E2 evaluation process budget start through the first complete endpoint, including common preparation for all four policies.'}
            else:
                report['comparisons'][label] = compare(report['strategies']['fixed_L16'], strategy)
            json_atomic(output, report)
    effects = [report['strategies'][name]['cases'] for name, tau in POLICIES if tau is not None]
    monotone = all(a[c]['exited_windows'] <= b[c]['exited_windows'] for a, b in zip(effects, effects[1:]) for c in order)
    speed_gates = {k: v['criterion_passed'] for k, v in report['comparisons'].items()}
    deployment_gates = {k: v['observed_deployment_criterion_passed'] for k, v in report['comparisons'].items()}
    if not monotone:
        steady_verdict = None
    elif True in speed_gates.values():
        steady_verdict = True
    else:
        steady_verdict = None if None in speed_gates.values() else False
    report.update(status='complete', finished_utc=utc(), current_policy=None,
                  threshold_exit_counts_monotone_per_case=monotone, criteria_by_threshold=speed_gates,
                  observed_deployment_criteria_by_threshold=deployment_gates,
                  observed_deployment_passed=any(deployment_gates.values()) if monotone else None,
                  newly_compiled_graphs_in_timed_passes={k: v['new_dynamo_graphs_during_timed_pass']
                                                         for k, v in report['strategies'].items()},
                  passed=steady_verdict,
                  qualifying_strategies=[k for k, passed in speed_gates.items() if passed] if monotone else [],
                  total_evaluation_phase_wall_seconds=time.monotonic() - job.started)
    job.check()
    json_atomic(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, choices=(8, 16), default=16)
    parser.add_argument('--metric-workers', type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    from e2_train import e2_job
    with e2_job('eval') as job:
        evaluate(args, job)


if __name__ == '__main__':
    main()
