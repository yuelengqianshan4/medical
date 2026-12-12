"""One frozen E1 endpoint: 98 native-grid cases plus the 24 prespecified VLM probes."""
import argparse
import collections
import concurrent.futures
import json
import math
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

from e1_train import (ARMS, N_STEPS, PHASE_ARMS, SEED, STAGE1_ROOT, STAGE2_ROOT,
                      arm_job, device_setup, environment, file_sha, json_atomic, signature, utc)

DEPTHS = {arm: (8, 10, 16) if arm in PHASE_ARMS else ((16,) if arm == 'S0' else (8,)) for arm in ARMS}
EXPECTED_WINDOWS = 9949


def background_counts(shape, clinical):
    """The native kidney-and-masses region is exactly the union of original labels 1, 2, 3."""
    if len(shape) != 3 or any(int(n) < 1 for n in shape):
        raise ValueError(f'Invalid native reference shape {shape}')
    n = math.prod(int(v) for v in shape)
    region = clinical['regions']['kidney_and_masses']
    gt, pred, tp = (int(region[k]) for k in ('gt', 'pred', 'tp'))
    fp = pred - tp
    background = n - gt
    if not 0 <= tp <= min(gt, pred) <= max(gt, pred) <= n or not 0 <= fp <= background:
        raise ValueError('Native region confusion counts do not match the full native volume')
    return {'fp_voxels': fp, 'background_voxels': background, 'native_voxels': n,
            'native_shape': [int(v) for v in shape], 'rate': fp / background if background else None}


def aggregate_background(rows):
    entries = [r['background'] for r in rows.values()]
    numer = sum(r['fp_voxels'] for r in entries)
    denom = sum(r['background_voxels'] for r in entries)
    rates = [r['rate'] for r in entries if r['rate'] is not None]
    return {'fp_voxels': numer, 'background_voxels': denom, 'native_voxels': sum(r['native_voxels'] for r in entries),
            'pooled_rate': numer / denom if denom else None,
            'macro_case_rate': statistics.fmean(rates) if rates else None, 'valid_cases': len(rates),
            'cases': len(entries), 'definition': 'native GT == 0, native prediction in {1,2,3}; denominator is all native GT == 0 voxels'}


def compact_case(row):
    clinical = row['metrics']
    return {'native_shape': row['background']['native_shape'],
            'background_fp_voxels': row['background']['fp_voxels'],
            'background_gt_voxels': row['background']['background_voxels'],
            'regions': {key: {metric: value[metric] for metric in ('pred', 'gt', 'tp', 'dice', 'nsd')}
                        for key, value in clinical['regions'].items()},
            **{key: clinical[key] for key in ('boundary_hits', 'boundary_target', 'diameter_cm', 'cyst_gt', 'cyst_dice',
                                               'tumor_components', 'zero_overlap_tumor_components',
                                               'tumor_positive_zero_overlap_case', 'tumor_to_cyst_voxels')},
            'spatial_windows': row['spatial_windows'], 'padded_window_inputs': row['padded_window_inputs']}


def event(torch):
    result = torch.cuda.Event(enable_timing=True)
    result.record()
    return result


def seconds(events):
    return events[0].elapsed_time(events[1]) / 1000.


def score_native(case, props, bundle, infer_events, dispatch_time):
    from pilot_runner import native_case_metrics
    native, begin_copy, end_copy = bundle['native']
    end_copy.synchronize()
    prediction = native.numpy()
    start = time.monotonic()
    clinical = native_case_metrics(case, prediction, props)
    background = background_counts(prediction.shape, clinical)
    return {'metrics': clinical, 'background': background,
            'inference_gpu_seconds': seconds(infer_events), 'restore_gpu_seconds': seconds(bundle['restore_events']),
            'copy_gpu_seconds': seconds((begin_copy, end_copy)), 'native_metrics_cpu_wall_seconds': time.monotonic() - start,
            'since_prediction_dispatch_wall_seconds': time.monotonic() - dispatch_time}


def reference_embeddings(torch, data, cases, historical):
    import stage0_symbasis as foundation
    records = historical._crop_records(data, cases)
    info = {'protocol': 'BF16 Flash, frozen official 581-key foundation and native image heads',
            'foundation': str(foundation.WEIGHTS), 'revision': foundation.REV, 'seed': SEED,
            'checkpoint_bytes': foundation.WEIGHTS.stat().st_size, 'foundation_mtime_ns': foundation.WEIGHTS.stat().st_mtime_ns,
            'manifest_sha256': signature(records), 'native_heads': 'AttentionPool1D and mean projected tokens'}
    path = STAGE1_ROOT / 'official_foundation_embeddings_24.pt'
    ref = torch.load(path, map_location='cpu', weights_only=True)
    if ref['records'] != records or ref['info'] != info:
        raise ValueError('The frozen 24-crop reference differs from its source identity or preregistered manifest')
    if collections.Counter(r['cohort'] for r in records) != {'blind8': 8, 'val16': 16}:
        raise ValueError('Expected 8 blind training crops and 16 validation crops')
    for vectors in (ref['attn'], ref['proj']):
        if vectors.shape != (24, 768) or not vectors.isfinite().all():
            raise ValueError('Invalid official frozen probe embeddings')
    return records, ref, {**info, 'reference_file': str(path), 'reference_sha256': file_sha(path)}


def multimodal(torch, args, job, model, device, hardware, data, cases, fv, historical):
    from torch.nn import functional as F
    from e1_models import encoder_tokens, set_depth
    records, ref, info = reference_embeddings(torch, data, cases, historical)
    # Exactly the same frozen projectors / pooling path that produced these historical references.
    head = historical._foundation_heads(device)
    encode = torch.compile(lambda ct: encoder_tokens(model, ct), mode='default', fullgraph=True, dynamic=False)
    depths = {}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16), fv.sdpa_scope('flash'):
        for depth in DEPTHS[args.arm]:
            set_depth(model, args.arm, depth)
            rows = []
            latency = None
            for i, rec in enumerate(records):
                job.check()
                data_tensor = historical._crop(data, rec, device)
                torch.compiler.cudagraph_mark_step_begin()
                # The first real observation warms the encoder. Time an existing second observation only.
                begin = event(torch) if i == 1 else None
                tokens = encode(data_tensor)
                end = event(torch) if i == 1 else None
                attention, projected = head(tokens)
                values = [float(F.cosine_similarity(student.float(), ref[key][i:i+1].to(device).float(), dim=1).item())
                          for student, key in ((attention, 'attn'), (projected, 'proj'))]
                if not all(math.isfinite(x) for x in values):
                    raise FloatingPointError(f'Nonfinite multimodal metric in {rec["case"]}, L{depth}')
                if begin is not None:
                    end.synchronize()
                    latency = begin.elapsed_time(end)
                rows.append({**rec, 'cos_attn': values[0], 'cos_proj': values[1]})
                del data_tensor, tokens, attention, projected
            summaries = {}
            for cohort in ('blind8', 'val16', 'all24'):
                subset = rows if cohort == 'all24' else [r for r in rows if r['cohort'] == cohort]
                summaries[cohort] = {'n': len(subset), **{k: statistics.fmean(r[k] for r in subset) for k in ('cos_attn', 'cos_proj')}}
            depths[f'L{depth}'] = {'encoder_b1_ms': latency, 'multimodal': {**summaries, 'per_crop': rows}}
    base = STAGE2_ROOT / 'S0' / 'eval.json'
    baseline = json.loads(base.read_text()) if args.arm != 'S0' and base.exists() else None
    base_ms = depths['L16']['encoder_b1_ms'] if args.arm == 'S0' else None
    if baseline and baseline.get('status') == 'complete' and baseline['probe']['manifest_sha256'] == info['manifest_sha256']:
        if baseline['hardware']['uuid'] == hardware['uuid']:
            base_ms = baseline['depths']['L16']['encoder_b1_ms']
    for entry in depths.values():
        entry['encoder_speedup_vs_same_gpu_S0'] = base_ms / entry['encoder_b1_ms'] if base_ms else None
    return {**info, 'latency_warmup_input': records[0], 'latency_input': records[1], 'timed_encoder_calls_per_depth': 1,
            'endpoint': 'single CT to normalized encoder tokens, decoder excluded', 'status': 'complete'}, depths


def checkpoint_model(torch, arm, directory, device):
    from e1_models import build
    train = json.loads((directory / 'train.json').read_text())
    path = directory / 'checkpoint_final.pt'
    fitted = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if (train.get('status') != 'complete' or train.get('arm') != arm or fitted.get('schema') != 'e1-supervised-1'
            or fitted.get('arm') != arm or fitted.get('steps') != N_STEPS or fitted.get('train_patches') != 15000
            or fitted.get('seed') != SEED or fitted['sample_stream_sha256'] != train['sample_stream_sha256']):
        raise ValueError('Supervised endpoint identity or matched training stream does not match the requested arm')
    model = build(arm, device, initialization=False)
    model.load_state_dict(fitted['model'], strict=True)
    return model.eval().requires_grad_(False), {'path': str(path), 'sha256': file_sha(path), 'sample_stream_sha256': fitted['sample_stream_sha256']}


def seal_case(case, case_meta, tasks, directory):
    # Each future already owns its host tensor. Consume all depths before exposing a case as complete.
    outputs = {name: {**details, **future.result()} for name, (details, future) in tasks.items()}
    record = {**case_meta, 'depths': outputs, 'read_to_all_metrics_wall_seconds': time.monotonic() - case_meta['_read_started']}
    del record['_read_started']
    json_atomic(directory / f'{case}.json', record)
    return record


def evaluate(args, job):
    pilot = environment()
    import torch
    from data_stage import stage_status
    from e1_models import set_depth
    import evaluate as historical
    import fast_val as fv
    dev, hardware = device_setup(torch, job)
    status = stage_status()
    source = Path(status['data_dir']).resolve()
    if not status.get('staged') or not source.is_relative_to('/dev/shm/loop_v2_kits23'):
        raise RuntimeError('The verified RAM-staged fold is required for E1 evaluation')
    data, cases = fv.check_data(SimpleNamespace(data_dir=str(source), calibration_cases=False, cases=None, limit=None, mode='fast_1view'))
    if len(cases) != 98 or len(set(cases)) != 98:
        raise RuntimeError('The E1 endpoint requires all 98 validation patients')
    expected = set(cases)
    model, checkpoint = checkpoint_model(torch, args.arm, job.directory, dev)
    case_dir = job.directory / 'eval_cases'
    case_dir.mkdir(exist_ok=True)
    out = job.directory / 'eval.json'
    report = {'schema': 'kits23-stage2-e1-one-shot-v1', 'arm': args.arm, 'status': 'evaluating', 'hardware': hardware,
              'checkpoint': checkpoint, 'seed': SEED, 'case_manifest_sha256': signature(sorted(cases)),
              'configuration': {'protocol': 'fast_1view', 'tta_views': [[]], 'precision': 'BF16 model; native Gaussian FP16 accumulator',
                                'compile': 'default, fullgraph=True', 'sdpa': 'FlashAttention only', 'step_fraction': .5,
                                'batch_size': args.batch_size, 'tail_buckets': True, 'metric_workers': args.metric_workers,
                                'native_restore': 'verified GPU nnUNet restoration followed by native_case_metrics',
                                'metric_grid': 'original native NIfTI in the clinical scorer orientation',
                                'staged_inventory_sha256': status['source_inventory_sha256'], 'data_dir': str(data),
                                'depths': list(DEPTHS[args.arm])}, 'complete_cases': 0,
              'per_case_files': str(case_dir / 'case_*.json'), 'started_utc': utc()}
    json_atomic(out, report)
    torch.cuda.reset_peak_memory_stats(dev)
    probe, extras = multimodal(torch, args, job, model, dev, hardware, data, cases, fv, historical)
    report.update(probe=probe, depths=extras)
    json_atomic(out, report)
    net = torch.compile(model, mode='default', fullgraph=True, dynamic=False)
    geom = historical.plans(fv)
    gauss, transfer = fv.gaussian(dev), torch.cuda.Stream(device=dev)
    order = fv.workload_order(cases, data)
    pending = collections.deque()
    records = {}
    start = time.monotonic()

    def finish_one():
        case, meta, futures = pending.popleft()
        records[case] = seal_case(case, meta, futures, case_dir)
        report.update(complete_cases=len(records), validation_elapsed_seconds=time.monotonic() - start)
        json_atomic(out, report)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as reads, \
         concurrent.futures.ThreadPoolExecutor(max_workers=args.metric_workers) as scores, \
         torch.inference_mode(), fv.sdpa_scope('flash'):
        image = reads.submit(fv.read_case, data, order[0], True)
        for i, case in enumerate(order):
            job.check()
            case_id, props, ct, began, read_s = image.result()
            if case_id != case or case in records:
                raise RuntimeError('Duplicate or unexpected patient from ordered reader')
            if i + 1 < len(order):
                image = reads.submit(fv.read_case, data, order[i+1], True)
            case_meta = {'case': case, '_read_started': began, 'read_seconds': read_s}
            tasks = {}
            for depth in DEPTHS[args.arm]:
                job.check()
                set_depth(model, args.arm, depth)
                torch.compiler.cudagraph_mark_step_begin()
                now = time.monotonic()
                begin = event(torch)
                logits, windows, padded, groups = fv.predict_case(net, ct, args.batch_size, [()], gauss, torch.bfloat16, dev, tail_buckets=True)
                end = event(torch)
                bundle = fv.copy_for_export(logits, props, geom, dev, transfer, 'gpu')
                task = scores.submit(score_native, case, props, bundle, (begin, end), now)
                tasks[f'L{depth}'] = ({'spatial_windows': int(windows), 'padded_window_inputs': int(padded), 'batch_group_counts': groups}, task)
                del logits, bundle
            del ct
            pending.append((case, case_meta, tasks))
            # Two cases in flight keep reads, copies and native metrics overlapped, bounding pinned native arrays.
            if len(pending) >= 2:
                finish_one()
        while pending:
            finish_one()
    wall = time.monotonic() - start
    if set(records) != expected:
        raise RuntimeError('Unresolved or repeated patients in final E1 validation')
    depth_rows = {}
    for name, extra in extras.items():
        values = {case: item['depths'][name] for case, item in records.items()}
        n = sum(r['spatial_windows'] for r in values.values())
        if n != EXPECTED_WINDOWS:
            raise ValueError(f'{name} patient windows {n} differ from the original 98-case manifest ({EXPECTED_WINDOWS})')
        metrics = pilot.aggregate_case_metrics({case: r['metrics'] for case, r in values.items()})
        metrics['nonkidney_background_false_positive'] = aggregate_background(values)
        depth_rows[name] = {**extra, 'metrics': metrics, 'cases': {case: compact_case(values[case]) for case in sorted(values)},
                            'spatial_windows': n,
                            'padded_window_inputs': sum(r['padded_window_inputs'] for r in values.values()),
                            'sum_inference_gpu_seconds': sum(r['inference_gpu_seconds'] for r in values.values()),
                            'sum_restore_gpu_seconds': sum(r['restore_gpu_seconds'] for r in values.values()),
                            'sum_transfer_gpu_seconds': sum(r['copy_gpu_seconds'] for r in values.values()),
                            'sum_native_metrics_cpu_wall_seconds': sum(r['native_metrics_cpu_wall_seconds'] for r in values.values())}
    job.check()
    report.update(status='complete', finished_utc=utc(), complete_cases=98, depths=depth_rows,
                  val_98_case_joint_wall_seconds=wall, measured_depths_in_joint_wall=list(DEPTHS[args.arm]),
                  total_evaluation_phase_wall_seconds=time.monotonic()-job.started,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(dev), peak_reserved_bytes=torch.cuda.max_memory_reserved(dev))
    json_atomic(out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--batch-size', type=int, choices=(8, 16, 24, 32, 48), default=16)
    parser.add_argument('--metric-workers', type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.metric_workers <= 4:
        parser.error('Use one to four native-metric workers per GPU process')
    with arm_job(args.arm, 'eval') as job:
        evaluate(args, job)


if __name__ == '__main__':
    main()
