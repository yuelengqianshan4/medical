"""One-shot AMR fine-token audit on the original forty Stage-0B patient crops."""

import base64
import hashlib
import importlib.util
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


STAGE0 = Path('/data2/primus-baseline/loop-v2/stage0')
MANIFEST_SHA = '5e969b281aa2d27913d59584976dc20a2747e1c5b4bcaf7bedf3acfd85eefaa1'
STRATA = ('tumor_boundary', 'small_tumor', 'cyst', 'all_tumor')
LEGACY = {'tumor_boundary': 'tumor_boundary', 'small_tumor': 'small_tumor',
          'cyst': 'cyst', 'all_tumor': 'tumor'}
CONFIGS = ((0.75, 0.0), (0.75, 1.0), (1.0, 0.0), (1.0, 1.0))
PASSES = ('r2', 'r3', 'r4')
FINE = 1536
N_TOKENS = 8000


def _config_key(pair):
    return f'beta={pair[0]:g},lambda_sem={pair[1]:g}'


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def _manifest(path):
    raw = path.read_bytes()
    phase = json.loads(raw)['phases']['audit']
    saved = phase['per_case']
    records = [row['record'] for row in saved]
    if (phase['status'] != 'complete' or len(records) != 40 or len({row['case'] for row in saved}) != 40
            or _digest(records) != MANIFEST_SHA or phase['settings']['crop_manifest_sha256'] != MANIFEST_SHA):
        raise ValueError('Expected the exact completed Stage-0B forty-crop manifest')
    if any(row['case'] != r['case'] or r['fold'] != 0 or r['split'] != 'train' or r['shape'] != [160] * 3
           for row, r in zip(saved, records)):
        raise ValueError('Stage-0B crop identity, fold or geometry changed')
    return saved, hashlib.sha256(raw).hexdigest()


def _stage0_helpers(ctx, path):
    # This isolated module has its own VOLUMES binding. Other concurrent probes
    # continue using their own imported data helpers.
    spec = importlib.util.spec_from_file_location('_amr_stage0_reference_helpers', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.VOLUMES = Path(ctx.data_dir)
    return module


def _ratio(n, d):
    return n / d if d else None


def _bitmask(indices):
    mask = np.zeros(N_TOKENS, dtype=np.bool_)
    mask[indices] = True
    return base64.b64encode(np.packbits(mask, bitorder='little').tobytes()).decode('ascii')


def _prepare_case(saved, old):
    record = saved['record']
    image, labels = old.load_crop(record)
    physical = old.audit_masks(record, labels)
    tumor_counts = old._audit_voxel_counts(labels == 2)
    counts = {'all_tumor': tumor_counts, 'cyst': old._audit_voxel_counts(labels == 3),
              'tumor_boundary': old._audit_voxel_counts(physical['tumor_boundary']),
              'small_tumor': None if record['diameter_cm'] is None else old._audit_voxel_counts(physical['small_tumor'])}
    strata = {}
    for name in STRATA:
        c = counts[name]
        prior = saved['strata'][LEGACY[name]]
        total = int(c.sum(dtype=np.int64)) if c is not None else None
        occupied = int(np.count_nonzero(c)) if c is not None else None
        if (total, occupied) != (prior['target_voxels'], prior['positive_tokens']):
            raise ValueError(f"{record['case']} {name}: physical mask no longer matches Stage-0B")
        oracle = None
        if c is not None:
            ids = np.argsort(-c, kind='stable')[:FINE]
            captured = int(c[ids].sum(dtype=np.int64))
            oracle = {'captured_voxels': captured, 'recall': _ratio(captured, total), 'mask_b64': _bitmask(ids)}
        saliency = prior.get('methods', {}).get('saliency', {})
        strata[name] = {'target_voxels': total, 'positive_tokens': occupied,
                        'oracle': oracle, 'v2_saliency_1024_captured_voxels': saliency.get('captured_voxels')}
    row = {'case': record['case'], 'record': record, 'source_row_sha256': saved['row_sha256'],
           'strata': strata, 'settings': {}}
    return image, counts, row


def _prepared_batches(saved, old, batch_size, workers):
    stream = iter(saved)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        def fill():
            for _ in range(max(0, max(batch_size * 3, workers) - len(pending))):
                item = next(stream, None)
                if item is None:
                    break
                pending.append(pool.submit(_prepare_case, item, old))
        fill()
        while pending:
            cohort = [pending.popleft().result() for _ in range(min(batch_size, len(pending)))]
            fill()
            yield cohort


def _score_batch(ctx, predict, cohort):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    b = len(cohort)
    cpu = torch.empty((b, 1, 160, 160, 160), dtype=cohort[0][0].dtype, pin_memory=True)
    torch.cat([c[0] for c in cohort], dim=0, out=cpu)
    images = cpu.to(device=ctx.device, dtype=torch.bfloat16, non_blocking=True)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        outputs, teacher = predict(images)
        if set(outputs) != set(CONFIGS) or tuple(teacher.shape) != (b, N_TOKENS, 864):
            raise ValueError('Expected four AMR settings and the shared dense teacher tokens')
        ref = ctx.embed(teacher)
        all_routes, semantic = [], []
        for pair in CONFIGS:
            entry = outputs[pair]
            routes = entry['routes']
            if len(routes) != len(PASSES) or any(tuple(t.shape) != (b, FINE) or t.dtype not in
                    (torch.int16, torch.int32, torch.int64) for t in routes):
                raise ValueError(f'Malformed fine routes for {pair}')
            if tuple(entry['tokens'].shape) != tuple(teacher.shape):
                raise ValueError('AMR and teacher token geometry differ')
            all_routes.append(torch.stack(tuple(routes), dim=0))
            current = ctx.embed(entry['tokens'])
            if len(ref) != 2 or len(current) != 2 or any(a.shape != (b, 768) or a.shape != v.shape for a, v in zip(ref, current)):
                raise ValueError('Expected native AttentionPool1D and MeanProjector embeddings')
            semantic.append(torch.stack([F.cosine_similarity(a.float(), v.float(), dim=-1)
                                         for a, v in zip(ref, current)], dim=0))
        route_tensor = torch.stack(all_routes)
        cosine_tensor = torch.stack(semantic)
        indices = route_tensor.cpu().numpy()
        cosines = cosine_tensor.cpu().numpy()
    if not np.isfinite(cosines).all():
        raise ValueError('Nonfinite frozen semantic cosine in AMR lesion audit')
    return indices, cosines


def _score_case(counts, row, indices, cosines):
    for i, pair in enumerate(CONFIGS):
        passes = {}
        for j, name in enumerate(PASSES):
            ids = indices[i, j]
            if ids.dtype.kind not in 'iu' or ids.shape != (FINE,) or np.any(ids < 0) or np.any(ids >= N_TOKENS) or np.unique(ids).size != FINE:
                raise ValueError(f"{row['case']} {pair} {name}: require exactly {FINE} distinct native fine indices")
            by_stratum = {}
            for stratum in STRATA:
                mask_counts = counts[stratum]
                total = row['strata'][stratum]['target_voxels']
                captured = int(mask_counts[ids].sum(dtype=np.int64)) if mask_counts is not None else None
                if captured is not None and captured > row['strata'][stratum]['oracle']['captured_voxels']:
                    raise ValueError(f"{row['case']} {stratum}: measured capture exceeds the independent optimum")
                by_stratum[stratum] = {'captured_voxels': captured, 'recall': _ratio(captured, total)}
            passes[name] = {'mask_b64': _bitmask(ids), 'strata': by_stratum}
        row['settings'][_config_key(pair)] = {'passes': passes, 'cos_attn': float(cosines[i, 0]), 'cos_proj': float(cosines[i, 1])}


def _summary(rows, stratum, *, source, setting=None, passes=()):
    denom = captured = available = positive = 0
    macro = []
    for row in rows:
        s = row['strata'][stratum]
        y = s['target_voxels']
        if y is None:
            continue
        if source == 'oracle':
            numerator, multiplicity = s['oracle']['captured_voxels'], 1
        elif source == 'v2':
            numerator, multiplicity = s['v2_saliency_1024_captured_voxels'], 1
        else:
            r = row['settings'][setting]['passes']
            numerator = sum(r[p]['strata'][stratum]['captured_voxels'] for p in passes)
            multiplicity = len(passes)
        available += 1
        if y:
            positive += 1
            macro.append(numerator / (multiplicity * y))
        captured += numerator
        denom += multiplicity * y
    return {'captured_voxels': captured, 'target_voxels': denom, 'pooled_recall': _ratio(captured, denom),
            'macro_recall': _ratio(sum(macro), positive), 'positive_cases': positive,
            'available_cases': available, 'unavailable_cases': len(rows) - available}


def _aggregate(rows):
    oracle = {s: _summary(rows, s, source='oracle') for s in STRATA}
    v2 = {s: _summary(rows, s, source='v2') for s in STRATA}
    settings = {}
    for pair in CONFIGS:
        key = _config_key(pair)
        def summarize(passes):
            result = {s: _summary(rows, s, source='actual', setting=key, passes=passes) for s in STRATA}
            for s, stat in result.items():
                x, y = stat['pooled_recall'], v2[s]['pooled_recall']
                stat['delta_vs_v2_saliency1024_pp'] = None if x is None or y is None else 100 * (x - y)
            return result
        settings[key] = {'beta': pair[0], 'lambda_sem': pair[1], 'passes': {p: summarize([p]) for p in PASSES},
                         'mean_over_adaptive_passes': summarize(PASSES),
                         'semantic': {metric: float(np.mean([r['settings'][key][metric] for r in rows]))
                                      for metric in ('cos_attn', 'cos_proj')}}
    return oracle, v2, settings


def run_audit(ctx, predict, *, batch_size=2, workers=4, manifest_path=None, helper_path=None):
    """Call predict(images) once per batch; map[(beta,lambda)] and native teacher are returned together."""
    if batch_size < 1 or workers < 1 or ctx.device.type != 'cuda':
        raise ValueError('The one-shot lesion audit requires a CUDA context and positive batch/worker counts')
    if manifest_path is None:
        manifest_path = STAGE0 / 'focusloop_stage0.json'
    if helper_path is None:
        helper_path = Path(__file__).resolve().parents[1] / 'stage0_focusloop.py'
    manifest_path = Path(manifest_path)
    saved, file_sha = _manifest(manifest_path)
    old = _stage0_helpers(ctx, Path(helper_path))
    rows, batches = [], []
    started = time.monotonic()
    for cohort in _prepared_batches(saved, old, batch_size, workers):
        indices, cosines = _score_batch(ctx, predict, cohort)
        for j, (_, counts, row) in enumerate(cohort):
            _score_case(counts, row, indices[:, :, j, :], cosines[:, :, j])
            rows.append(row)
        batches.append([c[2]['case'] for c in cohort])
    oracle, v2, settings = _aggregate(rows)
    fractions = {s: oracle[s]['pooled_recall'] for s in STRATA}
    return {'complete': len(rows) == 40, 'cases': len(rows), 'k_fine': FINE,
            'oracle': fractions, 'oracle_details': oracle, 'v2_saliency1024': v2, 'settings': settings,
            'per_case': rows, 'batches': batches, 'prediction_calls': len(batches), 'wall_seconds': time.monotonic()-started,
            'source_manifest': str(manifest_path), 'source_manifest_file_sha256': file_sha,
            'ordered_crop_records_sha256': MANIFEST_SHA, 'data_dir': str(ctx.data_dir),
            'scope': {'tokens': '8000 native fine sites in input-axis C order; each site covers a disjoint 8x8x8 patch',
                      'routes': 'r2, r3, r4 each receive a fresh 1536-token budget; r1 is dense',
                      'coarse_full_depth_support_fraction': 1.0,
                      'coarse_scope': 'geometric support from 1000 full-depth coarse macrocells; excluded from every fine recall',
                      'oracle': 'independent per crop and stratum; take 1536 largest voxel counts, lower flat index breaks ties',
                      'boundary': 'original tumor-side EDT on padded full-volume halo, 1.15 < d_mm <= 5',
                      'small': 'all tumor voxels when case radiographic_size <=4 cm; unknown diameter excluded',
                      'pooled': 'captured target voxels / all target voxels across eligible crops',
                      'macro': 'unweighted mean over patients with positive target denominator',
                      'mean_over_adaptive_passes': 'three observations of each voxel; sums over passes, never a union',
                      'semantic': 'mean of per-crop cosines of terminal normalized AMR vs native dense tokens under identical frozen heads',
                      'mask_b64': '1000 bytes, little-endian numpy.packbits of 8000 boolean sites',
                      'oracle_gate': 'comparison uses pooled voxel recall for boundary and small_tumor (both >=0.99)'}}


audit = run_audit
