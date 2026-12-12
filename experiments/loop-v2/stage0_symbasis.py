"""Stage-0 shared COLIPRI data and frozen feature probes. All arrays and caches live on /data2."""
import importlib.util
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import blosc2
import numpy as np
import torch
from safetensors import safe_open
from scipy.ndimage import distance_transform_edt

ROOT = Path("/home/root123/ddw/primus-baseline")
DATA = ROOT / "experiments/fold0-data/Dataset220_KiTS2023"
VOLUMES = DATA / "COLIPRIPlans_3d_fullres"
DATA_ROOT = Path("/data2/primus-baseline")
WEIGHTS = DATA_ROOT / "weights/model.safetensors"
OUT = DATA_ROOT / "loop-v2/stage0"
WIDTH = 160
REV = "5c067a5e8e188a45161a06a07714253c2cba38d2"
POOL_INFO = {"exact": True, "revision": REV,
             "encoder_vectors": "Original normalized [batch,8000,864] encoder tokens, native spatial order",
             "projector": "Original frozen Conv3d 864 to 768, 1x1x1, weight and bias",
             "pooler": "AttentionPool1D, 12 heads (768 dimensions), mean token query, full sequence keys and values, all four checkpoint MHA tensors",
             "official_implementation": f"https://huggingface.co/microsoft/colipri/blob/{REV}/src/colipri/pooling.py",
             "official_config": f"https://huggingface.co/microsoft/colipri/blob/{REV}/src/colipri/configs/model/image_encoder/pooler/default.yaml",
             "mean_projector": "Mean of 8000 projected tokens prior to pooling",
             "tensor_count": 581}

def write_result(filename, payload):
    path = OUT / filename
    if path.parent.resolve() != OUT.resolve():
        raise ValueError("JSON must be inside the Stage-0 data directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)

def load_model():
    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as stream:
        if len(stream.keys()) != 581:
            raise ValueError("Official checkpoint must contain all 581 keys")
    helper = importlib.util.spec_from_file_location("stage0_frozen_screen", ROOT / "experiments/relaxed-init/screen.py")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    historical = importlib.util.module_from_spec(helper)
    helper.loader.exec_module(historical)
    model, path = historical.load_model()
    if Path(path).resolve() != WEIGHTS.resolve():
        raise ValueError(f"Unexpected checkpoint from official plan: {path}")
    return model.eval()

@lru_cache(maxsize=1)
def _crop_inputs():
    split = json.loads((DATA / "splits_final.json").read_text())[0]
    train, val = set(split["train"]), set(split["val"])
    if train & val or len(train) != 391:
        raise ValueError("Unexpected fold-0 split")
    cases = json.loads((ROOT / "experiments/pass-depth/cases.json").read_text())
    meta = json.loads((DATA_ROOT / "kits23/dataset/kits23.json").read_text())
    diam = {r["case_id"]: None if r["radiographic_size"] in (None, "", "NA") else float(r["radiographic_size"]) for r in meta}
    plan = json.loads((DATA / "COLIPRIPlans.json").read_text())
    spacing = plan["configurations"]["3d_fullres"]["spacing"]
    return sorted(train), cases, diam, spacing

def select_crops(n, anchor=True):
    train, historical, sizes, spacing = _crop_inputs()
    hist = historical.get("cases", historical)
    anchor_ids = [f"case_{i:05d}" for i in range(4)]
    if any(case not in hist or case not in train for case in anchor_ids):
        raise ValueError("Anchor cases or membership changed")
    records = []
    def record(case, start, shape, source):
        return {"case": case, "start": [int(k) for k in start], "volume_shape": [int(k) for k in shape],
                "shape": [WIDTH]*3, "spacing_mm": list(spacing), "diameter_cm": sizes.get(case),
                "diameter_field": "KiTS23 dataset/kits23.json:radiographic_size (cm)",
                "fold": 0, "split": "train", "crop_selection": source}
    if anchor:
        for case in anchor_ids[:n]:
            m = hist[case]
            records.append(record(case, m["start"], m["volume_shape"], "exact experiments/pass-depth/cases.json"))
    seed = 17008 if anchor else 17040
    eligible = sorted(set(train)-set(anchor_ids))
    if len(records) < n:
        rng = np.random.default_rng(seed)
        for case in rng.permutation(eligible).tolist():
            arr = blosc2.open(str(VOLUMES / f"{case}_seg.b2nd"), mode="r")
            shape = np.array(arr.shape[1:])
            if np.any(shape < WIDTH):
                continue
            # Select an actual intratumoral voxel independently of image features. No GT enters token scores.
            seg = arr[0]
            tumor = seg == 2
            counts = np.count_nonzero(tumor, axis=(1,2))
            total = int(counts.sum())
            if not total:
                continue
            rank = int(rng.integers(total))
            running = np.cumsum(counts)
            z = int(np.searchsorted(running, rank, side="right"))
            slab_index = rank - (int(running[z - 1]) if z else 0)
            y, x = np.unravel_index(np.flatnonzero(tumor[z])[slab_index], tumor.shape[1:])
            center = np.array([z, y, x])
            start = np.clip(center - WIDTH//2, 0, shape-WIDTH)
            row = record(case, start, shape, f"seed {seed}; one tumor voxel drawn uniformly as crop centre before clipping")
            row["selected_lesion_voxel"] = center.tolist()
            records.append(row)
            del seg, tumor
            if len(records) == n:
                break
    if len(records) != n or len({r["case"] for r in records}) != n:
        raise ValueError(f"Found {len(records)} eligible patients, expected {n}")
    return records

def load_crop(record):
    idx = (slice(None), *(slice(i, i + WIDTH) for i in record["start"]))
    case = record["case"]
    image = blosc2.open(str(VOLUMES / f"{case}.b2nd"), mode="r")
    labels = blosc2.open(str(VOLUMES / f"{case}_seg.b2nd"), mode="r")
    ct = torch.from_numpy(image[idx]).unsqueeze(0).contiguous()
    return ct, np.asarray(labels[idx][0])

def audit_masks(record, crop_labels):
    case = record["case"]
    labels = np.asarray(crop_labels).reshape(WIDTH, WIDTH, WIDTH)
    start = np.array(record["start"])
    spacing = np.array(record["spacing_mm"], dtype=float)
    seg = blosc2.open(str(VOLUMES / f"{case}_seg.b2nd"), mode="r")
    halo = np.ceil(5. / spacing).astype(int) + 1
    lo = np.maximum(0, start - halo)
    hi = np.minimum(np.array(seg.shape[1:]), start + WIDTH + halo)
    idx = (0, *(slice(int(a), int(b)) for a, b in zip(lo, hi)))
    volume = np.asarray(seg[idx]) == 2
    padded = np.pad(volume, 1, constant_values=False)
    dist = distance_transform_edt(padded, sampling=spacing)
    inner = tuple(slice(int(k), int(k) + WIDTH) for k in start-lo+1)
    tumor = labels == 2
    if not np.array_equal(tumor, padded[inner]):
        raise ValueError(f"Segmentation crop and boundary halo disagree in {case}")
    d = record["diameter_cm"]
    return {"tumor_boundary": tumor & (dist[inner] > 1.15) & (dist[inner] <= 5.),
            "small_tumor": tumor & bool(d is not None and d <= 4),
            "provenance": {"spacing_mm": spacing.tolist(), "halo_voxels": halo.tolist(),
                           "band": "tumor-side EDT in the full preprocessed label volume, (1.15,5] mm",
                           "small": "all tumor voxels in a case with KiTS23 radiographic_size <=4 cm", "diameter_cm": d}}

def make_tokens(model, image):
    embedded = model.down_projection(image).flatten(2).transpose(1, 2).contiguous()
    tokens, rope, _ = model.eva._pos_embed(embedded)
    if tokens.shape[1:] != (8000, 864):
        raise ValueError(f"Unexpected tokens {tokens.shape}")
    return tokens, rope

@lru_cache(maxsize=2)
def _semantic_head(device_name):
    device = torch.device(device_name)
    projector = torch.nn.Conv3d(864, 768, kernel_size=1)
    pool = torch.nn.MultiheadAttention(768, 12, batch_first=True)
    with safe_open(str(WEIGHTS), framework="pt", device="cpu") as ck:
        for module, prefix in ((projector,"image_encoder.projector."),(pool,"image_encoder.pooler.attn.")):
            module.load_state_dict({k:ck.get_tensor(prefix+k) for k in module.state_dict()}, strict=True)
    return tuple(m.eval().requires_grad_(False).to(device) for m in (projector, pool))

@torch.no_grad()
def semantic_vectors(tokens):
    projector, pool = _semantic_head(str(tokens.device))
    b, n, c = tokens.shape
    if (n, c) != (8000, 864):
        raise ValueError(f"Unexpected semantic input {tokens.shape}")
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        grid = tokens.float().transpose(1,2).reshape(b,c,20,20,20)
        seq = projector(grid).flatten(2).transpose(1,2)
        mean = seq.mean(1)
        attended = pool(mean[:,None], seq, seq)[0][:,0]
    return {"attention": attended, "mean_projector": mean}



# Stage 0A. Continue on physical GPU1 from the verified CPU gates and all 12 frozen references.
#   CUDA_VISIBLE_DEVICES=1 python -u experiments/loop-v2/stage0_symbasis.py --phase all --device cuda --batch-size 4
# Repeating the same command resumes completed CUDA candidate/case rows.
import argparse
import copy
import contextlib
import datetime as sym_datetime
import fcntl
import hashlib
import inspect
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


SYM_LINEAR = (
    'attn.q_proj.weight', 'attn.q_proj.bias', 'attn.k_proj.weight',
    'attn.v_proj.weight', 'attn.v_proj.bias', 'attn.proj.weight', 'attn.proj.bias',
    'mlp.fc1_g.weight', 'mlp.fc1_g.bias', 'mlp.fc1_x.weight', 'mlp.fc1_x.bias',
    'mlp.fc2.weight', 'mlp.fc2.bias',
)
SYM_AFFINE = (
    'norm1.weight', 'norm1.bias', 'norm2.weight', 'norm2.bias',
    'attn.norm.weight', 'attn.norm.bias', 'mlp.norm.weight', 'mlp.norm.bias',
    'gamma_1', 'gamma_2',
)
# The column of a permutation-sensitive output projection is the incoming unit.
# All other matrix and affine entries in these groups index the unit on axis 0.
SYM_MLP_ROWS = ('mlp.fc1_g.weight', 'mlp.fc1_g.bias', 'mlp.fc1_x.weight',
                'mlp.fc1_x.bias', 'mlp.norm.weight', 'mlp.norm.bias')
SYM_HEAD_ROWS = ('attn.q_proj.weight', 'attn.q_proj.bias', 'attn.k_proj.weight',
                 'attn.v_proj.weight', 'attn.v_proj.bias', 'attn.norm.weight', 'attn.norm.bias')
SYM_MIDDLE = tuple(range(2, 14))
SYM_REFERENCE = 7
SYM_HALF = (5, 9, 13) * 4
SYM_SHAPE = (1, 8000, 864)
SYM_FILENAME = 'symbasis_stage0.json'


def _sym_json(value):
    if isinstance(value, dict):
        return {str(k): _sym_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sym_json(v) for v in value]
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _sym_hash(value):
    raw = json.dumps(_sym_json(value), sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()


def _sym_utc():
    return sym_datetime.datetime.now(sym_datetime.timezone.utc).isoformat()


def _sym_rel(y, ref):
    # This division and both reductions intentionally follow middle_init.py's dtype.
    value = float(((y - ref).norm() / ref.norm()).item())
    if not math.isfinite(value):
        raise ValueError('Nonfinite dense relative L2')
    return value


def _sym_metrics(y, ref, target_vectors):
    vectors = semantic_vectors(y)
    if set(target_vectors) != {'attention', 'mean_projector'} or set(vectors) != set(target_vectors):
        raise ValueError('Both attention and mean-projector semantic vectors are required')
    # middle_init.py used 2 CPU threads. Keep its vector reduction order even
    # when more cores are assigned to the expensive 8000-token block forwards.
    forward_threads = torch.get_num_threads()
    try:
        if forward_threads != 2:
            torch.set_num_threads(2)
        relative_l2 = _sym_rel(y, ref)
    finally:
        if forward_threads != 2:
            torch.set_num_threads(forward_threads)
    out = {'relative_l2': relative_l2}
    for name in sorted(target_vectors):
        candidate = vectors[name].reshape(-1).double()
        teacher = target_vectors[name].reshape(-1).double()
        if candidate.numel() != 768 or teacher.numel() != 768 or min(candidate.norm(), teacher.norm()) <= 0:
            raise ValueError(f'Invalid {name} semantic vector')
        out['cos_' + name] = float(torch.nn.functional.cosine_similarity(candidate, teacher, dim=0))
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError('Nonfinite semantic metrics')
    return out


def _sym_summary(cases, records):
    result = {}
    for label, subset in (('anchor4', records[:4]), ('stability8', records[4:]), ('all12', records)):
        rows = [cases[r['case']] for r in subset if r['case'] in cases]
        if not rows:
            continue
        item = {'count': len(rows), 'expected_count': len(subset), 'complete': len(rows) == len(subset)}
        for k in ('relative_l2', 'cos_attention', 'cos_mean_projector'):
            vals = [row[k] for row in rows]
            item[k] = float(np.mean(vals))
            item[k + '_range'] = [min(vals), max(vals)]
        result[label] = item
    return result


def _sym_describe_native(model):
    blocks = model.eva.blocks
    if len(blocks) != 16:
        raise ValueError(f'Expected 16 EVA blocks, found {len(blocks)}')
    for i, block in enumerate(blocks):
        state = block.state_dict()
        if set(state) != set(SYM_LINEAR + SYM_AFFINE):
            raise ValueError(f'Block {i} differs from the 23-key contract: {set(state) ^ set(SYM_LINEAR + SYM_AFFINE)}')
        if block.attn.num_heads != 12 or tuple(state['mlp.fc1_g.weight'].shape) != (2304, 864):
            raise ValueError(f'Block {i}: expected 12 x 72 heads and 2304 SwiGLU units')
        if any(v.device.type != 'cpu' or v.dtype != torch.float32 for v in state.values()):
            raise ValueError(f'Block {i} is not CPU FP32')
    return {'n_blocks': len(blocks), 'd_model': 864, 'heads': 12, 'head_dim': 72, 'mlp_units': 2304,
            'linear_families': list(SYM_LINEAR), 'norm_and_scale_families': list(SYM_AFFINE),
            'native_fused_attn': [bool(b.attn.fused_attn) for b in blocks]}


def _sym_use_cpu_sdpa(model):
    for block in model.eva.blocks:
        block.attn.fused_attn = True


def _sym_sequence(blocks, ids, x, rope):
    for i in ids:
        x = blocks[i](x, rope=rope)
    return x


def _sym_cache_path(native_id, record):
    return Path(OUT) / 'symbasis_cache' / native_id / (_sym_hash(record) + '.pt')


def _sym_native(model, record, cache_path):
    """All cached tensors live under OUT. At most one crop is held by the caller."""
    if cache_path.exists():
        return torch.load(cache_path, map_location='cpu', weights_only=True, mmap=True)
    start = time.perf_counter()
    ct, _ = load_crop(record)
    x, rope = make_tokens(model, ct)
    if x.shape != SYM_SHAPE or x.dtype != torch.float32 or x.device.type != 'cpu' or rope is None:
        raise ValueError(f'Unexpected real native tokens / RoPE: {x.shape}, {x.dtype}, {x.device}')
    eva = model.eva
    prefix = _sym_sequence(eva.blocks, (0, 1), x, rope)
    teacher = eva.norm(_sym_sequence(eva.blocks, range(2, 16), prefix, rope))
    y_half = eva.norm(_sym_sequence(eva.blocks, SYM_HALF + (14, 15), prefix, rope))
    target_vectors = semantic_vectors(teacher)
    half_metrics = _sym_metrics(y_half, teacher, target_vectors)
    payload = {'prefix': prefix.contiguous(), 'rope': rope.contiguous(), 'teacher': teacher.contiguous(),
               'teacher_semantics': target_vectors, 'half': half_metrics, 'compute_seconds': time.perf_counter() - start}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_path.parent, prefix='.native-', suffix='.partial', delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, cache_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return payload


def _sym_features(state, kind):
    if kind == 'mlp':
        rows, out, units = SYM_MLP_ROWS, 'mlp.fc2.weight', 2304
    else:
        rows, out, units = SYM_HEAD_ROWS, 'attn.proj.weight', 12
    parts = [state[name].reshape(units, -1) for name in rows]
    # Heads are contiguous 72-channel groups, with no within-head permutation.
    parts.append(state[out].T.contiguous().reshape(units, -1))
    return torch.cat(parts, dim=1).double()


def _sym_assignment(ref_features, layer_features):
    # The row index is the desired reference unit and the column is its source unit.
    similarity = ref_features @ layer_features.T
    rows, cols = linear_sum_assignment(similarity.numpy(), maximize=True)
    if not np.array_equal(rows, np.arange(len(rows))) or np.unique(cols).size != len(rows):
        raise ValueError('Hungarian solver did not return a full bijection')
    index = torch.from_numpy(cols.astype(np.int64, copy=False))
    score = float(similarity[torch.arange(len(rows)), index].sum())
    return index, score


def _sym_permute(state, mlp, head):
    ordered = state.copy()
    head_channels = (head[:, None] * 72 + torch.arange(72)[None, :]).flatten()
    for name in SYM_MLP_ROWS:
        ordered[name] = state[name].index_select(0, mlp)
    ordered['mlp.fc2.weight'] = state['mlp.fc2.weight'].index_select(1, mlp)
    for name in SYM_HEAD_ROWS:
        ordered[name] = state[name].index_select(0, head_channels)
    ordered['attn.proj.weight'] = state['attn.proj.weight'].index_select(1, head_channels)
    return ordered


def _sym_align(model, saved):
    native = {i: model.eva.blocks[i].state_dict() for i in SYM_MIDDLE}
    ref = native[SYM_REFERENCE]
    from_saved = all(str(i) in saved for i in SYM_MIDDLE)
    if not from_saved:
        reference_mlp, reference_heads = _sym_features(ref, 'mlp'), _sym_features(ref, 'heads')
    aligned, permutations, inverse = {}, {}, {}
    for i, state in native.items():
        start = time.perf_counter()
        if from_saved:
            item = saved[str(i)]
            mlp, head = torch.tensor(item['mlp'], dtype=torch.long), torch.tensor(item['head'], dtype=torch.long)
        else:
            if i == SYM_REFERENCE:
                mlp, head = torch.arange(2304), torch.arange(12)
                mlp_score, head_score = float(reference_mlp.square().sum()), float(reference_heads.square().sum())
            else:
                mlp, mlp_score = _sym_assignment(reference_mlp, _sym_features(state, 'mlp'))
                head, head_score = _sym_assignment(reference_heads, _sym_features(state, 'heads'))
            item = {'mlp': mlp.tolist(), 'head': head.tolist(), 'joint_inner_product_mlp': mlp_score,
                    'joint_inner_product_head': head_score, 'matching_seconds': time.perf_counter() - start}
        if not torch.equal(mlp.sort().values, torch.arange(2304)) or not torch.equal(head.sort().values, torch.arange(12)):
            raise ValueError(f'Invalid permutation for block {i}')
        permutations[str(i)] = item
        aligned[i] = _sym_permute(state, mlp, head)
        reconstructed = _sym_permute(aligned[i], mlp.argsort(), head.argsort())
        inverse[str(i)] = {name: float((reconstructed[name] - v).abs().max()) for name, v in state.items()}
        print(f'alignment layer={i} max_inverse_delta={max(inverse[str(i)].values()):g}', flush=True)
    return native, aligned, permutations, inverse


def _sym_functional(block, params, x, rope):
    return torch.func.functional_call(block, params, (x,), {'rope': rope}, strict=True)


def _sym_equivalence(model, aligned, record, dtype, native_cache=None):
    start = time.perf_counter()
    # FP64 reruns the stem, first two layers and all remaining blocks in FP64.
    # In FP32 the feature below must also agree with the earlier anchor teacher.
    ct, _ = load_crop(record)
    x, rope = make_tokens(model, ct.to(dtype))
    if x.dtype != dtype or x.shape != SYM_SHAPE or rope is None:
        raise ValueError(f'Cannot establish {dtype} native crop equivalence: {x.shape}, {x.dtype}')
    x_alt = x
    per_block, propagated = {}, {}
    for i, block in enumerate(model.eva.blocks):
        x_in = x
        x = block(x_in, rope=rope)
        if i in aligned:
            params = {name: value.to(dtype) for name, value in aligned[i].items()}
            one = _sym_functional(block, params, x_in, rope)
            per_block[str(i)] = _sym_rel(one, x)
            # Common input at layer 2 permits using the actual permuted forward above twice.
            x_alt = one if i == 2 else _sym_functional(block, params, x_alt, rope)
        elif i < 2:
            x_alt = x
        else:
            x_alt = block(x_alt, rope=rope)
        propagated[str(i)] = _sym_rel(x_alt, x)
        if i in aligned:
            print(f'{dtype} invariance layer={i} single={per_block[str(i)]:.3g} cumulative={propagated[str(i)]:.3g}', flush=True)
    teacher, alt = model.eva.norm(x), model.eva.norm(x_alt)
    full = _sym_rel(alt, teacher)
    tolerance = 1e-6 if dtype == torch.float32 else 1e-12
    result = {'case': record['case'], 'token_shape': list(x.shape), 'dtype': str(dtype), 'threshold_strict_lt': tolerance,
              'single_block_relative_l2': per_block, 'cumulative_encoder_block_relative_l2': propagated,
              'single_max_relative_l2': max(per_block.values()), 'full_16_relative_l2': full,
              'single_pass': all(v < tolerance for v in per_block.values()), 'full_16_pass': full < tolerance,
              'wall_seconds': time.perf_counter() - start}
    if native_cache is not None:
        result['anchor_native_repeat_relative_l2'] = _sym_rel(teacher, native_cache['teacher'])
        # The semantic head is FP32, so only apply it to the FP32 gate.
        result['embedding_metrics'] = _sym_metrics(alt, teacher, native_cache['teacher_semantics'])
    result['pass'] = result['single_pass'] and result['full_16_pass']
    return result


def _sym_fingerprints(records, threads):
    src = Path(__file__).read_text()
    def source_id(*funcs):
        return _sym_hash([inspect.getsource(f) for f in funcs])
    weight_path = Path('/data2/primus-baseline/weights/model.safetensors')
    weight = weight_path.stat()
    base = {'checkpoint': str(weight_path), 'weight_bytes': weight.st_size, 'weight_mtime_ns': weight.st_mtime_ns,
            'torch': str(torch.__version__), 'threads': threads, 'half_schedule': list(SYM_HALF),
            'shared_sha256': hashlib.sha256(src.split('\n# Stage 0A.', 1)[0].encode()).hexdigest(),
            'native_code': source_id(_sym_native, _sym_sequence, _sym_metrics, _sym_rel, _sym_use_cpu_sdpa)}
    native_id = _sym_hash(base)[:24]
    run_id = _sym_hash([base, records, SYM_LINEAR, SYM_AFFINE, SYM_MLP_ROWS, SYM_HEAD_ROWS,
                        source_id(_sym_align, _sym_features, _sym_assignment, _sym_permute, _sym_equivalence)])
    return native_id, run_id, base


def _sym_anchor_report(half, records):
    path = Path(ROOT) / 'experiments/loop-audit/half-init.json'
    historical = json.loads(path.read_text())
    target = float(historical['means']['later'])
    if f'{target:.5f}' != '0.48500':
        raise ValueError(f'Historical Half-Param source has unexpected anchor {target}')
    values, differences = {}, {}
    for row in records[:4]:
        case = row['case']
        values[case] = float(historical['cases'][case]['later'])
        differences[case] = half[case]['relative_l2'] - values[case]
    actual = float(np.mean([half[r['case']]['relative_l2'] for r in records[:4]]))
    return {'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'historical_per_case': values, 'per_case_delta_from_historical': differences,
            'historical_mean': target, 'measured_mean': actual, 'absolute_difference': abs(actual - target),
            'target_5dp': '0.48500', 'reproduced_5dp': f'{actual:.5f}', 'pass': f'{actual:.5f}' == '0.48500'}


def _sym_basis(states):
    """Gram eigenvectors U, scaled basis U.T @ M and the true uncentered spectrum."""
    bank, spectra = {}, {}
    total_energy = np.zeros(12, dtype=np.float64)
    for name in SYM_LINEAR:
        first = states[2][name]
        matrix = torch.stack([states[i][name].reshape(-1) for i in SYM_MIDDLE])
        gram = torch.zeros(12, 12, dtype=torch.float64)
        # An FP64 Gram accumulator avoids a second full 12 x parameter-count copy.
        for piece in matrix.split(65536, dim=1):
            double = piece.double()
            gram.addmm_(double, double.T)
        ascending, vec = torch.linalg.eigh(gram)
        if ascending[0] < -max(1., float(ascending[-1])) * 1e-10:
            raise ValueError(f'{name} depth Gram is numerically indefinite')
        eigenvalues = ascending.flip(0).clamp_min(0.)
        u = vec.flip(1)[:, :4].contiguous()
        # The scaled right basis is ΣVᵀ. This convention avoids division by tiny
        # singular values. Its least-squares coefficients are U, including for Chebyshev fitting.
        bank[name] = {'U': u, 'basis': u.T.float().contiguous() @ matrix, 'spatial_shape': tuple(first.shape)}
        energy = float(eigenvalues.sum())
        spectra[name] = {'native_tensor_shape': list(first.shape), 'numel_per_layer': first.numel(),
                         'singular_values': eigenvalues.sqrt().tolist(), 'gram_eigenvalues': eigenvalues.tolist(),
                         'energy_capture': {str(b): float(eigenvalues[:b].sum()) / energy if energy else None
                                            for b in (2, 3, 4)},
                         'zero_energy_family': energy == 0.,
                         'discrete_optimal_coefficients_for_unit_norm_bases_B4': (u * eigenvalues[:4].sqrt()).tolist()}
        total_energy += eigenvalues.numpy()
        del matrix, double, piece
    return bank, {'per_family': spectra, 'family_count': len(spectra),
                  'energy_capture_weighted_by_original_frobenius_energy': {
                      str(b): float(total_energy[:b].sum() / total_energy.sum()) if total_energy.sum() else None
                      for b in (2, 3, 4)}}


def _sym_depth_rule(r):
    t12 = (np.arange(12, dtype=np.float64) + .5) / 12
    target = (np.arange(r, dtype=np.float64) + .5) / r
    source_basis = np.polynomial.chebyshev.chebvander(2 * t12 - 1, 3)
    target_basis = np.polynomial.chebyshev.chebvander(2 * target - 1, 3)
    # Least-squares cubic on the 12 midpoint observations, evaluated on the R-grid.
    smooth = torch.from_numpy(target_basis @ np.linalg.pinv(source_basis))
    nearest = np.abs(target[:, None] - t12[None, :]).argmin(axis=1).tolist()
    return target.tolist(), nearest, smooth


def _sym_effective_weights(bank, b, coefficient_mode, nearest, smooth):
    steps = [{} for _ in nearest]
    for name, factors in bank.items():
        u = factors['U'][:, :b]
        alpha = u[nearest] if coefficient_mode == 'discrete' else smooth @ u
        packed = (alpha.float() @ factors['basis'][:b]).reshape(len(nearest), *factors['spatial_shape'])
        for j, value in enumerate(packed.unbind()):
            steps[j][name] = value
    return steps


def _sym_affines(states, nearest, smooth, cubic):
    if not cubic:
        return [{name: states[SYM_MIDDLE[index]][name] for name in SYM_AFFINE} for index in nearest]
    out = [{} for _ in nearest]
    for name in SYM_AFFINE:
        stack = torch.stack([states[layer][name].reshape(-1) for layer in SYM_MIDDLE]).double()
        result = (smooth @ stack).float().reshape(len(nearest), *states[2][name].shape)
        for j, value in enumerate(result.unbind()):
            out[j][name] = value
    return out


def _sym_variant_id(alignment, b, r, mode, affine):
    return f'{alignment}_B{b}_R{r}_{mode}_{affine}'


def _sym_candidate_crop(model, cached, native_ids, params):
    x = cached['prefix']
    rope = cached['rope']
    for i, weights in zip(native_ids, params, strict=True):
        x = _sym_functional(model.eva.blocks[i], weights, x, rope)
    y = model.eva.norm(_sym_sequence(model.eva.blocks, (14, 15), x, rope))
    return _sym_metrics(y, cached['teacher'], cached['teacher_semantics'])


def _sym_evaluate_gate(variants, anchor, unit, pool_info):
    exact = bool(pool_info.get('exact'))
    cohorts = {}
    for group in ('anchor4', 'stability8', 'all12'):
        modes = {}
        for mode in ('discrete', 'chebyshev3'):
            a = variants[_sym_variant_id('aligned', 3, 12, mode, 'native')]['aggregate'][group]
            u = variants[_sym_variant_id('unaligned', 3, 12, mode, 'native')]['aggregate'][group]
            if not a['complete'] or not u['complete']:
                raise ValueError(f'Incomplete matched comparison for {group}/{mode}')
            reduction = 1. - a['relative_l2'] / u['relative_l2'] if u['relative_l2'] else None
            l2_pass = a['relative_l2'] < .291
            gain_pass = reduction is not None and reduction >= .15
            cos_pass = a['cos_attention'] >= .95
            modes[mode] = {'aligned_relative_l2': a['relative_l2'], 'unaligned_relative_l2': u['relative_l2'],
                           'matched_relative_reduction': reduction, 'absolute_l2_lt_0.291': l2_pass,
                           'relative_gain_ge_0.15': gain_pass, 'cos_attention': a['cos_attention'],
                           'cos_mean_projector': a['cos_mean_projector'], 'attention_cos_ge_0.95': cos_pass,
                           'dense_pass': l2_pass and gain_pass, 'verified_cosine_pass': cos_pass if exact else None}
        cohorts[group] = modes
    primary = cohorts['anchor4'].values()
    dense_pass = all(m['dense_pass'] for m in primary)
    cos_pass = all(m['attention_cos_ge_0.95'] for m in primary)
    verdict = bool(anchor['pass'] and unit['pass'] and dense_pass and cos_pass) if exact else (False if not dense_pass else None)
    return {'pass': verdict, 'primary_cohort': 'anchor4', 'anchor_reproduced': anchor['pass'],
            'permutation_pass': unit['pass'], 'degree3_and_discrete_R12_pass_dense': dense_pass,
            'native_attention_pooler_verified': exact, 'both_R12_pass_verified_semantics': cos_pass if exact else None,
            'aggregation': 'Arithmetic mean of per-crop L2 or cosine, matching the original four-crop mean; '
                           'matched improvement = 1 - aligned_mean / unaligned_mean. The extra eight are a stability check.',
            'by_cohort': cohorts}


def _sym_run_candidates(model, native, aligned, records, paths, data, save, alignments=('unaligned', 'aligned')):
    # Cache the decomposition for both alignment conditions, then materialize only
    # one (alignment, B, R, coefficient_mode) set of linear weights at a time.
    current_code = _sym_hash([inspect.getsource(f) for f in (_sym_basis, _sym_depth_rule, _sym_effective_weights,
                              _sym_affines, _sym_candidate_crop, _sym_variant_id, _sym_evaluate_gate)])
    if data.get('grid_code_sha256') != current_code:
        data['variants'] = {}
        data['spectrum'] = {}
        data['grid_code_sha256'] = current_code
    banks = {}
    all_states = {a: (native if a == 'unaligned' else aligned) for a in alignments}
    for alignment, states in all_states.items():
        start = time.perf_counter()
        banks[alignment], spectrum = _sym_basis(states)
        spectrum['wall_seconds'] = time.perf_counter() - start
        data['spectrum'][alignment] = spectrum
        save('gram_' + alignment)
        print(f'Gram {alignment} energy={spectrum["energy_capture_weighted_by_original_frobenius_energy"]}', flush=True)
    data['depth_model'] = {'svd': 'Uncentered, independent FP64 12x12 Gram per each of 13 named linear/bias tensors. '
                                  'Effective weights use the rank-B scaled right basis U.T@M and coefficients U.',
                           'continuous': 'degree-3 Chebyshev least-squares fit on z=2t-1 with t=(step-.5)/R',
                           'discrete_R8': 'Optimal coefficients at nearest original midpoint. No noninteger discrete coefficients are learned.',
                           'affine_native': 'All ten norm/bias/LayerScale tensors retain the nearest native depth, including co-permutation.',
                           'affine_chebyshev3': 'Continuous coefficients and independent cubic least-squares interpolation of all ten affine tensors.',
                           'logits': 'Dense metric is post-eva.norm encoder tokens N=8000 by D=864.',
                           'wall_target_seconds': 180, 'expected_variants': 36}
    for b in (3, 2, 4):
        for r in (12, 8):
            target, nearest, smooth = _sym_depth_rule(r)
            layer_ids = [SYM_MIDDLE[k] for k in nearest]
            for mode in ('discrete', 'chebyshev3'):
                for alignment, states in all_states.items():
                    norm_modes = ('native', 'chebyshev3') if mode == 'chebyshev3' else ('native',)
                    need = []
                    for affine_mode in norm_modes:
                        ident = _sym_variant_id(alignment, b, r, mode, affine_mode)
                        item = data['variants'].setdefault(ident, {'B': b, 'R': r, 'alignment': alignment,
                            'coefficient_mode': mode, 'norm_scale_mode': affine_mode, 't': target,
                            'nearest_native_blocks_zero_based': layer_ids, 'cases': {}})
                        if len(item['cases']) != len(records):
                            need.append((ident, affine_mode, item))
                    if not need:
                        continue
                    start = time.perf_counter()
                    linear = _sym_effective_weights(banks[alignment], b, mode, nearest, smooth)
                    synthesis_s = time.perf_counter() - start
                    for ident, affine_mode, item in need:
                        affines = _sym_affines(states, nearest, smooth, affine_mode == 'chebyshev3')
                        params = [lin | aff for lin, aff in zip(linear, affines, strict=True)]
                        item['linear_synthesis_seconds'] = synthesis_s
                        for record in records:
                            case = record['case']
                            if case in item['cases']:
                                continue
                            cached = _sym_native(model, record, paths[case])
                            t0 = time.perf_counter()
                            row = _sym_candidate_crop(model, cached, layer_ids, params)
                            row['candidate_and_metric_seconds'] = time.perf_counter() - t0
                            item['cases'][case] = row
                            item['aggregate'] = _sym_summary(item['cases'], records)
                            del cached
                            save(f'candidate_{ident}_{case}')
                            print(f'{ident} {case} rel_l2={row["relative_l2"]:.6f} cos={row["cos_attention"]:.6f}', flush=True)
                        del params, affines
                    del linear
    _sym_validate_grid(data, records, alignments)


def _sym_validate_grid(data, records, alignments):
    case_ids = {r['case'] for r in records}
    expected = {_sym_variant_id(a, b, r, m, n) for a in alignments for b in (2, 3, 4) for r in (12, 8)
                for m in ('discrete', 'chebyshev3') for n in (('native', 'chebyshev3') if m == 'chebyshev3' else ('native',))}
    participants = {k for k, row in data['variants'].items() if row['alignment'] in alignments}
    if expected != participants:
        raise RuntimeError(f'SymBasis variant keys differ: missing={expected - participants}, extra={participants - expected}')
    for key in expected:
        variant = data['variants'][key]
        if set(variant['cases']) != case_ids or not all(variant['aggregate'][g]['complete'] for g in ('anchor4','stability8','all12')):
            raise RuntimeError(f'SymBasis incomplete for {key}')
    for a in alignments:
        if set(data['spectrum'][a]['per_family']) != set(SYM_LINEAR):
            raise RuntimeError(f'Missing Gram spectra for {a}')


def _sym_worker_filename(alignment):
    return f'symbasis_stage0.{alignment}_worker.json'


def _sym_parallel_grid(args, model, native, aligned, records, paths, data, save):
    cmd = ['taskset', '-c', args.second_cpus, sys.executable, '-u', str(Path(__file__).resolve()), '--phase', 'all',
           '--threads', str(args.threads), '--alignment-worker', 'aligned']
    log_path = Path(OUT) / 'symbasis_aligned_worker.log'
    with log_path.open('a', buffering=1) as log:
        worker = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
        data['parallel_execution'] = {'worker_command': cmd, 'worker_log': str(log_path), 'worker_pid': worker.pid,
                                      'primary_cpu_affinity': sorted(os.sched_getaffinity(0)),
                                      'primary_shard': 'unaligned', 'worker_shard': 'aligned'}
        save('parallel_grid_started')
        try:
            _sym_run_candidates(model, native, aligned, records, paths, data, save, ('unaligned',))
            save('waiting_for_aligned_shard')
            if worker.wait() != 0:
                raise RuntimeError(f'Aligned evaluator failed; inspect {log_path}')
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
    path = Path(OUT) / _sym_worker_filename('aligned')
    other = json.loads(path.read_text())
    if (other.get('run_id') != data['run_id'] or other.get('grid_code_sha256') != data['grid_code_sha256']
            or other.get('status') != 'SHARD_COMPLETE' or other.get('crop_records') != records):
        raise RuntimeError('Aligned shard failed provenance or completion validation')
    _sym_validate_grid(other, records, ('aligned',))
    for key, row in other['variants'].items():
        if row['alignment'] == 'aligned':
            data['variants'][key] = row
    data['spectrum']['aligned'] = other['spectrum']['aligned']
    data['parallel_execution']['worker_cpu_affinity'] = other['worker_cpu_affinity']
    data['parallel_execution']['worker_report'] = str(path)
    data['parallel_execution']['worker_report_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()


def _sym_run(args):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    records = _sym_json(select_crops(12, anchor=True))
    if len(records) != 12 or len({r['case'] for r in records}) != 12:
        raise ValueError('Expected 12 independent crops from distinct training cases')
    if [r['case'] for r in records[:4]] != [f'case_{i:05d}' for i in range(4)]:
        raise ValueError('The four historical anchors must occupy the first four positions')
    native_id, run_id, native_provenance = _sym_fingerprints(records, args.threads)
    filename = _sym_worker_filename(args.alignment_worker) if args.alignment_worker else SYM_FILENAME
    output_path = Path(OUT) / filename
    data = json.loads(output_path.read_text()) if output_path.exists() else {}
    if args.alignment_worker:
        primary = json.loads((Path(OUT) / SYM_FILENAME).read_text())
        if primary.get('run_id') != run_id or not primary.get('unit_tests', {}).get('pass') or len(primary['half_param']['cases']) != 12:
            raise RuntimeError('Worker requires a verified same-run primary with all 12 native references')
        if data.get('run_id') != run_id:
            data = primary.copy()
        data['worker_cpu_affinity'] = sorted(os.sched_getaffinity(0))
        data['alignment_worker'] = args.alignment_worker
    if data.get('run_id') != run_id:
        data = {'schema_version': 1, 'run_id': run_id, 'started_utc': _sym_utc(), 'crop_records': records,
                'native_cache_id': native_id, 'native_provenance': native_provenance, 'half_param': {'cases': {}},
                'variants': {}, 'unit_tests': {}, 'reference_layer_zero_based': SYM_REFERENCE,
                'environment': {'torch': str(torch.__version__), 'threads': args.threads,
                                'metric_vector_norm_threads': 2, 'host': platform.node(), 'device': 'cpu',
                                'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None}}
    start = time.perf_counter()
    prior_seconds = data.get('observed_process_wall_seconds', 0.)
    def save(phase, status='RUNNING'):
        data.update({'status': status, 'phase': phase, 'updated_utc': _sym_utc(),
                     'observed_process_wall_seconds': prior_seconds + time.perf_counter() - start,
                     'last_invocation': list(sys.argv), 'semantic_pooling': _sym_json(POOL_INFO)})
        write_result(filename, _sym_json(data))

    try:
        model = load_model().cpu().eval()
        data['architecture'] = _sym_describe_native(model)
        _sym_use_cpu_sdpa(model)
        data['architecture']['effective_fused_attn'] = [b.attn.fused_attn for b in model.eva.blocks]
        paths = {r['case']: _sym_cache_path(native_id, r) for r in records}
        half = data['half_param']['cases']
        def native_half(subset):
            for r in subset:
                case = r['case']
                if case in half and paths[case].exists():
                    continue
                cached = _sym_native(model, r, paths[case])
                half[case] = {**cached['half'], 'native_and_half_compute_seconds': cached['compute_seconds']}
                data['half_param']['aggregate'] = _sym_summary(half, records)
                del cached
                save('half_param_' + case)
                print(f'Half-Param {case} rel_l2={half[case]["relative_l2"]:.9f}', flush=True)

        save('anchor')
        native_half(records[:4])
        anchor = _sym_anchor_report(half, records)
        data['anchor'] = anchor
        save('anchor_verified' if anchor['pass'] else 'anchor_mismatch')
        print(f'anchor measured={anchor["measured_mean"]:.9f} historical={anchor["historical_mean"]:.9f}', flush=True)
        if not anchor['pass']:
            data['gate'] = {'pass': False, 'reason': 'Historical Half-Param anchor did not reproduce to five decimal places'}
            save('anchor_mismatch', 'ANCHOR_MISMATCH')
            return
        if args.phase == 'anchor':
            save('anchor_verified', 'PHASE_COMPLETE')
            return

        first = records[0]
        native, aligned, permutations, inverse = _sym_align(model, data.get('permutations', {}))
        data['permutations'] = permutations
        unit = data['unit_tests']
        inverse_max = max(max(row.values()) for row in inverse.values())
        unit['inverse'] = {'max_absolute_difference': inverse_max, 'per_block_per_tensor_max_absolute_difference': inverse,
                           'tensor_comparisons': sum(len(v) for v in inverse.values()), 'pass': inverse_max == 0.}
        save('inverse_checked')
        if 'fp32' not in unit:
            cached = _sym_native(model, first, paths[first['case']])
            unit['fp32'] = _sym_equivalence(model, aligned, first, torch.float32, cached)
            del cached
        unit['pass'] = unit['inverse']['pass'] and unit['fp32']['pass']
        save('permutation_fp32_checked')
        if not unit['fp32']['pass'] and not args.skip_fp64 and 'fp64' not in unit:
            save('fp64_diagnostic')
            double_model = copy.deepcopy(model).to(dtype=torch.float64).eval()
            unit['fp64'] = _sym_equivalence(double_model, aligned, first, torch.float64)
            del double_model
            save('fp64_diagnostic_complete')
        if not unit['pass']:
            data['gate'] = {'pass': False, 'reason': 'Mandatory inverse/CPU FP32 permutation test failed',
                            'svd_permitted': False, 'candidate_feature_and_semantic_gates': 'not_evaluated'}
            # Stability of the historical baseline is independent of the SVD gate.
            if args.phase == 'all':
                native_half(records[4:])
            save('stopped_before_svd', 'FAIL')
            return
        if args.phase == 'invariance':
            save('permutation_verified', 'PHASE_COMPLETE')
            return

        native_half(records[4:])
        if args.alignment_worker:
            _sym_run_candidates(model, native, aligned, records, paths, data, save, (args.alignment_worker,))
            save('worker_complete', 'SHARD_COMPLETE')
            return
        if args.parallel_sockets:
            _sym_parallel_grid(args, model, native, aligned, records, paths, data, save)
        else:
            _sym_run_candidates(model, native, aligned, records, paths, data, save)
        _sym_validate_grid(data, records, ('unaligned', 'aligned'))
        data['gate'] = _sym_evaluate_gate(data['variants'], data['anchor'], data['unit_tests'], POOL_INFO)
        verdict = data['gate']['pass']
        save('complete', 'INCONCLUSIVE' if verdict is None else ('PASS' if verdict else 'FAIL'))
    except Exception as exc:
        data['last_error'] = {'type': type(exc).__name__, 'message': str(exc), 'time_utc': _sym_utc()}
        save(data.get('phase', 'startup'), 'ERROR')
        raise


@contextlib.contextmanager
def _sym_cuda_sdpa(telemetry, tile):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    functional = torch.nn.functional
    original = functional.scaled_dot_product_attention
    choices = {}
    def routed(q, k, v, attn_mask=None, dropout_p=0., is_causal=False, *, scale=None, enable_gqa=False):
        if attn_mask is not None or dropout_p != 0. or is_causal or enable_gqa:
            raise ValueError('Stage-0A expects native unmasked, noncausal evaluation SDPA')
        if q.dtype != torch.float32 or q.device.type != 'cuda':
            raise ValueError('Stage-0A CUDA attention must run in FP32')
        key = f'B{q.shape[0]}_H{q.shape[1]}_Q{q.shape[-2]}_K{k.shape[-2]}_D{q.shape[-1]}'
        previous = choices.get(key)
        if previous is None:
            telemetry.setdefault('backend_trials', {})[key] = []
        for name, backend in [('efficient', SDPBackend.EFFICIENT_ATTENTION), ('cudnn', SDPBackend.CUDNN_ATTENTION)]:
            if previous is not None and previous != name:
                continue
            try:
                with sdpa_kernel(backend):
                    y = original(q, k, v, scale=scale)
                choices[key] = name
                telemetry.setdefault('backend_by_shape', {})[key] = name
                return y
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, NotImplementedError) as exc:
                if previous is not None:
                    raise
                telemetry['backend_trials'][key].append({'backend': name, 'error': str(exc)[:1000]})
        # Every query evaluates its softmax over *all* original keys. The tile
        # bounds only the transient score matrix and preserves the native scale.
        choices[key] = 'math_query_tiled'
        telemetry.setdefault('backend_by_shape', {})[key] = 'math_query_tiled'
        with sdpa_kernel(SDPBackend.MATH):
            return torch.cat([original(part, k, v, scale=scale) for part in q.split(tile, dim=-2)], dim=-2)
    functional.scaled_dot_product_attention = routed
    try:
        yield
    finally:
        functional.scaled_dot_product_attention = original


def _sym_cuda_device(name):
    if not torch.cuda.is_available():
        raise RuntimeError('The Stage-0A continuation requires CUDA')
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if name == 'cuda':
        if mask and '1' in mask.split(','):
            index = mask.split(',').index('1')
        elif torch.cuda.device_count() == 1 and not (mask and mask.isdecimal() and mask != '1'):
            index = 0
        elif not mask and torch.cuda.device_count() > 1:
            index = 1
        else:
            raise ValueError('Select the authorized physical GPU with CUDA_VISIBLE_DEVICES=1')
    else:
        index = torch.device(name).index
    device = torch.device('cuda', index)
    torch.cuda.set_device(device)
    return device


def _sym_verified_cpu(data):
    records = data['crop_records']
    prov = data['native_provenance']
    stat = Path(prov['checkpoint']).stat()
    if stat.st_size != prov['weight_bytes'] or stat.st_mtime_ns != prov['weight_mtime_ns'] or str(torch.__version__) != prov['torch']:
        raise RuntimeError('CPU reference checkpoint or PyTorch version differs')
    old_code = _sym_hash([inspect.getsource(f) for f in (_sym_align, _sym_features, _sym_assignment, _sym_permute, _sym_equivalence)])
    check = _sym_hash([prov, records, SYM_LINEAR, SYM_AFFINE, SYM_MLP_ROWS, SYM_HEAD_ROWS, old_code])
    if data['run_id'] != check or data['native_cache_id'] != _sym_hash(prov)[:24]:
        raise RuntimeError('CPU gate fingerprint mismatch')
    if len(records) != 12 or len({r['case'] for r in records}) != 12 or len(data['half_param']['cases']) != 12:
        raise RuntimeError('All 12 canonical CPU references are required')
    recomputed = _sym_anchor_report(data['half_param']['cases'], records)
    if not data['anchor']['pass'] or not recomputed['pass'] or recomputed['source_sha256'] != data['anchor']['source_sha256']:
        raise RuntimeError('The recorded four-crop CPU anchor is not verified')
    unit = data['unit_tests']
    if not (unit['pass'] and unit['fp32']['full_16_relative_l2'] < 1e-6 and unit['fp32']['single_max_relative_l2'] < 1e-6
            and unit['inverse']['max_absolute_difference'] == 0. and unit['inverse']['tensor_comparisons'] == 276):
        raise RuntimeError('CPU permutation tests did not pass')
    return records


def _sym_archive_cpu(data):
    if 'cpu_candidate_archive' in data:
        return
    sources = [(SYM_FILENAME, data)]
    aux = Path(OUT) / _sym_worker_filename('aligned')
    if aux.exists():
        part = json.loads(aux.read_text())
        if part.get('run_id') == data['run_id']:
            sources.append((aux.name, part))
    history = {'device': 'cpu', 'run_id': data['run_id'], 'grid_code_sha256': data.get('grid_code_sha256'),
               'variants': {}, 'spectra': {}, 'source_reports': []}
    for name, src in sources:
        history['source_reports'].append(name)
        history['spectra'].update(src.get('spectrum', {}))
        for ident, variant in src.get('variants', {}).items():
            rows = history['variants'].setdefault(ident, {})
            rows.update({c: {**row, 'device': 'cpu'} for c, row in variant['cases'].items()})
    data['cpu_candidate_archive'] = history


def _sym_cuda_refs(data, records, device):
    n = len(records)
    prefix = torch.empty(n, 8000, 864, device=device)
    full_teacher = torch.empty_like(prefix)
    arrays = {k: torch.empty(n, 768, device=device) for k in ('attention', 'mean_projector')}
    rope_cpu = None
    for j, r in enumerate(records):
        path = _sym_cache_path(data['native_cache_id'], r)
        cache = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if cache['prefix'].shape != SYM_SHAPE or cache['teacher'].shape != SYM_SHAPE or cache['teacher'].dtype != torch.float32:
            raise ValueError(f'Invalid canonical CPU cache for {r["case"]}')
        if cache['half']['relative_l2'] != data['half_param']['cases'][r['case']]['relative_l2']:
            raise ValueError(f'CPU cache differs from recorded Half row for {r["case"]}')
        if rope_cpu is not None and not torch.equal(rope_cpu, cache['rope']):
            raise ValueError('The fixed 160³ crop grid produced different RoPE tables across cases')
        rope_cpu = cache['rope']
        prefix[j].copy_(cache['prefix'][0]); full_teacher[j].copy_(cache['teacher'][0])
        for key in arrays:
            arrays[key][j].copy_(cache['teacher_semantics'][key][0])
    return {'prefix': prefix, 'teacher': full_teacher, 'teacher_norm': torch.linalg.vector_norm(full_teacher.flatten(1), dim=1),
            'semantics': arrays, 'rope': rope_cpu.to(device)}


def _sym_cuda_metrics(y, ids, refs):
    vectors = semantic_vectors(y)
    # Only the per-case scalar readouts leave the GPU in the candidate grid.
    residual = (y - refs['teacher'][ids]).flatten(1)
    dense = (torch.linalg.vector_norm(residual, dim=1) / refs['teacher_norm'][ids]).cpu().tolist()
    cos = {k: torch.nn.functional.cosine_similarity(v.double(), refs['semantics'][k][ids].double(), dim=1).cpu().tolist()
           for k, v in vectors.items()}
    out = [{'relative_l2': dense[j], **{'cos_' + k: vals[j] for k, vals in cos.items()}, 'device': str(y.device),
            'batch_size': len(ids), 'forward_dtype': 'float32', 'reference_device': 'cpu'} for j in range(len(ids))]
    if any(not math.isfinite(r[k]) for r in out for k in ('relative_l2','cos_attention','cos_mean_projector')):
        raise ValueError('Nonfinite CUDA feature or semantic result')
    return out


def _sym_cuda_calibration(model, records, refs, device, data):
    result = {'absolute_metric_tolerance': 1e-4, 'teacher_relative_l2_tolerance': 1e-4, 'cases': {},
              'half_comparison': 'The CPU cache stores Half metrics. GPU Half is compared on relative L2 and both cosines.'}
    for i, record in enumerate(records[:4]):
        ct, _ = load_crop(record)
        x, rope = make_tokens(model, ct.float().to(device))
        prefix = _sym_sequence(model.eva.blocks, (0, 1), x, rope)
        teacher = model.eva.norm(_sym_sequence(model.eva.blocks, range(2, 16), prefix, rope))
        half = model.eva.norm(_sym_sequence(model.eva.blocks, SYM_HALF + (14,15), prefix, rope))
        native = _sym_cuda_metrics(teacher, [i], refs)[0]
        h = _sym_cuda_metrics(half, [i], refs)[0]
        ref = data['half_param']['cases'][record['case']]
        delta = {k: h[k] - ref[k] for k in ('relative_l2','cos_attention','cos_mean_projector')}
        historical_norm_half = _sym_rel(half.cpu(), refs['teacher'][i:i+1].cpu())
        result['cases'][record['case']] = {'native_teacher_against_cpu': native, 'gpu_half_against_cpu_teacher': h,
            'gpu_half_rel_l2_to_gpu_teacher': _sym_rel(half, teacher), 'gpu_minus_cpu_half_metrics': delta,
            'historical_two_thread_norm_on_gpu_half_output': historical_norm_half,
            'historical_norm_minus_gpu_norm_on_same_output': historical_norm_half - h['relative_l2'],
            'native_prefix_relative_l2': _sym_rel(prefix, refs['prefix'][i:i+1]),
            'pass': native['relative_l2'] <= 1e-4 and all(abs(z) <= 1e-4 for z in delta.values())}
    result['pass'] = all(v['pass'] for v in result['cases'].values())
    result['gpu_half_mean'] = float(np.mean([v['gpu_half_against_cpu_teacher']['relative_l2'] for v in result['cases'].values()]))
    return result


def _sym_cuda_basis(states, previous, device):
    # Use the exact CPU eigenvectors from the verified same-run Gram whenever
    # available. Rebuild the scaled right basis on CUDA in FP32.
    reuse = previous and set(previous.get('per_family', {})) == set(SYM_LINEAR)
    bank, per_family = {}, {}
    total = np.zeros(12, dtype=np.float64)
    for name in SYM_LINEAR:
        matrix = torch.stack([states[i][name].reshape(-1).to(device) for i in SYM_MIDDLE])
        if reuse:
            row = previous['per_family'][name]
            sigma = torch.tensor(row['singular_values'][:4], dtype=torch.float64, device=device)
            coeff = torch.tensor(row['discrete_optimal_coefficients_for_unit_norm_bases_B4'], dtype=torch.float64, device=device)
            u = torch.where(sigma > 0, coeff / sigma.clamp_min(torch.finfo(torch.float64).tiny), 0.)
        else:
            double = matrix.double()
            eigen, vec = torch.linalg.eigh(double @ double.T)
            del double
            energy = eigen.flip(0).clamp_min(0.)
            u = vec.flip(1)[:, :4].contiguous()
            values = energy.cpu().numpy()
            per_family[name] = {'native_tensor_shape': list(states[2][name].shape), 'numel_per_layer': states[2][name].numel(),
                'singular_values': energy.sqrt().cpu().tolist(), 'gram_eigenvalues': values.tolist(),
                'energy_capture': {str(b): float(values[:b].sum()/values.sum()) if values.sum() else None for b in (2,3,4)},
                'zero_energy_family': not bool(values.sum()),
                'discrete_optimal_coefficients_for_unit_norm_bases_B4': (u*energy[:4].sqrt()).cpu().tolist()}
            total += values
        bank[name] = {'U': u, 'basis': u.T.contiguous().float() @ matrix,
                      'spatial_shape': tuple(states[2][name].shape)}
    spectrum = dict(previous, eigenvector_source='same-run verified CPU Gram') if reuse else {
        'per_family': per_family, 'family_count': len(per_family), 'eigenvector_source': 'CUDA FP64 Gram',
        'energy_capture_weighted_by_original_frobenius_energy': {
            str(b): float(total[:b].sum()/total.sum()) if total.sum() else None for b in (2,3,4)}}
    return bank, spectrum


def _sym_cuda_candidate(model, ids, refs, layers, params):
    x = refs['prefix'][ids]
    for layer, state in zip(layers, params, strict=True):
        x = _sym_functional(model.eva.blocks[layer], state, x, refs['rope'])
    y = model.eva.norm(_sym_sequence(model.eva.blocks, (14,15), x, refs['rope']))
    return _sym_cuda_metrics(y, ids, refs)


def _sym_cuda_grid(model, all_states, records, refs, data, args, device, save):
    banks = {}
    for a, states in all_states.items():
        banks[a], data['spectrum'][a] = _sym_cuda_basis(states, data['cpu_candidate_archive']['spectra'].get(a), device)
    save('gpu_gram_ready')
    limit = args.batch_size
    for b in (3,2,4):
        for r in (12,8):
            target, nearest, smooth = _sym_depth_rule(r)
            smooth = smooth.to(device)
            layers = [SYM_MIDDLE[j] for j in nearest]
            for mode in ('discrete','chebyshev3'):
                for a, states in all_states.items():
                    linear = [dict() for _ in nearest]
                    for name, factors in banks[a].items():
                        u = factors['U'][:, :b]
                        alpha = u[nearest] if mode == 'discrete' else smooth @ u
                        packed = (alpha.to(device, torch.float32) @ factors['basis'][:b]).reshape(r, *factors['spatial_shape'])
                        for l, val in zip(linear, packed.unbind(), strict=True):
                            l[name] = val
                    for affine_mode in (('native','chebyshev3') if mode == 'chebyshev3' else ('native',)):
                        ident = _sym_variant_id(a,b,r,mode,affine_mode)
                        item = data['variants'].setdefault(ident, {'B': b, 'R': r, 'alignment': a, 'coefficient_mode': mode,
                            'norm_scale_mode': affine_mode, 't': target, 'nearest_native_blocks_zero_based': layers, 'cases': {},
                            'device': str(device), 'forward_dtype': 'float32'})
                        affines = _sym_affines(states, nearest, smooth, affine_mode == 'chebyshev3')
                        params = [l | aff for l,aff in zip(linear,affines,strict=True)]
                        pending = [j for j,z in enumerate(records) if z['case'] not in item['cases']]
                        while pending:
                            ids = pending[:limit]
                            start = time.perf_counter()
                            try:
                                rows = _sym_cuda_candidate(model, ids, refs, layers, params)
                            except torch.cuda.OutOfMemoryError:
                                if len(ids) == 1:
                                    raise
                                limit = max(1, len(ids)//2)
                                data['gpu_execution'].setdefault('oom_retries', []).append({'variant': ident, 'new_batch_size': limit})
                                rows = None
                            if rows is None:
                                torch.cuda.empty_cache()
                                continue
                            elapsed = time.perf_counter() - start
                            for idx, row in zip(ids, rows, strict=True):
                                row['batch_wall_seconds'] = elapsed
                                item['cases'][records[idx]['case']] = row
                                prior = data['cpu_candidate_archive']['variants'].get(ident,{}).get(records[idx]['case'])
                                if prior:
                                    row['gpu_minus_cpu'] = {k: row[k]-prior[k] for k in ('relative_l2','cos_attention','cos_mean_projector')}
                            pending = pending[len(ids):]
                            item['aggregate'] = _sym_summary(item['cases'], records)
                            save(f'gpu_{ident}_{len(item["cases"])}of12')
                        del affines, params
                    del linear
    _sym_validate_grid(data, records, ('unaligned','aligned'))


def _sym_cuda_pair_report(data):
    values = {}
    maximum = {k:0. for k in ('relative_l2','cos_attention','cos_mean_projector')}
    for ident, cpurows in data['cpu_candidate_archive']['variants'].items():
        for case, cpu in cpurows.items():
            gpu = data['variants'][ident]['cases'][case]
            delta = {k: gpu[k]-cpu[k] for k in maximum}
            for k in maximum:
                maximum[k] = max(maximum[k], abs(delta[k]))
            values.setdefault(ident,{})[case] = {'cpu': {k:cpu[k] for k in maximum}, 'gpu': {k:gpu[k] for k in maximum}, 'gpu_minus_cpu': delta}
    n = sum(len(rows) for rows in values.values())
    return {'matched_rows': n, 'absolute_tolerance': 1e-4, 'max_abs_difference': maximum, 'per_match': values,
            'pass': max(maximum.values()) <= 1e-4 if n else None}


def _sym_run_gpu(args):
    device = _sym_cuda_device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1' or os.environ.get('NVIDIA_TF32_OVERRIDE') == '1':
        raise ValueError('An environment override forces TF32')
    path = Path(OUT) / SYM_FILENAME
    data = json.loads(path.read_text())
    records = _sym_verified_cpu(data)
    _sym_archive_cpu(data)
    props = torch.cuda.get_device_properties(device)
    code = _sym_hash([inspect.getsource(f) for f in (_sym_cuda_sdpa, _sym_cuda_refs, _sym_cuda_metrics, _sym_cuda_calibration,
        _sym_cuda_basis, _sym_cuda_candidate, _sym_cuda_grid, _sym_depth_rule, _sym_affines, _sym_evaluate_gate,
        make_tokens, load_model, semantic_vectors, _semantic_head)])
    ident = _sym_hash([data['run_id'], code, torch.__version__, torch.version.cuda, str(getattr(props,'uuid',props.name)),
                       args.batch_size, args.query_tile, False, False])
    if data.get('gpu_run_id') != ident:
        data['gpu_run_id'] = ident
        data['grid_code_sha256'] = code
        data['variants'] = {}; data['spectrum'] = {}; data['gpu_calibration'] = {}
        data['gpu_execution'] = {'device': str(device), 'name': props.name, 'uuid': str(getattr(props,'uuid','')),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'cuda': torch.version.cuda, 'requested_batch_size': args.batch_size,
            'query_tile_if_math': args.query_tile, 'autocast': False, 'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32, 'feature_forward_dtype': 'torch.float32', 'cpu_threads': 2,
            'reference': 'Frozen historical CPU FP32 native prefix, 16-block teacher and semantic vectors for each of the same 12 crops.',
            'dense_metric': 'Per-crop FP32 CUDA vector norms against frozen CPU outputs resident on GPU. Two-thread CPU norm calibration on four examples only.',
            'cpu_forward_calls_in_cuda_continuation': 0, 'sdpa': {}}
        data.pop('gate',None); data.pop('last_error',None)
    t0 = time.perf_counter(); prev = data.get('observed_process_wall_seconds',0.)
    def save(phase, status='RUNNING'):
        data.update({'status': status, 'phase': phase, 'updated_utc': _sym_utc(), 'last_invocation': list(sys.argv),
            'observed_process_wall_seconds': prev + time.perf_counter()-t0, 'semantic_pooling': _sym_json(POOL_INFO)})
        write_result(SYM_FILENAME, _sym_json(data))
    try:
        save('gpu_reference_validation')
        refs = _sym_cuda_refs(data, records, device)
        cpu_model = load_model().cpu().eval()
        _sym_describe_native(cpu_model)
        model = copy.deepcopy(cpu_model).to(device=device, dtype=torch.float32).eval()
        del cpu_model
        native = {i: model.eva.blocks[i].state_dict() for i in SYM_MIDDLE}
        aligned = {}
        for i, state in native.items():
            p = data['permutations'][str(i)]
            mlp = torch.tensor(p['mlp'], device=device)
            heads = torch.tensor(p['head'], device=device)
            head_idx = (heads[:,None]*72 + torch.arange(72,device=device)[None,:]).flatten()
            aligned[i] = dict(state)
            for n in SYM_MLP_ROWS:
                aligned[i][n] = state[n].index_select(0, mlp)
            for n in SYM_HEAD_ROWS:
                aligned[i][n] = state[n].index_select(0, head_idx)
            aligned[i]['mlp.fc2.weight'] = state['mlp.fc2.weight'].index_select(1, mlp)
            aligned[i]['attn.proj.weight'] = state['attn.proj.weight'].index_select(1, head_idx)
        _sym_use_cpu_sdpa(model)
        with torch.autocast(device_type='cuda', enabled=False), _sym_cuda_sdpa(data['gpu_execution']['sdpa'], args.query_tile):
            if not data['gpu_calibration']:
                data['gpu_calibration'] = _sym_cuda_calibration(model, records, refs, device, data)
                save('gpu_anchor_calibrated')
            _sym_cuda_grid(model, {'unaligned':native,'aligned':aligned}, records, refs, data, args, device, save)
        data['gpu_cpu_matched_candidates'] = _sym_cuda_pair_report(data)
        data['gpu_execution']['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
        data['gpu_execution']['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
        data['gate'] = _sym_evaluate_gate(data['variants'], data['anchor'], data['unit_tests'], POOL_INFO)
        data['gate']['candidate_device'] = str(device)
        data['gate']['cross_device_comparability'] = {'native_and_half': data['gpu_calibration']['pass'],
                                                      'matched_candidates': data['gpu_cpu_matched_candidates']['pass']}
        verdict = data['gate']['pass']
        status = 'INCONCLUSIVE' if verdict is None else ('PASS' if verdict else 'FAIL')
        save('complete', status)
    except Exception as exc:
        data['last_error'] = {'type': type(exc).__name__, 'message': str(exc), 'time_utc': _sym_utc()}
        save(data.get('phase','gpu_startup'),'ERROR')
        raise


def symbasis_main():
    parser = argparse.ArgumentParser(description='Stage-0A zero-training CPU SymBasis falsification.')
    parser.add_argument('--phase', choices=['anchor', 'invariance', 'all'], default='all',
                        help='Stop after the four historical anchors, after block equivalence, or run the full grid.')
    parser.add_argument('--threads', type=int, default=int(os.environ.get('OMP_NUM_THREADS', '32')),
                        help='PyTorch CPU threads for native forwards, assignment and Gram construction.')
    parser.add_argument('--skip-fp64', action='store_true', help='Skip the FP64 diagnostic if the FP32 gate fails.')
    parser.add_argument('--device', default='cuda', help='CUDA continuation on physical GPU1, normally CUDA_VISIBLE_DEVICES=1.')
    parser.add_argument('--batch-size', type=int, default=4, help='GPU candidate batch size; halves automatically on OOM.')
    parser.add_argument('--query-tile', type=int, default=128, help='GPU query tile for full-key FP32 math SDPA fallback.')
    parser.add_argument('--parallel-sockets', action='store_true', help='Evaluate the aligned shard in a separate, CPU-pinned process.')
    parser.add_argument('--second-cpus', default='32-63', help='Linux taskset CPU list for the optional second process.')
    parser.add_argument('--alignment-worker', choices=['aligned', 'unaligned'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.device.startswith('cuda') or args.phase != 'all' or args.parallel_sockets or args.alignment_worker:
        parser.error('Continuation uses --phase all --device cuda with the existing CPU gates and caches')
    if args.batch_size < 1 or args.query_tile < 1:
        parser.error('--batch-size and --query-tile must be positive')
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.parallel_sockets and (args.alignment_worker or args.phase != 'all'):
        parser.error('--parallel-sockets is for the primary --phase all run')
    Path(OUT).mkdir(parents=True, exist_ok=True)
    lockname = f'.symbasis_stage0.{args.alignment_worker}.lock' if args.alignment_worker else '.symbasis_stage0.lock'
    with (Path(OUT) / lockname).open('a') as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _sym_run_gpu(args)


if __name__ == '__main__':
    symbasis_main()
