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


"""Zero-update FocusLoop-3D v2 encoder, dense limit and CUDA measurements."""

import contextlib
import copy
import gc
import itertools
import math
import os
import statistics
import subprocess
import time
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.eva import apply_rot_embed_cat


_FOCUS_GRID = 20
_FOCUS_N = 8000
_FOCUS_K = 1024
_FOCUS_CORE = (4, 7, 10)
_FOCUS_OFFSETS = tuple(
    offset for offset in itertools.product((-1, 0, 1), repeat=3)
    if offset > (0, 0, 0)
)


def _focus_gather(x, index):
    return x.gather(1, index.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def _focus_scatter(x, index, values):
    return x.scatter(1, index.unsqueeze(-1).expand(-1, -1, x.shape[-1]), values)


def _focus_zscore(values):
    std, mean = torch.std_mean(values, dim=1, correction=0, keepdim=True)
    return (values - mean) / std.clamp_min(1e-6)


def saliency(pre, first):
    """Per-crop z scores. Each in-bounds neighbor pair is evaluated once."""
    pre = pre.detach().float()
    first = first.detach().float()
    update = torch.linalg.vector_norm(first - pre, dim=-1)
    update = update / (torch.linalg.vector_norm(pre, dim=-1) + 1e-6)
    side = _FOCUS_GRID
    grid = F.normalize(first, dim=-1, eps=1e-12).reshape(
        first.shape[0], side, side, side, first.shape[-1]
    )
    discontinuity = first.new_zeros((first.shape[0], side, side, side))
    for offset in _FOCUS_OFFSETS:
        a = tuple(slice(max(-d, 0), side - max(d, 0)) for d in offset)
        b = tuple(slice(max(d, 0), side - max(-d, 0)) for d in offset)
        distance = 1.0 - (grid[(slice(None), *a)] * grid[(slice(None), *b)]).sum(-1)
        pad_a = tuple(v for d in reversed(offset) for v in (max(-d, 0), max(d, 0)))
        pad_b = tuple(v for d in reversed(offset) for v in (max(d, 0), max(-d, 0)))
        discontinuity = torch.maximum(discontinuity, F.pad(distance, pad_a))
        discontinuity = torch.maximum(discontinuity, F.pad(distance, pad_b))
    return _focus_zscore(update) + _focus_zscore(discontinuity.flatten(1))


def focus_query_indices(scores):
    """Descending score, ties resolved by ascending original flat voxel-patch ID."""
    return scores.argsort(dim=1, descending=True, stable=True)[:, :_FOCUS_K]


class _FocusStep(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.norm1 = copy.deepcopy(block.norm1)
        self.norm2 = copy.deepcopy(block.norm2)
        for name in ("gamma_1", "gamma_2"):
            value = getattr(block, name)
            self.register_parameter(
                name, None if value is None else nn.Parameter(value.detach().clone())
            )
        self.gamma_vol = nn.Parameter(torch.ones(block.attn.num_heads))


class _FocusState(nn.Module):
    def __init__(self, model):
        super().__init__()
        core = model.eva.blocks
        width = core[_FOCUS_CORE[0]].attn.q_proj.in_features
        self.steps = nn.ModuleList([
            nn.ModuleList([_FocusStep(core[i]) for i in _FOCUS_CORE]) for _ in range(3)
        ])
        self.gate_alpha = nn.Parameter(torch.zeros(3, width))
        self.gate_weight = nn.Parameter(torch.zeros(3, width))
        self.gate_bias = nn.Parameter(torch.zeros(3, width))
        self.norm_eps = core[_FOCUS_CORE[0]].norm1.eps
        self.bridge_bg = nn.LayerNorm(width, eps=self.norm_eps)
        self.bridge_fg = nn.LayerNorm(width, eps=self.norm_eps)
        ids = torch.arange(_FOCUS_N)
        w, h, d = ids // 400, (ids // 20) % 20, ids % 20
        anchor = (w % 2 == 0) & (h % 2 == 0) & (d % 2 == 0)
        self.register_buffer("anchors", ids[anchor], persistent=False)
        self.register_buffer("nonanchors", ids[~anchor], persistent=False)
        self.register_buffer("cell", (w // 2 * 10 + h // 2) * 10 + d // 2, persistent=False)


def prepare_focus(model):
    if not hasattr(model, "_stage0_focus"):
        # The crop audit can initialize the state while inside inference_mode.
        with torch.inference_mode(False), torch.enable_grad():
            weight = model.eva.blocks[4].attn.q_proj.weight
            state = _FocusState(model).to(device=weight.device, dtype=weight.dtype)
            state.train(model.training)
            model.add_module("_stage0_focus", state)
    return model._stage0_focus


def _focus_layout(state, scores):
    batch = scores.shape[0]
    qid = focus_query_indices(scores)
    nonlocal_selected = focus_query_indices(scores.index_select(1, state.nonanchors))
    selected = state.nonanchors[nonlocal_selected]
    mid = torch.cat((state.anchors.expand(batch, -1), selected), dim=1)
    counts = mid.new_zeros((batch, state.anchors.numel())).scatter_add(
        1, state.cell[selected], torch.ones_like(selected)
    )
    # The anchor itself is never in 'selected'. Even a fully selected cube
    # retains multiplicity one at its anchor, giving exactly log(1)=0.
    multiplicity = torch.cat((8 - counts, torch.ones_like(selected)), dim=1)
    mem_positions = torch.arange(mid.shape[1], device=mid.device).expand_as(mid)
    inverse = mid.new_full((batch, _FOCUS_N), -1).scatter(1, mid, mem_positions)
    return qid, mid, inverse.gather(1, qid), multiplicity


def _focus_rope_rows(rope, ids):
    table = rope.reshape(-1, _FOCUS_N, rope.shape[-1]).expand(ids.shape[0], -1, -1)
    return _focus_gather(table, ids).unsqueeze(1)


def _focus_sdpa(q, k, v, bias, mode, scale, dropout_p):
    if mode == "augmented":
        head_dim = q.shape[-1]
        pad = (-(head_dim + 1)) % 8
        # Keep the original 1/sqrt(72) for all 80 channels. The extra dot
        # product then contributes bias exactly once, independent of padding.
        q = F.pad(torch.cat((q, torch.ones_like(q[..., :1])), -1), (0, pad))
        extra_k = (bias.transpose(-1, -2) / scale).to(k.dtype)
        k = F.pad(torch.cat((k, extra_k), -1), (0, pad))
        v = F.pad(v, (0, 1 + pad))
        result = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, scale=scale)
        return result[..., :head_dim]
    if mode != "bias":
        raise ValueError(f"Unknown focused attention mode {mode!r}")
    mask = None if bias is None else bias.to(q.dtype)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=dropout_p, scale=scale
    )


def _focus_attention_rows(attn, x_q, x_m, rope_q, rope_m, attn_bias, mode):
    batch, nq, width = x_q.shape
    nm = x_m.shape[1]
    heads = attn.num_heads
    q = attn.q_proj(x_q).reshape(batch, nq, heads, -1).transpose(1, 2)
    k = attn.k_proj(x_m).reshape(batch, nm, heads, -1).transpose(1, 2)
    v = attn.v_proj(x_m).reshape(batch, nm, heads, -1).transpose(1, 2)
    q, k = attn.q_norm(q), attn.k_norm(k)
    half = getattr(attn, "rotate_half", False)
    q = apply_rot_embed_cat(q, rope_q, half=half).type_as(v)
    k = apply_rot_embed_cat(k, rope_m, half=half).type_as(v)
    y = _focus_sdpa(q, k, v, attn_bias, mode, attn.scale,
                    attn.attn_drop.p if attn.training else 0.0)
    y = y.transpose(1, 2).reshape(batch, nq, width)
    return attn.proj_drop(attn.proj(attn.norm(y)))


def forward_focused(attn, x_q, x_m, idx_q, idx_m, attn_bias, *, rope, mode="bias"):
    """Functional EVA attention extension with original Primus flat grid indices."""
    return _focus_attention_rows(attn, x_q, x_m, _focus_rope_rows(rope, idx_q),
                                 _focus_rope_rows(rope, idx_m), attn_bias, mode)


def _focus_block(block, step, q, mem, rope_q, rope_m, bias, mode):
    y = _focus_attention_rows(
        block.attn, step.norm1(q), step.norm1(mem), rope_q, rope_m, bias, mode
    )
    if step.gamma_1 is not None:
        y = step.gamma_1 * y
    q = q + block.drop_path1(y)
    y = block.mlp(step.norm2(q))
    if step.gamma_2 is not None:
        y = step.gamma_2 * y
    return q + block.drop_path2(y)


def focus_first_pass(model, x, rope):
    blocks = model.eva.blocks
    for i in (0, 1):
        x = blocks[i](x, rope=rope)
    pre = x
    for i in _FOCUS_CORE:
        x = blocks[i](x, rope=rope)
    return pre, x


def focus_finish(model, first, rope, scores, mode="bias"):
    state = prepare_focus(model)
    qid, mid, q_in_mem, multiplicity = _focus_layout(state, scores)
    rope_q, rope_m = _focus_rope_rows(rope, qid), _focus_rope_rows(rope, mid)
    q, mem = _focus_gather(first, qid), _focus_gather(first, mid)
    log_volume = multiplicity.float().log()[:, None, None, :]
    for r in range(3):
        previous = q
        for m, i in enumerate(_FOCUS_CORE):
            step = state.steps[r][m]
            bias = step.gamma_vol.float()[None, :, None, None] * log_volume
            q = _focus_block(model.eva.blocks[i], step, q, mem, rope_q, rope_m, bias, mode)
            if m < len(_FOCUS_CORE) - 1:
                mem = _focus_scatter(mem, q_in_mem, q)
        norm_q = F.layer_norm(previous, (previous.shape[-1],), eps=state.norm_eps)
        gate = state.gate_alpha[r].tanh() * (
            state.gate_weight[r] * norm_q + state.gate_bias[r]
        ).sigmoid()
        q = previous + gate * (q - previous)
        if r < 2:
            mem = _focus_scatter(mem, q_in_mem, q)
    x = _focus_scatter(state.bridge_bg(first), qid, state.bridge_fg(q))
    for i in (14, 15):
        x = model.eva.blocks[i](x, rope=rope)
    return model.eva.norm(x)


def focus_tokens(model, x, rope, mode="bias"):
    pre, first = focus_first_pass(model, x, rope)
    return focus_finish(model, first, rope, saliency(pre, first), mode)


def dense_tokens(model, x, rope):
    for block in model.eva.blocks:
        x = block(x, rope=rope)
    return model.eva.norm(x)


def _focus_ct_tokens(model, ct):
    patches = model.down_projection(ct).flatten(2).transpose(1, 2).contiguous()
    x, rope, _ = model.eva._pos_embed(patches)
    return x, rope


def _focus_logits(model, x):
    x = model.eva.norm(x).transpose(1, 2).reshape(x.shape[0], -1, 20, 20, 20)
    return model.up_projection(x)


def _focus_relative(a, b):
    reference = torch.linalg.vector_norm(b, dtype=torch.float64)
    error = torch.linalg.vector_norm(a - b, dtype=torch.float64)
    return error / reference.clamp_min(1e-30)


def _focus_geometry_test(state, device, generator):
    # Guaranteed fully selected and untouched cubes plus independent random ties.
    scores = torch.stack((-state.cell.float(), torch.randint(
        0, 20, (_FOCUS_N,), device=device, generator=generator
    ).float()))
    qid, mid, reverse, weights = _focus_layout(state, scores)
    totals = torch.zeros(2, 1000, device=device, dtype=torch.long).scatter_add(
        1, state.cell[mid], weights
    )
    report = {
        "unique_query": [row.unique().numel() for row in qid],
        "unique_keys": [row.unique().numel() for row in mid],
        "weight_sum": weights.sum(1).tolist(),
        "min_anchor_weight": int(weights[:, :1000].min()),
        "max_anchor_weight": int(weights[:, :1000].max()),
        "fully_selected_cells": (weights[:, :1000] == 1).sum(1).tolist(),
        "unselected_cells": (weights[:, :1000] == 8).sum(1).tolist(),
        "query_to_key_exact": bool((mid.gather(1, reverse) == qid).all()),
        "every_cell_has_weight_eight": bool((totals == 8).all()),
    }
    report["passed"] = (
        report["unique_query"] == [1024, 1024] and report["unique_keys"] == [2024, 2024]
        and report["weight_sum"] == [8000, 8000] and report["min_anchor_weight"] == 1
        and report["max_anchor_weight"] == 8 and report["query_to_key_exact"]
        and report["every_cell_has_weight_eight"]
    )
    heads, dim = 12, 72
    q = torch.randn(1, heads, 1024, dim, device=device, generator=generator)
    k = torch.randn(1, heads, 2024, dim, device=device, generator=generator)
    v = torch.randn(k.shape, device=device, generator=generator)
    gamma = torch.linspace(0.4, 1.6, heads, device=device).view(1, heads, 1, 1)
    bias = gamma * weights[0].float().log().view(1, 1, 1, -1)
    scale = dim ** -0.5
    explicit = _focus_sdpa(q, k, v, bias, "bias", scale, 0.0)
    augmented = _focus_sdpa(q, k, v, bias, "augmented", scale, 0.0)
    relative = float(_focus_relative(augmented, explicit))
    report["sparse_bias_vs_augmented_fp32_relative_l2"] = relative if math.isfinite(relative) else None
    max_abs = float((augmented - explicit).abs().max())
    report["sparse_bias_vs_augmented_fp32_max_abs"] = max_abs if math.isfinite(max_abs) else None
    report["passed"] = report["passed"] and math.isfinite(relative) and relative < 1e-6
    return report


@contextlib.contextmanager
def _focus_tiled_math(tile):
    """For low free memory: native SDPA on Q tiles, with exact all-key softmax."""
    if tile is None:
        yield
        return
    from torch.utils.checkpoint import checkpoint
    native = F.scaled_dot_product_attention

    def tiled(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None,
              enable_gqa=False):
        if is_causal or dropout_p or enable_gqa:
            raise ValueError("Dense-limit tiling expects noncausal eval multihead attention")
        parts = []
        for begin in range(0, q.shape[-2], tile):
            mask = attn_mask
            if mask is not None and mask.shape[-2] > 1:
                mask = mask[..., begin:begin + tile, :]

            def dot(a, b, c, local_mask=mask):
                return native(a, b, c, attn_mask=local_mask, dropout_p=0.0, scale=scale)

            query = q[..., begin:begin + tile, :]
            if torch.is_grad_enabled():
                parts.append(checkpoint(dot, query, k, v, use_reentrant=False,
                                        preserve_rng_state=False))
            else:
                parts.append(dot(query, k, v))
        return torch.cat(parts, dim=-2)

    with mock.patch.object(F, "scaled_dot_product_attention", tiled):
        yield


def _focus_dense_trials(model, device, tile):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    generator = torch.Generator(device=device).manual_seed(1729)
    block = model.eva.blocks[4]
    with torch.no_grad():
        ct = torch.randn(1, 1, 160, 160, 160, device=device, generator=generator)
        x0, rope = _focus_ct_tokens(model, ct)
        del ct
    params = dict(block.named_parameters())
    native_flags = [p.requires_grad for p in params.values()]
    for p in params.values():
        p.requires_grad_(True)
    try:
        ids = torch.arange(_FOCUS_N, device=device).unsqueeze(0)
        orders = {
            "ordered": (ids, ids),
            "independently_shuffled_q_and_kv": (
                torch.randperm(_FOCUS_N, device=device, generator=generator).unsqueeze(0),
                torch.randperm(_FOCUS_N, device=device, generator=generator).unsqueeze(0),
            ),
        }
        with sdpa_kernel(SDPBackend.MATH):
            with torch.no_grad():
                geometry = _focus_geometry_test(prepare_focus(model), device, generator)
            with _focus_tiled_math(tile):
                x = x0.detach().requires_grad_(True)
                reference = _focus_logits(model, block(x, rope=rope))
                cotangent = torch.randn(reference.shape, device=device, generator=generator)
                cotangent.mul_(1.0 / math.sqrt(cotangent.numel()))
                ref_grad = torch.autograd.grad(reference, (x, *params.values()), cotangent)
                reference = reference.detach()
                rows = {}
                for name, (qid, mid) in orders.items():
                    x = x0.detach().requires_grad_(True)
                    # An explicit zero broadcast bias exercises the same masked entry
                    # used in the production sparse path with original RoPE rows.
                    zero = x.new_zeros((1, block.attn.num_heads, 1, _FOCUS_N))
                    y = _focus_block(
                        block, block, _focus_gather(x, qid), _focus_gather(x, mid),
                        _focus_rope_rows(rope, qid), _focus_rope_rows(rope, mid), zero, "bias"
                    )
                    logits = _focus_logits(model, _focus_scatter(torch.zeros_like(x), qid, y))
                    grads = torch.autograd.grad(logits, (x, *params.values()), cotangent)
                    metrics = torch.stack([_focus_relative(logits.detach(), reference)] + [
                        _focus_relative(g, ref) for g, ref in zip(grads, ref_grad)
                    ]).tolist()
                    finite = all(math.isfinite(t) for t in metrics)
                    safe_metrics = [value if math.isfinite(value) else None for value in metrics]
                    dweights = dict(zip(params, safe_metrics[2:]))
                    rows[name] = {
                        "logits_relative_l2": safe_metrics[0], "dx_relative_l2": safe_metrics[1],
                        "dW_max_relative_l2": max(metrics[2:]) if finite else None,
                        "dW_relative_l2_by_parameter": dweights,
                        "passed": finite and metrics[0] < 1e-6 and max(metrics[1:]) < 1e-5,
                    }
                    del grads, logits, x, y
    finally:
        for p, flag in zip(params.values(), native_flags):
            p.requires_grad_(flag)
    return {
        "passed": geometry["passed"] and all(r["passed"] for r in rows.values()),
        "device": str(device), "dtype": "float32", "seed": 1729, "native_block": 4,
        "K": 8000, "M": 8000, "backend": "PyTorch native MATH SDPA",
        "query_tile_size": tile, "checkpoint_attention_tiles": tile is not None,
        "reference": "native EvaBlock, native final LayerNorm and frozen identical up_projection",
        "cotangent": "one fixed isotropic Gaussian tensor shared by both orderings",
        "logits_shape": list(reference.shape), "block_parameters_compared": len(params),
        "geometry_and_nonzero_bias": geometry, "cases": rows,
    }


def dense_limit_test(model, device):
    device = torch.device(device)
    model = model.to(device=device, dtype=torch.float32)
    was_training = model.training
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    tile = None
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if free < 24 * 1024 ** 3:
            tile = 256
    start = time.perf_counter()
    try:
        model.eval()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device.type, enabled=False):
            retry = False
            try:
                result = _focus_dense_trials(model, device, tile)
            except torch.OutOfMemoryError:
                if device.type != "cuda" or tile is not None:
                    raise
                retry = True
            if retry:
                gc.collect()
                torch.cuda.empty_cache()
                result = _focus_dense_trials(model, device, 256)
            result["retried_after_cuda_oom"] = retry
        result["elapsed_s"] = time.perf_counter() - start
        return result
    finally:
        model.train(was_training)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32


class _FocusBenchEncoder(nn.Module):
    def __init__(self, model, path):
        super().__init__()
        self.model = model
        self.path = path

    def forward(self, ct):
        x, rope = _focus_ct_tokens(self.model, ct)
        if self.path == "dense":
            return dense_tokens(self.model, x, rope)
        return focus_tokens(self.model, x, rope, self.path)


def _focus_smi():
    result = {"unix_time": time.time(), "our_pid": os.getpid()}
    queries = {
        "gpus": "gpu=timestamp,index,uuid,name,utilization.gpu,utilization.memory,"
                "memory.used,memory.total,temperature.gpu,pstate",
        "processes": "compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
    }
    for name, fields in queries.items():
        try:
            reply = subprocess.run(["nvidia-smi", "--query-" + fields, "--format=csv"],
                                   capture_output=True, text=True, timeout=8, check=False)
            result[name] = reply.stdout.strip().splitlines()
            if reply.returncode:
                result[name + "_error"] = reply.stderr.strip()
        except (OSError, subprocess.SubprocessError) as error:
            result[name + "_error"] = str(error)
    return result


def _focus_counters():
    from torch._dynamo.utils import counters
    return {key: {str(k): int(v) for k, v in counters.get(key, {}).items()
                  if isinstance(v, int)}
            for key in ("graph_break", "stats", "inductor", "aot_autograd")}


def _focus_counter_change(before, after):
    return {group: {k: val - before[group].get(k, 0) for k, val in values.items()
                    if val != before[group].get(k, 0)}
            for group, values in after.items()}


def _focus_kernel_family(name):
    name = name.lower()
    if "cudnn" in name and ("attention" in name or "fmha" in name):
        return "cuDNN attention"
    if "flash" in name and ("attention" in name or "flash_fwd" in name or "flash_bwd" in name):
        return "FlashAttention"
    if "efficient_attention" in name or "fmha_cutlass" in name:
        return "memory-efficient attention"
    if "attention_math" in name:
        return "math SDPA"
    if "fused_attention_overrideable" in name:
        return "fused attention overrideable"
    return None


def _focus_profile_run(run, device):
    from torch.profiler import ProfilerActivity, profile
    errors = []
    for activities in ([ProfilerActivity.CPU, ProfilerActivity.CUDA], [ProfilerActivity.CPU]):
        try:
            with profile(activities=activities, record_shapes=True) as prof:
                run()
                torch.cuda.synchronize(device)
            records = {}
            for event in prof.events():
                name = event.name
                low = name.lower()
                shapes = [list(s) for s in (event.input_shapes or [])
                          if isinstance(s, (list, tuple)) and s and all(isinstance(i, int) for i in s)]
                family = _focus_kernel_family(name)
                # Full attention weights expose [B*H,Q,K] or [B,H,Q,K] on
                # decomposed math paths. QK^T and AV both count as evidence.
                materialized = {n for n, m in ((8000, 8000), (1024, 2024))
                                if any(len(s) >= 2 and s[-2:] == [n, m] for s in shapes)}
                materialized_op = materialized and any(
                    token in low for token in ("bmm", "softmax", "attention_math")
                )
                attention_op = family or any(t in low for t in (
                    "scaled_dot_product", "fmha", "flash_fwd", "flash_bwd"
                ))
                if not attention_op and not materialized_op:
                    continue
                if materialized_op and not family:
                    family = "math SDPA (materialized attention matrix)"
                lengths = {s[-2] for s in shapes if len(s) == 4 and s[-2] in (1024, 8000)}
                lengths.update(materialized)
                key = (name, str(event.device_type), tuple(tuple(s) for s in shapes))
                if key not in records:
                    records[key] = {
                        "operation": name, "device_type": str(event.device_type), "count": 0,
                        "family": family, "query_lengths": sorted(lengths), "input_shapes": shapes,
                    }
                records[key]["count"] += 1
            return {"activities": [str(a) for a in activities], "events": list(records.values()),
                    "errors": errors}
        except Exception as error:
            errors.append(f"{type(error).__name__}: {error}")
            gc.collect()
            torch.cuda.empty_cache()
    return {"activities": [], "events": [], "errors": errors}


def _focus_profile_families(report, length=None):
    return sorted({event["family"] for event in report["events"]
                   if event["family"] and (length is None or length in event["query_lengths"])})


def _focus_probe_backend(model, ct, path, dtype, training, device):
    """Isolate compiled production SDPA on actual projected tensors if shapes are opaque."""
    block = model.eva.blocks[4]
    state = prepare_focus(model)
    batch = ct.shape[0]
    with torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        x, rope = _focus_ct_tokens(model, ct)
        if path == "dense":
            idx = torch.arange(_FOCUS_N, device=device).expand(batch, -1)
            qid, mid, bias = idx, idx, None
        else:
            scores = x[..., 0].float()
            qid, mid, _, multiple = _focus_layout(state, scores)
            bias = state.steps[0][0].gamma_vol.float()[None, :, None, None] * (
                multiple.float().log()[:, None, None, :]
            )
        h = block.attn.num_heads
        xq = block.norm1(_focus_gather(x, qid))
        xm = block.norm1(_focus_gather(x, mid))
        q = block.attn.q_proj(xq).reshape(batch, qid.shape[1], h, -1).transpose(1, 2)
        k = block.attn.k_proj(xm).reshape(batch, mid.shape[1], h, -1).transpose(1, 2)
        v = block.attn.v_proj(xm).reshape(batch, mid.shape[1], h, -1).transpose(1, 2)
        half = getattr(block.attn, "rotate_half", False)
        q = apply_rot_embed_cat(block.attn.q_norm(q), _focus_rope_rows(rope, qid), half=half).type_as(v)
        k = apply_rot_embed_cat(block.attn.k_norm(k), _focus_rope_rows(rope, mid), half=half).type_as(v)
    q, k, v = [t.detach().requires_grad_(training) for t in (q, k, v)]
    if bias is not None:
        bias = bias.detach().requires_grad_(training)
    mode = "bias" if path == "dense" else path
    dropout = block.attn.attn_drop.p if training else 0.0
    compiled = torch.compile(_focus_sdpa, backend="inductor", dynamic=False, fullgraph=True)

    def run():
        for t in (q, k, v, bias):
            if t is not None:
                t.grad = None
        with torch.inference_mode(not training), torch.set_grad_enabled(training):
            with torch.autocast("cuda", dtype=dtype):
                output = compiled(q, k, v, bias, mode, block.attn.scale, dropout)
            if training:
                output[..., 0].float().mean().backward()

    run()
    torch.cuda.synchronize(device)
    result = _focus_profile_run(run, device)
    result["scope"] = "separately fullgraph-compiled same SDPA on projected stem token tensors"
    result["qkv_shapes"] = [list(t.shape) for t in (q, k, v)]
    result["qkv_strides"] = [list(t.stride()) for t in (q, k, v)]
    return result


def _focus_peak(device):
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def _focus_measure(model, ct, path, dtype, training, device, dense_compiled=None):
    repetitions = 3 if training else 5
    row = {
        "path": path, "dtype": str(dtype).split(".")[-1], "batch": ct.shape[0],
        "phase": "forward_backward" if training else "inference", "status": "running",
        "model_training": training, "optimizer_updates": 0, "repetitions": repetitions,
        "warmup_after_first_call": 1,
    }
    compiled = None
    before = _focus_counters()
    start = time.perf_counter()

    def clear():
        model.zero_grad(set_to_none=True)
        ct.grad = None

    def run(fn):
        with torch.inference_mode(not training), torch.set_grad_enabled(training):
            with torch.autocast("cuda", dtype=dtype):
                out = fn(ct)
            if training:
                out[..., 0].float().mean().backward()

    def timed(fn):
        clear()
        torch.cuda.synchronize(device)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        wall = time.perf_counter()
        e0.record()
        run(fn)
        e1.record()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - wall) * 1000.0, e0.elapsed_time(e1)

    try:
        model.train(training)
        ct.requires_grad_(training)
        clear()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline_mem = {"allocated_bytes": torch.cuda.memory_allocated(device),
                        "reserved_bytes": torch.cuda.memory_reserved(device)}
        construct = time.perf_counter()
        compiled = torch.compile(_FocusBenchEncoder(model, path), backend="inductor",
                                 fullgraph=True, dynamic=False)
        row["compile_wrapper_s"] = time.perf_counter() - construct
        cold_ms, cold_event = timed(compiled)
        row["first_execution_wall_s"] = cold_ms / 1000
        row["cold_wrapper_plus_first_execution_s"] = row["compile_wrapper_s"] + cold_ms / 1000
        row["first_gpu_event_ms"] = cold_event
        row["cold_memory"] = {**baseline_mem, **_focus_peak(device)}
        timed(compiled)
        clear()
        row["smi_before_steady"] = _focus_smi()
        torch.cuda.reset_peak_memory_stats(device)
        row["baseline_steady_allocated_bytes"] = torch.cuda.memory_allocated(device)
        row["baseline_steady_reserved_bytes"] = torch.cuda.memory_reserved(device)
        samples = [timed(compiled) for _ in range(repetitions)]
        row.update(_focus_peak(device))
        row["steady_wall_ms"] = [s[0] for s in samples]
        row["steady_cuda_event_ms"] = [s[1] for s in samples]
        row["median_wall_ms"] = statistics.median(row["steady_wall_ms"])
        row["median_cuda_event_ms"] = statistics.median(row["steady_cuda_event_ms"])
        row["smi_after_steady"] = _focus_smi()
        if training:
            row["parameters_with_grad"] = sum(p.grad is not None for p in model.parameters())
            row["input_grad_finite"] = bool(torch.isfinite(ct.grad).all())
        if dense_compiled is not None and not training:
            paired_dense, paired_focus = [], []
            row["smi_before_paired"] = _focus_smi()
            for rep in range(repetitions):
                pair = ((dense_compiled, paired_dense), (compiled, paired_focus))
                for fn, values in (pair if rep % 2 == 0 else reversed(pair)):
                    values.append(timed(fn)[0])
            row["paired_dense_wall_ms"] = paired_dense
            row["paired_focus_wall_ms"] = paired_focus
            row["paired_speedup"] = statistics.median(paired_dense) / statistics.median(paired_focus)
            row["smi_after_paired"] = _focus_smi()
        counts = _focus_counter_change(before, _focus_counters())
        row["dynamo_counter_delta"] = counts
        row["graph_breaks"] = sum(counts["graph_break"].values())
        clear()
        row["encoder_profiler"] = _focus_profile_run(lambda: (clear(), run(compiled)), device)
        length = 8000 if path == "dense" else 1024
        families = _focus_profile_families(row["encoder_profiler"], length)
        row["backend_attribution"] = "whole encoder profiler with query length"
        if not families and path == "dense":
            families = _focus_profile_families(row["encoder_profiler"])
            row["backend_attribution"] = "whole dense encoder profiler"
        if not families:
            clear()
            try:
                row["single_sdpa_profiler"] = _focus_probe_backend(
                    model, ct, path, dtype, training, device
                )
                families = _focus_profile_families(row["single_sdpa_profiler"])
                row["backend_attribution"] = "isolated compiled operator; whole-encoder shapes opaque"
            except Exception as error:
                row["single_sdpa_error"] = f"{type(error).__name__}: {error}"
        row["observed_sdpa_backends"] = families
        row["status"] = "measured"
    except Exception as error:
        row["status"] = "error"
        row["error"] = f"{type(error).__name__}: {error}"
        row["dynamo_counter_delta"] = _focus_counter_change(before, _focus_counters())
        row["graph_breaks"] = sum(row["dynamo_counter_delta"]["graph_break"].values())
        compiled = None
    finally:
        clear()
        row["case_elapsed_s"] = time.perf_counter() - start
        gc.collect()
        torch.cuda.empty_cache()
    return row, compiled


def _focus_summarize_rows(result):
    rows = result["rows"]
    baselines = {(r["dtype"], r["phase"]): r["median_wall_ms"] for r in rows
                 if r["path"] == "dense" and r["status"] == "measured"}
    for row in rows:
        baseline = baselines.get((row["dtype"], row["phase"]))
        if baseline is not None and row["status"] == "measured":
            row["standalone_speedup_vs_dense"] = baseline / row["median_wall_ms"]
    eligible = [r for r in rows if r["phase"] == "inference" and r["path"] != "dense"
                and r["status"] == "measured" and r.get("paired_speedup") is not None
                and r.get("graph_breaks") == 0 and r.get("observed_sdpa_backends")]
    by_precision = {}
    measured_forward = {(r["dtype"], r["path"]): r for r in rows if r["phase"] == "inference"}
    fused_families = {"FlashAttention", "cuDNN attention", "memory-efficient attention",
                      "fused attention overrideable"}
    for dtype in ("float16", "bfloat16"):
        explicit = measured_forward.get((dtype, "bias"))
        augmented = measured_forward.get((dtype, "augmented"))
        ratios = {path: r.get("paired_speedup") if r else None
                  for path, r in (("bias", explicit), ("augmented", augmented))}
        explicit_fused = explicit and fused_families.intersection(
            explicit.get("observed_sdpa_backends", ())
        )
        selected = explicit if explicit_fused else augmented if explicit is not None else None
        valid = selected is not None and any(selected is r for r in eligible)
        by_precision[dtype] = {
            "all_paired_speedups": ratios, "selected_path": selected["path"] if selected else None,
            "reason": "explicit bias hit a fused backend" if explicit_fused
                      else "augmented fallback because explicit bias has no confirmed fused backend",
            "selected_backends": selected.get("observed_sdpa_backends") if selected else None,
            "selected_paired_speedup": selected.get("paired_speedup") if valid else None,
            "passed": selected["paired_speedup"] >= 1.35 if valid else None,
        }
    result["single_crop_by_dtype"] = by_precision
    selected_ratios = [record["selected_paired_speedup"] for record in by_precision.values()]
    result["speedup"] = min(selected_ratios) if all(ratio is not None for ratio in selected_ratios) else None
    result["passed"] = (result["speedup"] >= 1.35) if result["speedup"] is not None else None
    result["expected_rows"] = 12
    measured = [r for r in rows if r["status"] == "measured"]
    result["measured_rows"] = len(measured)
    expected = set(itertools.product(("float16", "bfloat16"), ("inference", "forward_backward"),
                                     ("dense", "bias", "augmented")))
    measured_cases = {(r["dtype"], r["phase"], r["path"]) for r in measured}
    result["complete_matrix"] = measured_cases == expected
    result["coverage_complete"] = result["complete_matrix"]
    result["zero_graph_breaks"] = (
        False if any(r.get("graph_breaks", 0) > 0 for r in rows)
        else True if result["coverage_complete"] else None
    )
    result["all_backends_identified"] = (
        all(bool(r.get("observed_sdpa_backends")) for r in measured)
        if result["coverage_complete"] else None
    )
    result["speed_gate_passed"] = result["passed"]
    if eligible:
        best = max(eligible, key=lambda r: r["paired_speedup"])
        result["fastest_observed"] = {"dtype": best["dtype"], "path": best["path"],
                                      "paired_speedup": best["paired_speedup"],
                                      "observed_sdpa_backends": best["observed_sdpa_backends"]}


def benchmark(model, device, on_result=None):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"passed": None, "speedup": None, "speed_gate_passed": None,
                "complete_matrix": False, "coverage_complete": False, "expected_rows": 12,
                "measured_rows": 0, "zero_graph_breaks": None, "all_backends_identified": None, "rows": [],
                "error": "A CUDA device is required for the compiled GPU benchmark."}
    start = time.perf_counter()
    was_training = model.training
    model.to(device=device, dtype=torch.float32)
    prepare_focus(model)
    original_flags = [p.requires_grad for p in model.parameters()]
    prop = torch.cuda.get_device_properties(device)
    result = {
        "passed": None, "speedup": None, "complete_matrix": False, "rows": [],
        "device": str(device), "gpu": prop.name, "compute_capability": [prop.major, prop.minor],
        "gpu_total_bytes": prop.total_memory, "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "device_uuid": str(getattr(prop, "uuid", "")), "initial_smi": _focus_smi(),
        "compiler": "torch.compile(backend='inductor', dynamic=False, fullgraph=True)",
        "compile_cache": "Existing local Inductor cache retained; actual first calls timed",
        "encoder_endpoints": "160^3 single-channel input through patch projection, positions, final EVA norm",
        "candidate_config": {"dense_blocks": [0, 1, 4, 7, 10, 14, 15],
                             "sparse_blocks": [4, 7, 10] * 3, "K": 1024, "M": 2024,
                             "head_dim": 72, "augmented_dim": 80, "gamma_vol_init": 1.0,
                             "gate_alpha_init": 0.0, "bridge": "two affine LayerNorms"},
        "comparison": "Paired single-crop wall-clock medians with alternating order and synchronized CUDA",
        "selection_rule": "Use explicit bias per dtype when fused, otherwise augmented; require "
                          "both FP16 and BF16 selected paths to reach the speed threshold.",
        "threshold": 1.35, "optimizer_updates": 0,
    }
    limit_key = "recompile_limit" if hasattr(torch._dynamo.config, "recompile_limit") else "cache_size_limit"
    try:
        for p in model.parameters():
            p.requires_grad_(True)
        with torch.cuda.device(device), torch.inference_mode(False), torch._dynamo.config.patch(
            **{limit_key: max(32, getattr(torch._dynamo.config, limit_key))}
        ):
            for training in (False, True):
                for dtype in (torch.float16, torch.bfloat16):
                    batch = 2 if training else 1
                    gen = torch.Generator(device=device).manual_seed(1729)
                    ct = torch.randn(batch, 1, 160, 160, 160, device=device, generator=gen)
                    dense_compiled = None
                    for path in ("dense", "bias", "augmented"):
                        row, compiled = _focus_measure(
                            model, ct, path, dtype, training, device, dense_compiled
                        )
                        if path == "dense":
                            dense_compiled = compiled
                        result["rows"].append(row)
                        _focus_summarize_rows(result)
                        result["elapsed_s"] = time.perf_counter() - start
                        if on_result is not None:
                            on_result(result)
                        print(f"focus benchmark {row['dtype']} b{batch} {path}: "
                              f"{row['status']} median_ms={row.get('median_wall_ms')} "
                              f"backends={row.get('observed_sdpa_backends')}", flush=True)
                        del compiled
                    del dense_compiled, ct
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        for p, flag in zip(model.parameters(), original_flags):
            p.requires_grad_(flag)
    result["final_smi"] = _focus_smi()
    result["elapsed_s"] = time.perf_counter() - start
    return result


# Stage-0B crop audit and resumable entry point. This section follows the kernel code.
import argparse
import base64
import contextlib
import datetime as dt
import fcntl
import gc
import hashlib
import inspect
import json
import os
import platform
import socket
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import torch


_AUDIT_RESULT = 'focusloop_stage0.json'
_AUDIT_N = 40
_AUDIT_K = 1024
_AUDIT_SEED = 20261208
_AUDIT_STRATA = ('tumor', 'tumor_boundary', 'small_tumor', 'cyst')
_AUDIT_METHODS = ('saliency', 'random', 'uniform', 'oracle')
_AUDIT_POOLS = ('attention', 'mean_projector')
_AUDIT_MAX_BATCH = 4
_AUDIT_ORIGINAL_PROGRAM = '6f8c22a12c9c32a6f957251b88723a2261b7633b3ba2919fd304c2a821f733b2'
_AUDIT_ORIGINAL_KERNEL_PREFIX = '6e44a292f02e463e29bcfa9a326fe902b4145278290d7c82acd4a22b5fc1eeb6'


def _audit_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def _audit_hash(value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def _audit_ratio(num, den):
    return num / den if den else None


def _audit_finite(value):
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _audit_uniform():
    # An even-coordinate anchor in every 2^3 cell gives 1,000 distinct sites.
    # Place the remaining 24 at odd cell corners across 2 x 3 x 4 equal subregions.
    grid = np.arange(8000).reshape(20, 20, 20)
    extra_axes = [2 * ((2 * np.arange(n) + 1) * 10 // (2 * n)) + 1 for n in (2, 3, 4)]
    return np.concatenate((grid[::2, ::2, ::2].ravel(), grid[np.ix_(*extra_axes)].ravel()))


def _audit_case_seed(record):
    identity = [_AUDIT_SEED, str(record['case']), [int(v) for v in record['start']]]
    return int(_audit_hash(identity)[:8], 16)


def _audit_mask(indices):
    ids = np.asarray(indices).reshape(-1)
    if ids.dtype.kind not in 'iu' or ids.size != _AUDIT_K or np.unique(ids).size != _AUDIT_K:
        raise ValueError('A selector must return 1,024 unique integer token indices')
    if int(ids.min()) < 0 or int(ids.max()) >= 8000:
        raise ValueError('Token index outside original 20^3 grid')
    mask = np.zeros(8000, dtype=np.bool_)
    mask[ids] = True
    return mask


def _audit_pack(mask):
    return base64.b64encode(np.packbits(mask, bitorder='little').tobytes()).decode('ascii')


def _audit_voxel_counts(mask):
    mask = np.asarray(mask)
    if mask.shape != (160, 160, 160) or mask.dtype.kind != 'b':
        raise ValueError(f'Expected 160^3 boolean voxel mask, got {mask.shape} {mask.dtype}')
    # Input axes follow the patch stem. The last grid axis is contiguous in EVA.
    return mask.reshape(20, 8, 20, 8, 20, 8).sum(axis=(1, 3, 5), dtype=np.int32).ravel()


def _audit_faces(mask):
    return [f'axis{axis}{side}' for axis in range(3)
            for index, side in ((0, '-'), (-1, '+')) if np.take(mask, index, axis=axis).any()]


def _audit_crop_placement(record, labels, contacts):
    start = np.asarray(record['start'], dtype=np.int64)
    full = np.asarray(record['volume_shape'], dtype=np.int64)
    center = np.asarray(record['selected_lesion_voxel'], dtype=np.int64)
    intended = center - 80
    offset = center - start
    if not np.array_equal(start, np.clip(intended, 0, full - 160)) or labels[tuple(offset)] != 2:
        raise ValueError(f"Crop origin or selected intratumoral voxel changed for {record['case']}")
    edge = [f'axis{axis}{side}' for axis in range(3)
            for side, hit in (('-', start[axis] == 0), ('+', start[axis] + 160 == full[axis])) if hit]
    return {'center_shift_by_clipping_voxels': (start - intended).tolist(), 'full_volume_faces': edge,
            'interior_face_contact': {k: [f for f in faces if f not in edge] for k, faces in contacts.items()}}


def _audit_measure_masks(record, labels, selected, full_masks):
    if labels.shape != (160, 160, 160):
        raise ValueError(f'Unexpected crop label shape {labels.shape}')
    tumor = labels == 2
    cyst = labels == 3
    if not (tumor.any() or cyst.any()):
        raise ValueError(f"Selected crop for {record['case']} has no tumor or cyst voxels")
    seed = _audit_case_seed(record)
    random_ids = np.random.Generator(np.random.PCG64(seed)).choice(8000, _AUDIT_K, replace=False)
    selectors = {'saliency': _audit_mask(selected), 'random': _audit_mask(random_ids),
                 'uniform': _audit_mask(_audit_uniform())}
    strata_masks = {'tumor': tumor, 'cyst': cyst,
                    'tumor_boundary': full_masks['tumor_boundary'],
                    'small_tumor': full_masks['small_tumor'] if record['diameter_cm'] is not None else None}
    strata = {}
    packed_oracles = {}
    for name in _AUDIT_STRATA:
        mask = strata_masks[name]
        if mask is None:
            strata[name] = {'target_voxels': None, 'positive_tokens': None, 'methods': {}}
            packed_oracles[name] = None
            continue
        if name in ('tumor_boundary', 'small_tumor') and np.any(np.logical_and(mask, ~tumor)):
            raise ValueError(f'Full-volume stratum {name} extends outside the original tumor label')
        counts = _audit_voxel_counts(mask)
        # Each 8^3 patch is disjoint. Sorting integer voxel counts attains the exact
        # best coverage for this stratum and budget; index order breaks tied counts.
        oracle = _audit_mask(np.argsort(-counts, kind='stable')[:_AUDIT_K])
        total = int(counts.sum(dtype=np.int64))
        methods = {}
        for method, token_mask in {**selectors, 'oracle': oracle}.items():
            captured = int(counts[token_mask].sum(dtype=np.int64))
            methods[method] = {'captured_voxels': captured, 'recall': _audit_ratio(captured, total)}
        packed_oracles[name] = _audit_pack(oracle)
        strata[name] = {'target_voxels': total, 'positive_tokens': int(np.count_nonzero(counts)),
                        'methods': methods}
    contacts = {'tumor': _audit_faces(tumor), 'cyst': _audit_faces(cyst)}
    return {'random_seed': seed, 'strata': strata,
            'token_masks': {**{key: _audit_pack(value) for key, value in selectors.items()},
                            'oracle_by_stratum': packed_oracles},
            'crop_face_contact': contacts, 'crop_placement': _audit_crop_placement(record, labels, contacts),
            'stratum_provenance': full_masks.get('provenance')}


def _audit_cosines(reference, candidate, batch):
    values = [{} for _ in range(batch)]
    for name in _AUDIT_POOLS:
        a, b = reference[name].detach(), candidate[name].detach()
        if a.shape != b.shape or a.shape[0] != batch or a.numel() == 0:
            raise ValueError(f'Incompatible semantic vectors for {name}: {a.shape}, {b.shape}')
        a, b = a.double().reshape(batch, -1), b.double().reshape(batch, -1)
        result = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))
        for row, cosine in zip(values, result.clamp(-1, 1).tolist()):
            row[name] = _audit_finite(cosine)
    return values


def _audit_crop_outputs(model, ct, device):
    batch = ct.shape[0]
    with torch.inference_mode():
        x, rope = make_tokens(model, ct.to(device=device, dtype=torch.float32))
        pre, first = focus_first_pass(model, x, rope)
        scores = saliency(pre, first)
        if scores.shape != (batch, 8000) or not torch.isfinite(scores).all().item():
            raise ValueError('Expected 8,000 finite task-agnostic saliency scores per crop')
        ids = focus_query_indices(scores).detach().cpu().numpy()
        del pre
        focus = focus_finish(model, first, rope, scores, mode='bias')
        candidate = semantic_vectors(focus)
        del first, scores, focus
        reference = semantic_vectors(dense_tokens(model, x, rope))
        return ids, _audit_cosines(reference, candidate, batch)


def _audit_compare_singletons(model, ct, device, indices, cosines):
    checks = []
    for i in range(ct.shape[0]):
        single_ids, single_cos = _audit_crop_outputs(model, ct[i:i+1], device)
        common = int(np.intersect1d(indices[i], single_ids[0], assume_unique=True).size)
        differences = {pool: (abs(cosines[i][pool] - single_cos[0][pool])
                              if cosines[i][pool] is not None and single_cos[0][pool] is not None else None)
                       for pool in _AUDIT_POOLS}
        passed = common == _AUDIT_K and all(d is not None and d <= 1e-5 for d in differences.values())
        checks.append({'matching_selected_tokens': common, 'absolute_cosine_differences': differences, 'passed': passed})
    return checks


def _audit_aggregate(rows):
    recall = {}
    for name in _AUDIT_STRATA:
        entries = [row['strata'][name] for row in rows if row['strata'][name]['target_voxels'] is not None]
        positive = [entry for entry in entries if entry['target_voxels'] > 0]
        total = sum(entry['target_voxels'] for entry in entries)
        methods = {}
        for method in _AUDIT_METHODS:
            captured = sum(entry['methods'][method]['captured_voxels'] for entry in entries)
            macro = _audit_ratio(sum(entry['methods'][method]['recall'] for entry in positive), len(positive))
            methods[method] = {'captured_voxels': captured, 'pooled_recall': _audit_ratio(captured, total),
                               'macro_recall': macro}
        recall[name] = {'available_crops': len(entries), 'unavailable_crops': len(rows) - len(entries), 'positive_crops': len(positive),
                        'target_voxels': total, 'methods': methods}
    cosine = {}
    for pool in _AUDIT_POOLS:
        values = [row['semantic_cosine'][pool] for row in rows if row['semantic_cosine'][pool] is not None]
        cosine[pool] = {'n': len(values), 'mean': _audit_ratio(sum(values), len(values)),
                        'median': float(np.median(values)) if values else None,
                        'min': min(values, default=None), 'max': max(values, default=None)}
    return {'crops': len(rows), 'distinct_cases': len({row['case'] for row in rows}),
            'centering_clipped_crops': sum(any(row['crop_placement']['center_shift_by_clipping_voxels']) for row in rows),
            'face_contact_crops': {name: sum(bool(row['crop_face_contact'][name]) for row in rows)
                                   for name in ('tumor', 'cyst')},
            'voxel_recall': recall, 'semantic_cosine': cosine}


def _audit_gate(result):
    phases = result['phases']
    unit = phases.get('unit', {}).get('measurement', {})
    bench = phases.get('bench', {}).get('measurement', {})
    audit = phases.get('audit', {})
    agg = audit.get('aggregate', {})
    complete = agg.get('crops') == _AUDIT_N and agg.get('distinct_cases') == _AUDIT_N
    speed = _audit_finite(bench.get('speedup'))
    kernel_speed_gate = bench.get('speed_gate_passed', bench.get('passed'))
    speed_pass = (speed >= 1.35 if speed is not None else None) if kernel_speed_gate is True else kernel_speed_gate
    coverage = bench.get('coverage_complete')
    backends = bench.get('all_backends_identified')
    checks = {'dense_limit': {'passed': unit.get('passed'),
                              'criteria': 'Native FP32 original/shuffled forward <1e-6 and input/weight gradient <1e-5'},
              'encoder_forward_speedup': {'passed': speed_pass, 'value': speed, 'minimum': 1.35,
                                          'kernel_speed_gate_passed': kernel_speed_gate},
              'compiled_benchmark_matrix': {'passed': True if coverage is True else None,
                                            'coverage_complete': coverage, 'measured_rows': bench.get('measured_rows'), 'expected_rows': 12,
                                            'required': 'native, explicit bias and augmented mask-free paths, FP16 and BF16, batch 1 inference and batch 2 forward/backward'},
              'compile_graph_breaks': {'passed': bench.get('zero_graph_breaks'), 'maximum': 0},
              'sdpa_backend_identification': {'passed': True if backends is True else None,
                                               'all_backends_identified': backends}}
    for name in ('tumor', 'tumor_boundary'):
        stratum = agg.get('voxel_recall', {}).get(name, {})
        value = stratum.get('methods', {}).get('saliency', {}).get('pooled_recall')
        valid = complete and stratum.get('available_crops') == _AUDIT_N and value is not None
        checks[name + '_voxel_recall'] = {'passed': value >= 0.92 if valid else None, 'value': value,
                                           'minimum': 0.92, 'statistic': 'pooled voxel recall across 40 distinct cases'}
    exact = audit.get('pooling', {}).get('exact') is True
    pooling = agg.get('semantic_cosine', {})
    attention = pooling.get('attention', {})
    valid = complete and exact and attention.get('n') == _AUDIT_N and attention.get('mean') is not None
    checked_pools = {}
    for name in _AUDIT_POOLS:
        pool = pooling.get(name, {})
        checked_pools[name] = pool['mean'] >= 0.93 if complete and pool.get('n') == _AUDIT_N else None
    checks['semantic_cosine'] = {'passed': attention['mean'] >= 0.93 if valid else None, 'pooler_exact': exact,
                                 'value': attention.get('mean'), 'minimum': 0.93,
                                 'statistic': 'arithmetic mean of per-case attention-pooled cosine',
                                 'reported_pool_threshold_comparisons': checked_pools}
    flags = [item['passed'] for item in checks.values()]
    verdict = 'FAIL' if False in flags else ('PASS' if all(flag is True for flag in flags) else 'INCONCLUSIVE')
    return {'verdict': verdict, 'criteria': checks}


def _audit_file_id(path):
    st = path.stat()
    return {'path': str(path), 'size': st.st_size, 'inode': st.st_ino, 'mtime_ns': st.st_mtime_ns, 'ctime_ns': st.st_ctime_ns}


def _audit_shared_sources():
    # The shared helpers also live inside the independently runnable SymBasis script.
    # Fingerprint their reachable local functions without coupling to unrelated SVD code.
    pending = [load_model, make_tokens, select_crops, load_crop, audit_masks, semantic_vectors, write_result]
    hashes = {}
    while pending:
        fn = inspect.unwrap(pending.pop())
        key = f'{fn.__module__}.{fn.__qualname__}'
        if key in hashes:
            continue
        hashes[key] = hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
        for name in fn.__code__.co_names:
            target = inspect.unwrap(fn.__globals__.get(name))
            if inspect.isfunction(target) and target.__module__ == fn.__module__:
                pending.append(target)
    return hashes


def _audit_inputs(records):
    common = select_crops.__globals__
    inputs = [common['DATA'] / 'splits_final.json', common['DATA'] / 'COLIPRIPlans.json',
              common['DATA_ROOT'] / 'kits23/dataset/kits23.json', ROOT / 'experiments/pass-depth/cases.json']
    for record in records:
        inputs.extend(common['VOLUMES'] / f"{record['case']}{suffix}.b2nd" for suffix in ('', '_seg'))
    return [_audit_file_id(p) for p in inputs]


def _audit_config():
    program = Path(__file__).resolve()
    paths = (program, ROOT / 'experiments/relaxed-init/screen.py')
    prefix = program.read_bytes().split(b'# Stage-0B crop audit and resumable entry point.', 1)[0]
    return {'schema': 1, 'experiment': 'FocusLoop-3D v2 Stage-0B', 'checkpoint': _audit_file_id(load_model.__globals__['WEIGHTS']),
            'shared_kernel_prefix_sha256': hashlib.sha256(prefix).hexdigest(), 'required_physical_gpu_index': 1,
            'audit_batch_policy': {'initial_batch': _AUDIT_MAX_BATCH, 'OOM': 'halve on physical GPU 1',
                                   'singleton_check': 'all masks identical and each cosine within 1e-5 on first batch of each used size'},
            'implementation_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'shared_implementation_sha256': _audit_shared_sources(), 'pooling': dict(POOL_INFO),
            'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
            'numpy': str(np.__version__), 'python': platform.python_version(),
            'expected_crops': _AUDIT_N, 'num_tokens': 8000, 'budget_tokens': _AUDIT_K,
            'crop_size': [160] * 3, 'token_patch': [8] * 3, 'fold': 0, 'partition': 'train',
            'flattening': 'C-order in input volume axes (w,h,d), last axis fastest',
            'token_masks_format': 'base64 of 1000 bytes from numpy.packbits(bitorder=little); bit i is physical grid token i',
            'random': {'global_seed': _AUDIT_SEED, 'generator': 'PCG64, no replacement',
                       'per_case_seed': 'first 32 bits of the SHA256 hex digest of compact JSON [global_seed,case,start]'},
            'uniform': '1000 stride-2 even-coordinate sites plus 24 odd sites at centers of 2 x 3 x 4 equal grid subregions',
            'oracle': 'separate top 1024 token counts for each ground-truth stratum; ties use lower flat index',
            'tumor_boundary': 'tumor-side physical EDT with full-image context and the specified 1.15–5 mm band',
            'small_tumor': 'all tumor voxels in a case with official radiographic_size <= 4 cm (validation_subgroups.py)',
            'face_contact': 'a tumor or cyst voxel touches the specified crop face; contact can occur at the full-volume edge',
            'aggregation': 'pooled voxel counts determine recall gates; macro recall averages positive-denominator cases only',
            'semantic_gate': 'mean per-case exact attention-pooled cosine; projected-mean cosine is also reported',
            'training': 'no optimizer, updates or fine-tuning; benchmark training mode is forward and backward only'}


@contextlib.contextmanager
def _audit_lock(handle, byte):
    fcntl.lockf(handle.fileno(), fcntl.LOCK_EX, 1, byte, os.SEEK_SET)
    try:
        yield
    finally:
        fcntl.lockf(handle.fileno(), fcntl.LOCK_UN, 1, byte, os.SEEK_SET)


def _audit_measurement_is_complete(name, section, settings):
    measurement = section.get('measurement', {})
    if (section.get('status') != 'complete' or section.get('error') or section.get('device_fallback')
            or not section.get('runs') or not section['runs'][-1].get('finished_at')
            or section.get('settings') != settings or section.get('settings_sha256') != _audit_hash(settings)
            or measurement.get('device') != f"cuda:{settings['selected_cuda_index']}"):
        return False
    if name == 'unit':
        cases = measurement.get('cases', {})
        return (measurement.get('passed') is True and measurement.get('geometry_and_nonzero_bias', {}).get('passed') is True
                and set(cases) == {'ordered', 'independently_shuffled_q_and_kv'} and all(c.get('passed') is True for c in cases.values()))
    rows = measurement.get('rows', [])
    expected = {(d, mode, b, path) for d in ('float16', 'bfloat16') for mode, b in (('inference', 1), ('forward_backward', 2))
                for path in ('dense', 'bias', 'augmented')}
    observed = {(r.get('dtype'), r.get('phase'), r.get('batch'), r.get('path')) for r in rows}
    speed = _audit_finite(measurement.get('speedup'))
    return (len(rows) == 12 and observed == expected and speed is not None and measurement.get('passed') is (speed >= 1.35)
            and all(measurement.get(key) is True for key in ('coverage_complete', 'zero_graph_breaks', 'all_backends_identified'))
            and all(r.get('status') == 'measured' and r.get('graph_breaks') == 0 and r.get('observed_sdpa_backends')
                    and (_audit_finite(r.get('median_wall_ms')) or 0) > 0 and not r.get('error')
                    and (r.get('batch') == 1 or (r.get('input_grad_finite') is True and r.get('parameters_with_grad', 0) > 0)) for r in rows))


def _audit_adopt(old, current, runtime, archive):
    previous = old.get('configuration', {})
    old_hash = old.get('configuration_sha256')
    if (not previous or _audit_hash(previous) != old_hash or current.get('shared_kernel_prefix_sha256') != _AUDIT_ORIGINAL_KERNEL_PREFIX):
        return {}, None
    old_sources = dict(previous.get('implementation_sha256', {}))
    current_sources = dict(current['implementation_sha256'])
    program = str(Path(__file__).resolve())
    if old_sources.pop(program, None) != _AUDIT_ORIGINAL_PROGRAM or not current_sources.pop(program, None) or old_sources != current_sources:
        return {}, None
    if any(current.get(k) != v for k, v in previous.items() if k != 'implementation_sha256'):
        return {}, None
    adopted = {}
    for name in ('unit', 'bench'):
        section = old.get('phases', {}).get(name, {})
        settings = {**runtime, 'phase': name}
        if _audit_measurement_is_complete(name, section, settings):
            info = {'source_program_sha256': _AUDIT_ORIGINAL_PROGRAM, 'shared_kernel_prefix_sha256': _AUDIT_ORIGINAL_KERNEL_PREFIX,
                    'source_configuration_sha256': old_hash, 'source_phase_sha256': _audit_hash(section),
                    'measurement_sha256': _audit_hash(section['measurement']), 'original_json_archive': archive,
                    'adopted_at': _audit_now(), 'physical_gpu_index': 1, 'verified_device_uuid': settings['device_uuid']}
            adopted[name] = {**section, 'measurement_provenance': info}
    return adopted, previous if adopted else None


class _AuditResult:
    def __init__(self, config, lock, runtime):
        self.path = OUT / _AUDIT_RESULT
        self.signature = _audit_hash(config)
        self.lock = lock
        with _audit_lock(lock, 0):
            obj = self.read()
            if obj.get('configuration_sha256') != self.signature:
                archive = self.archive() if self.path.exists() else None
                adopted, source_config = _audit_adopt(obj, config, runtime, archive)
                obj = {'configuration': config, 'configuration_sha256': self.signature,
                       'created_at': _audit_now(), 'phases': adopted, 'previous_configuration_archive': archive,
                       'adopted_source_configuration': source_config}
                self.write(obj)

    def read(self):
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    def archive(self):
        archive = self.path.with_name(f'focusloop_stage0.previous.{time.time_ns()}.json')
        archive.write_bytes(self.path.read_bytes())
        return archive.name

    def write(self, obj):
        obj['updated_at'] = _audit_now()
        obj['gate'] = _audit_gate(obj)
        write_result(_AUDIT_RESULT, obj)

    def checked(self):
        obj = self.read()
        if obj.get('configuration_sha256') != self.signature:
            raise RuntimeError('A different source or checkpoint configuration took ownership of the result file')
        return obj

    def begin(self, name, settings, redo):
        signature = _audit_hash(settings)
        with _audit_lock(self.lock, 0):
            obj = self.checked()
            prior = obj['phases'].get(name)
            if prior and prior.get('settings_sha256') == signature and not redo:
                return prior
            archive = self.archive() if prior else None
            phase = {'status': 'pending', 'settings': settings, 'settings_sha256': signature,
                     'runs': [], 'previous_settings_archive': archive}
            obj['phases'][name] = phase
            self.write(obj)
            return phase

    def save(self, name, phase):
        with _audit_lock(self.lock, 0):
            obj = self.checked()
            if obj['phases'][name]['settings_sha256'] != phase['settings_sha256']:
                raise RuntimeError(f'A different {name} configuration took ownership of this result')
            obj['phases'][name] = phase
            self.write(obj)


def _audit_smi():
    result = {'at': _audit_now()}
    queries = {'gpu': '--query-gpu=index,uuid,name,driver_version,utilization.gpu,memory.total,memory.used,memory.free',
               'processes': '--query-compute-apps=gpu_uuid,pid,process_name,used_memory'}
    for key, query in queries.items():
        try:
            proc = subprocess.run(['nvidia-smi', query, '--format=csv'], capture_output=True, text=True, timeout=6)
            result[key] = (proc.stdout if proc.returncode == 0 else proc.stderr).strip()
            result[key + '_returncode'] = proc.returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            result[key + '_error'] = f'{type(exc).__name__}: {exc}'
    return result


def _audit_device_settings(requested):
    device = torch.device(requested)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('The remaining Stage-0 phases require physical GPU 1')
    query = subprocess.run(['nvidia-smi', '-i', '1', '--query-gpu=uuid', '--format=csv,noheader'],
                           capture_output=True, text=True, check=True, timeout=6)
    physical_uuid = query.stdout.strip()
    if not physical_uuid.startswith('GPU-'):
        raise RuntimeError('Cannot identify the UUID of physical GPU 1')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = [v.strip() for v in visible.split(',')] if visible is not None else []
    if device.index is not None:
        idx = device.index
    elif not devices:
        idx = 1
    else:
        indices = [i for i, v in enumerate(devices) if v == '1' or (v.startswith('GPU-') and physical_uuid.startswith(v))]
        if len(indices) != 1:
            raise RuntimeError('Physical GPU 1 does not have an unambiguous visible CUDA index')
        idx = indices[0]
    props = torch.cuda.get_device_properties(idx)
    cuda_uuid = str(getattr(props, 'uuid', ''))
    normalize = lambda uid: uid.lower().replace('gpu-', '').replace('-', '')
    if normalize(cuda_uuid) != normalize(physical_uuid):
        raise RuntimeError(f'Logical CUDA device {idx} ({cuda_uuid}) does not match physical GPU 1 ({physical_uuid})')
    torch.cuda.set_device(idx)
    settings = {'requested_device': str(device), 'hostname': socket.gethostname(),
                'cpu': platform.machine(), 'torch_threads': torch.get_num_threads(),
                'matmul_precision': torch.get_float32_matmul_precision()}
    env_names = ('CUDA_VISIBLE_DEVICES', 'NVIDIA_TF32_OVERRIDE', 'CUBLAS_WORKSPACE_CONFIG', 'CUDA_MODULE_LOADING',
                 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCHINDUCTOR_MAX_AUTOTUNE')
    settings['environment'] = {name: os.environ[name] for name in env_names if name in os.environ}
    settings['environment'].update({k: v for k, v in os.environ.items() if k.startswith(('STAGE0_', 'FOCUS_BENCH_'))})
    settings.update(cuda_available=True, selected_cuda_index=idx, gpu=props.name, device_uuid=cuda_uuid,
                    gpu_memory_bytes=props.total_memory, compute_capability=[props.major, props.minor])
    return torch.device('cuda', idx), settings


def _audit_is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or 'out of memory' in str(exc).lower()


def _audit_release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _audit_audit_phase(model, device, records, phase, save):
    rows = phase.setdefault('per_case', [])
    schedule = phase.setdefault('batch_schedule', [])
    model.to(device=device, dtype=torch.float32).eval()
    phase['pooling'] = dict(POOL_INFO)
    phase['aggregate'] = _audit_aggregate(rows)
    batch_size = phase.setdefault('next_batch_size', _AUDIT_MAX_BATCH)
    checked_sizes = phase.setdefault('batch_sizes_verified_against_singletons', [])
    save()
    while len(rows) < len(records):
        chunk = records[len(rows):len(rows) + batch_size]
        attempt = {'at': _audit_now(), 'cases': [r['case'] for r in chunk], 'batch_size': len(chunk),
                   'device': str(device), 'status': 'running', 'free_bytes_before': torch.cuda.mem_get_info(device)[0]}
        schedule.append(attempt)
        save()
        started = time.monotonic()
        inputs = [load_crop(record) for record in chunk]
        # Only images are passed to the encoder. Ground truth stays on the CPU.
        images = torch.cat([pair[0] for pair in inputs], dim=0)
        failure = None
        torch.cuda.reset_peak_memory_stats(device)
        try:
            selected, cosines = _audit_crop_outputs(model, images, device)
            if len(chunk) > 1 and len(chunk) not in checked_sizes:
                checks = _audit_compare_singletons(model, images, device, selected, cosines)
                attempt['singleton_equivalence'] = checks
                if all(item['passed'] for item in checks):
                    checked_sizes.append(len(chunk))
                else:
                    failure = 'batch/singleton selected masks or semantic cosines differ'
        except RuntimeError as exc:
            if not _audit_is_oom(exc):
                raise
            failure = str(exc)
        attempt.update(inference_and_equivalence_seconds=time.monotonic() - started,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        if failure:
            attempt.update(status='retry_smaller_gpu_batch' if len(chunk) > 1 else 'gpu_memory_unavailable',
                           reason=failure, nvidia_smi=_audit_smi())
            batch_size = max(1, len(chunk) // 2)
            phase['next_batch_size'] = batch_size
            save()
            del images, inputs
            _audit_release()
            if len(chunk) == 1:
                raise RuntimeError(f'Physical GPU 1 could not process one FP32 crop: {failure}')
            continue
        for j, record in enumerate(chunk):
            labels = inputs[j][1]
            label_started = time.monotonic()
            full_masks = audit_masks(record, labels)
            row = _audit_measure_masks(record, labels, selected[j], full_masks)
            row.update(case=str(record['case']), record=record, semantic_cosine=cosines[j],
                       device=str(device), physical_gpu_index=1, dtype='float32', batch_size=len(chunk),
                       batch_index=j, batch_schedule_index=len(schedule) - 1,
                       label_scoring_seconds=time.monotonic() - label_started)
            row['row_sha256'] = _audit_hash(row)
            rows.append(row)
            phase['aggregate'] = _audit_aggregate(rows)
            save()
        attempt.update(status='measured', elapsed_seconds=time.monotonic() - started)
        save()
        print(f'[audit] {len(rows)}/{len(records)} on GPU1, batch {len(chunk)}', flush=True)
        del images, inputs


def _audit_unit_phase(model, device, phase):
    phase['effective_device'] = str(device)
    phase['measurement'] = dense_limit_test(model, device)


def _audit_execute(name, device, device_settings, results, lock, redo):
    byte = ('unit', 'bench', 'audit').index(name) + 1
    with _audit_lock(lock, byte):
        settings = {**device_settings, 'phase': name}
        records = []
        setup_error = None
        selection_start = time.monotonic()
        if name == 'audit':
            try:
                records = json.loads(json.dumps(select_crops(_AUDIT_N, anchor=False), allow_nan=False))
                if len(records) != _AUDIT_N or len({r['case'] for r in records}) != _AUDIT_N:
                    raise ValueError('The audit requires exactly 40 distinct fold-0 training cases')
                settings.update(crop_manifest_sha256=_audit_hash(records), input_files=_audit_inputs(records),
                                dtype='float32', tf32=False, focus_mode='bias', initial_batch_size=_AUDIT_MAX_BATCH, physical_gpu_index=1)
            except Exception as exc:
                setup_error = {'exception': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc(limit=12)}
                settings['manifest_verification'] = 'unavailable'
        selection_seconds = time.monotonic() - selection_start
        phase = results.begin(name, settings, redo)
        if setup_error:
            phase.update(status='error', error=setup_error)
            results.save(name, phase)
            print(f'[{name}] manifest verification failed: {setup_error}', flush=True)
            return False
        if name == 'audit':
            rows = phase.get('per_case', [])
            valid_rows = 0
            for row, record in zip(rows, records):
                if row.get('record') != record or row.get('row_sha256') != _audit_hash({k: v for k, v in row.items() if k != 'row_sha256'}):
                    break
                valid_rows += 1
            if valid_rows < len(rows):
                with _audit_lock(lock, 0):
                    phase['invalid_rows_archive'] = results.archive()
                phase['per_case'] = rows[:valid_rows]
                phase['aggregate'] = _audit_aggregate(phase['per_case'])
                phase['status'] = 'partial'
            if phase.get('status') == 'complete' and valid_rows != _AUDIT_N:
                phase['status'] = 'partial'
        if phase.get('status') == 'complete':
            print(f'[{name}] reusing complete matching result', flush=True)
            return True
        def save():
            results.save(name, phase)

        run = {'started_at': _audit_now(), 'nvidia_smi_before': _audit_smi(), 'pid': os.getpid(),
               'physical_gpu_index': 1, 'program_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        if name == 'audit':
            run['manifest_verification_seconds'] = selection_seconds
        phase['runs'].append(run)
        phase['status'] = 'running'
        phase.pop('error', None)
        save()
        started = time.monotonic()
        try:
            model = load_model().eval()
            if name == 'unit':
                _audit_unit_phase(model, device, phase)
            elif name == 'bench':
                if phase.get('measurement', {}).get('rows'):
                    with _audit_lock(lock, 0):
                        run['prior_partial_archive'] = results.archive()
                def save_bench(partial):
                    phase['measurement'] = partial
                    save()
                phase['measurement'] = benchmark(model, device, on_result=save_bench)
            else:
                old_tf32 = torch.backends.cuda.matmul.allow_tf32
                old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
                try:
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                    _audit_audit_phase(model, device, records, phase, save)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = old_tf32
                    torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
            if name == 'bench':
                measured = phase['measurement']
                if measured.get('coverage_complete') and measured.get('all_backends_identified') and measured.get('zero_graph_breaks') is not None:
                    phase['status'] = 'complete'
                else:
                    phase['status'] = 'partial' if measured.get('measured_rows') else 'unavailable'
            else:
                phase['status'] = 'complete' if name == 'audit' or phase['measurement'].get('passed') is not None else 'unavailable'
        except Exception as exc:
            phase['error'] = {'exception': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc(limit=12)}
            phase['status'] = 'error'
        finally:
            run.update(finished_at=_audit_now(), elapsed_seconds=time.monotonic() - started, nvidia_smi_after=_audit_smi())
            save()
        print(f"[{name}] {phase['status']} {phase.get('error', {}).get('message', '')}", flush=True)
        return phase['status'] != 'error'


def focus_main():
    parser = argparse.ArgumentParser(description='Frozen COLIPRI-CRM FocusLoop-3D Stage-0B probes')
    parser.add_argument('--part', choices=('unit', 'bench', 'audit', 'all'), default='all')
    parser.add_argument('--device', default='cuda', help='logical CUDA device mapped to physical GPU 1')
    parser.add_argument('--redo', action='store_true', help='Archive and repeat the selected phase(s)')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    with (OUT / '.focusloop_stage0.lock').open('a+b') as lock, _audit_lock(lock, 4):
        with contextlib.ExitStack() as legacy_phases:
            for byte in (1, 2, 3):
                legacy_phases.enter_context(_audit_lock(lock, byte))
            device, settings = _audit_device_settings(args.device)
            results = _AuditResult(_audit_config(), lock, settings)
        phases = ('unit', 'bench', 'audit') if args.part == 'all' else (args.part,)
        for name in phases:
            try:
                succeeded = _audit_execute(name, device, settings, results, lock, args.redo)
                ok = succeeded and ok
            except Exception:
                traceback.print_exc()
                ok = False
            _audit_release()
        print(json.dumps(results.checked()['gate'], indent=2, allow_nan=False), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(focus_main())
