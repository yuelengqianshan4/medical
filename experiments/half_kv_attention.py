"""Evaluate a Half Primus middle cycle with three first-pass K/V pairs in one window/view."""
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as F
from timm.models.eva import apply_rot_embed_cat


def project(attn, layer, x):
    return layer(x).reshape(x.shape[0], x.shape[1], attn.num_heads, -1).transpose(1, 2)


def rotary(attn, t, rope, dtype):
    rotated = apply_rot_embed_cat(t, rope, half=attn.rotate_half)
    return torch.cat([t[:, :, :0, :], rotated], dim=2).to(dtype)


def current_kv(attn, x, rope):
    v = project(attn, attn.v_proj, x)
    k = attn.k_norm(project(attn, attn.k_proj, x))
    return rotary(attn, k, rope, v.dtype), v


def query_only(attn, x, rope, pair):
    k, v = pair
    q = attn.q_norm(project(attn, attn.q_proj, x))
    q = rotary(attn, q, rope, v.dtype)
    result = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.)
    result = result.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
    return attn.proj_drop(attn.proj(attn.norm(result)))


def cached_middle(group, x, rope=None):
    if rope is None or group.training:
        raise ValueError("First-pass K/V requires evaluation with rotary positions")
    cache = []
    for i, slot in enumerate(group.calls):
        core = group.cores[slot]
        normalized = core.norm1(x)
        if i < 3:
            cache.append(current_kv(core.attn, normalized, rope))
        update = query_only(core.attn, normalized, rope, cache[slot])
        x = x + group.attention_drop[i](core.gamma_1 * update)
        x = x + group.mlp_drop[i](core.gamma_2 * core.mlp(core.norm2(x)))
    return x


@contextmanager
def first_pass_kv(model):
    """Change only the middle eval forward. Enter before compiling and executing the bare model."""
    group = model.eva.blocks[2]
    if model.training or tuple(group.calls) != (0, 1, 2) * 4 or len(group.cores) != 3:
        raise ValueError("Expected an evaluated four-pass, three-core Half Primus")
    for core in group.cores:
        attn = core.attn
        if attn.num_prefix_tokens or attn.qkv is not None or not attn.fused_attn:
            raise ValueError("Expected separate projections, no prefix tokens and native SDPA")
    with patch.object(group, "forward", partial(cached_middle, group)):
        yield
