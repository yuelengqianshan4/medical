"""Shared-prefix COLIPRI variants for fixed and routed 3-D image inference."""
from pathlib import Path
import sys

import torch
from torch import nn

LEGACY = Path(__file__).resolve().parent.parent / "stage2"
sys.path.insert(0, str(LEGACY))
import e1_models as e1

DEPTHS = (8, 12, 16)
S2A_ALIGNED = Path("/data2/primus-baseline/loop-v2/stage2/S2a/aligned.safetensors")


def positioned(position, grid):
    """Apply the official positional convention, including for native 192³ CTs."""
    spatial = tuple(grid.shape[2:])
    tokens = grid.flatten(2).transpose(1, 2).contiguous()
    rope = position.rope
    if tuple(rope.feat_shape) == spatial:
        x, table, _ = position._pos_embed(tokens)
        return x, table, spatial
    if position.pos_embed is not None or position.num_prefix_tokens or position.patch_drop is not None:
        raise ValueError("Unexpected COLIPRI position configuration on dynamic grid")
    # get_embed(shape=...) silently returns its cached 20³ table on this release.
    # Construct at base FP32 precision, then cast as for the native registered buffer.
    table = rope._get_pos_embed_values(feat_shape=list(spatial), device=tokens.device,
                                       dtype=torch.float32).to(rope.pos_embed.dtype)
    return position.pos_drop(tokens), table, spatial


def subset_rope(rope, indices, batch):
    if rope is not None and rope.ndim >= 3 and rope.size(0) != 1 and rope.size(0) == batch:
        return rope.index_select(0, indices)
    return rope


class PreCodaGate(nn.Linear):
    def __init__(self, width):
        super().__init__(width, 2)

    def forward(self, h6):
        scores = super().forward(h6.detach())
        top = scores.topk(min(16, scores.shape[1]), dim=1).values.mean(dim=1)
        return 0.5 * (scores.amax(dim=1) + top)


class ElasticLoopClean(nn.Module):
    def __init__(self, native, use_cycle_bridges=False):
        super().__init__()
        blocks = native.eva.blocks
        self.down_projection = native.down_projection
        self.up_projection = native.up_projection
        self.position = e1.historical._native_position(native.eva)
        self.prelude = nn.ModuleList(blocks[i] for i in (0, 1))
        self.coda = nn.ModuleList(blocks[i] for i in (14, 15))
        self.core = nn.ModuleList(e1.historical.GeneratorBlock(blocks[i]) for i in e1.CORE)
        self.norms = e1.historical.LogicalNorms(blocks)
        self.gate = PreCodaGate(self.norms.width)
        self.bridges = nn.ModuleList()
        if use_cycle_bridges:
            self.bridges.extend(e1.historical.Transport(self.norms.width, self.norms.eps,
                                                        self.norms.norm1_weight) for _ in range(3))
        self.requires_grad_(True)

    def cycle(self, tokens, rope, k):
        for j, block in enumerate(self.core):
            row = 4 * k + j
            affine = (self.norms.norm1_weight[row], self.norms.norm1_bias[row],
                      self.norms.norm2_weight[row], self.norms.norm2_bias[row])
            tokens = block(tokens, rope, affine, self.norms.width, self.norms.eps)
        return self.bridges[k](tokens) if len(self.bridges) else tokens

    def prefix(self, ct):
        x, rope, spatial = positioned(self.position, self.down_projection(ct))
        for block in self.prelude:
            x = block(x, rope=rope)
        return self.cycle(x, rope, 0), rope, spatial

    def cycle_states(self, ct):
        h6, rope, grid = self.prefix(ct)
        h10 = self.cycle(h6, rope, 1)
        return (h6, h10, self.cycle(h10, rope, 2)), rope, grid

    def exit_tokens(self, x, rope):
        for block in self.coda:
            x = block(x, rope=rope)
        return self.position.norm(x)

    def decode(self, x, grid):
        return self.up_projection(x.transpose(1, 2).reshape(x.shape[0], self.norms.width, *grid))

    def _tail_tokens(self, x, rope, depth):
        if depth not in DEPTHS:
            raise ValueError(f"Unsupported depth {depth}")
        for k in range(1, (depth - 4) // 4):
            x = self.cycle(x, rope, k)
        return self.exit_tokens(x, rope)

    def encode(self, ct, depth=16):
        h6, rope, _ = self.prefix(ct)
        return self._tail_tokens(h6, rope, depth)

    def finish(self, h6, rope, grid, depth):
        return self.decode(self._tail_tokens(h6, rope, depth), grid)

    def fixed(self, ct, depth):
        return self.finish(*self.prefix(ct), depth)

    def forward(self, ct):
        return self.fixed(ct, 16)

    def joint(self, ct):
        (h6, _, h14), rope, grid = self.cycle_states(ct)
        z16 = self.exit_tokens(h14, rope)
        return self.decode(self.exit_tokens(h6, rope), grid), self.decode(z16, grid), z16, self.gate(h6)

    def route_state(self, state, ids):
        h6, rope, grid = state
        n = h6.shape[0]
        shape = (n, 3, *(s * 8 for s in grid))
        # Scatter depth outputs into the original input order. Tier 0 contributes
        # weighted negative logits to the same blender as full predictions.
        out = h6.new_full(shape, -8.)
        for tier, depth in ((1, 8), (2, 16)):
            indices = torch.where(ids == tier)[0]
            if indices.numel() == n:
                return self.finish(h6, rope, grid, depth)
            if indices.numel():
                selected = self.finish(h6.index_select(0, indices), subset_rope(rope, indices, n), grid, depth)
                if out.dtype != selected.dtype:
                    out = out.to(selected.dtype)
                out.index_copy_(0, indices, selected)
        return out

    def route(self, ct, tau_bg, tau_deep):
        state = self.prefix(ct)
        fg, hard = self.gate(state[0]).float().sigmoid().unbind(dim=-1)
        ids = (fg >= tau_bg).long() * (1 + (hard >= tau_deep).long())
        return self.route_state(state, ids), ids


class PureCyclicFromS2a(nn.Module):
    """Three passes through the four original aligned shallow core modules."""
    def __init__(self, native):
        super().__init__()
        if len(native.eva.blocks) != 8:
            raise ValueError("Arm B requires the eight aligned S2a blocks")
        self.net = native

    @property
    def core(self):
        return self.net.eva.blocks[2:6]

    @property
    def up_projection(self):
        return self.net.up_projection

    def _features(self, ct, depth):
        if depth not in DEPTHS:
            raise ValueError(f"Unsupported depth {depth}")
        x, rope, grid = positioned(self.net.eva, self.net.down_projection(ct))
        blocks = self.net.eva.blocks
        for i in (0, 1):
            x = blocks[i](x, rope=rope)
        for _ in range((depth - 4) // 4):
            for i in range(2, 6):
                x = blocks[i](x, rope=rope)
        for i in (6, 7):
            x = blocks[i](x, rope=rope)
        return self.net.eva.norm(x), grid

    def encode(self, ct, depth=16):
        return self._features(ct, depth)[0]

    def forward_joint(self, ct, depth=16):
        z, grid = self._features(ct, depth)
        return self.up_projection(z.transpose(1, 2).reshape(z.shape[0], z.shape[-1], *grid)), z

    def fixed(self, ct, depth):
        return self.forward_joint(ct, depth)[0]

    def forward(self, ct):
        return self.fixed(ct, 16)


def build_clean(bridges=False):
    return ElasticLoopClean(e1.official(), use_cycle_bridges=bridges)


def build_arm_b():
    shallow = e1.Dense(e1.official(), "S2a")
    e1._load_encoder(shallow, "S2a", S2A_ALIGNED, "S2a")
    return PureCyclicFromS2a(shallow.net)
