"""Elastic PhaseODE segmentation model and its encoder-only alignment checkpoint."""
import copy
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


DEPTHS = {8: (1, 1, 1), 10: (2, 1, 2), 16: (4, 2, 4), 18: (4, 3, 4)}
LAYERS = ((3,), (6, 9), (11,))
HORIZONS = (4, 2, 4)
ALIGNED = Path("/data2/primus-baseline/loop-v2/stage1/arm1_aligned.safetensors")


def _coordinates(index, count, size):
    position = min(size - 1., max(0., (index + .5) * size / count - .5))
    lo, hi = math.floor(position), math.ceil(position)
    return lo, hi, position - lo


def _sample(bank, offset, indices):
    lo, hi, weight = indices
    if lo == hi:
        return bank[offset + lo]
    return torch.lerp(bank[offset + lo], bank[offset + hi], weight)


class LogicalNorms(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.width = blocks[2].norm1.weight.shape[0]
        self.eps = float(blocks[2].norm1.eps)
        if any(float(getattr(b, name).eps) != self.eps for b in blocks[2:14]
               for name in ("norm1", "norm2")):
            raise ValueError("The frozen logical norm epsilon differs between blocks")
        for name in ("norm1", "norm2"):
            for field in ("weight", "bias"):
                stacked = torch.stack([getattr(getattr(b, name), field).detach()
                                       for b in blocks[2:14]])
                self.register_parameter(name + "_" + field, nn.Parameter(stacked))

    def affine(self, phase, coordinates):
        offset = phase * 4
        return tuple(_sample(p, offset, coordinates) for p in
                     (self.norm1_weight, self.norm1_bias, self.norm2_weight, self.norm2_bias))


class GeneratorBlock(nn.Module):
    """The intact pretrained attention, SwiGLU, both LayerScales and DropPaths."""
    def __init__(self, original):
        super().__init__()
        self.attn = copy.deepcopy(original.attn)
        self.attn.fused_attn = True
        self.mlp = copy.deepcopy(original.mlp)
        self.drop_path1 = copy.deepcopy(original.drop_path1)
        self.drop_path2 = copy.deepcopy(original.drop_path2)
        for name in ("gamma_1", "gamma_2"):
            value = getattr(original, name)
            self.register_parameter(name, None if value is None else nn.Parameter(value.detach().clone()))

    def forward(self, x, rope, affines, width, eps):
        w1, b1, w2, b2 = affines
        y = self.attn(F.layer_norm(x, (width,), w1, b1, eps), rope=rope)
        if self.gamma_1 is not None:
            y = self.gamma_1 * y
        x = x + self.drop_path1(y)
        y = self.mlp(F.layer_norm(x, (width,), w2, b2, eps))
        if self.gamma_2 is not None:
            y = self.gamma_2 * y
        return x + self.drop_path2(y)


class Transport(nn.Module):
    def __init__(self, width, eps, reference):
        super().__init__()
        kw = {"device": reference.device, "dtype": reference.dtype}
        self.norm = nn.LayerNorm(width, eps=eps, **kw)
        self.down = nn.Linear(width, 32, bias=False, **kw)
        self.up = nn.Linear(32, width, bias=False, **kw)
        # The map starts at zero. The nonzero input factor gives the output factor a gradient.
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.up(self.down(self.norm(x)))


def _native_position(eva):
    core = copy.copy(eva)
    core._modules = eva._modules.copy()
    core.blocks = nn.ModuleList()
    core = copy.deepcopy(core).requires_grad_(True)
    # _pos_embed owns native RoPE, prefix and positional state. The CT projection is separate.
    for name in ("patch_embed", "norm_pre", "fc_norm", "head", "attn_pool"):
        child = getattr(core, name, None)
        if isinstance(child, nn.Module):
            child.requires_grad_(False)
    return core


class PhaseODE(nn.Module):
    def __init__(self, native):
        super().__init__()
        blocks = native.eva.blocks
        if len(blocks) != 16:
            raise ValueError("Expected 16 native EVA blocks")
        self.down_projection = copy.deepcopy(native.down_projection).requires_grad_(True)
        self.up_projection = copy.deepcopy(native.up_projection).requires_grad_(True)
        self.position = _native_position(native.eva)
        self.prelude = nn.ModuleList(copy.deepcopy(blocks[i]) for i in (0, 1))
        self.coda = nn.ModuleList(copy.deepcopy(blocks[i]) for i in (14, 15))
        for block in list(self.prelude) + list(self.coda):
            block.attn.fused_attn = True
        self.generators = nn.ModuleList(nn.ModuleList(GeneratorBlock(blocks[i]) for i in layers)
                                        for layers in LAYERS)
        self.prelude.requires_grad_(True)
        self.coda.requires_grad_(True)
        self.generators.requires_grad_(True)
        self.norms = LogicalNorms(blocks)
        ref = self.norms.norm1_weight
        self.bridges = nn.ModuleList(Transport(self.norms.width, self.norms.eps, ref) for _ in LAYERS)
        self.delta = nn.Parameter(ref.new_zeros(sum(HORIZONS)))
        self.eta = nn.Parameter(ref.new_zeros(3))
        self.set_depth(16)

    def set_depth(self, depth):
        if isinstance(depth, (tuple, list)):
            counts = tuple(depth)
            depth = next((d for d, r in DEPTHS.items() if r == counts), None)
        if depth not in DEPTHS:
            raise ValueError(f"Unsupported PhaseODE depth {depth}")
        self.depth = int(depth)
        self.repeats = DEPTHS[self.depth]
        return self

    def _encoded(self, ct):
        patch = self.down_projection(ct)
        grid = patch.shape[2:]
        x, rope, _ = self.position._pos_embed(patch.flatten(2).transpose(1, 2).contiguous())
        for block in self.prelude:
            x = block(x, rope=rope)
        phase_ends = []
        offset = 0
        for p, (generator, count, horizon, bridge) in enumerate(
                zip(self.generators, self.repeats, HORIZONS, self.bridges)):
            anchor = x
            beta = horizon / count
            for k in range(count):
                start = x
                x = x + self.eta[p].to(x.dtype) * (anchor - x)
                for j, block in enumerate(generator):
                    index = _coordinates(k * len(generator) + j, count * len(generator), 4)
                    x = block(x, rope, self.norms.affine(p, index), self.norms.width, self.norms.eps)
                residual = x - start
                # This form reproduces the unmodified native output exactly at beta=1, delta=0.
                base = x if beta == 1 else start + beta * residual
                damping = _sample(self.delta, offset, _coordinates(k, count, horizon)).tanh()
                x = base + (beta * damping).to(residual.dtype) * residual
            offset += horizon
            phase_ends.append(x)
            x = bridge(x)
        for block in self.coda:
            x = block(x, rope=rope)
        return (*phase_ends, self.position.norm(x)), grid

    def encode_phases(self, ct):
        return self._encoded(ct)[0]

    def encode(self, ct):
        return self.encode_phases(ct)[-1]

    def forward(self, ct):
        states, grid = self._encoded(ct)
        grid_tokens = states[-1].transpose(1, 2).reshape(ct.shape[0], self.norms.width, *grid)
        return self.up_projection(grid_tokens)


def build_phase(native):
    """Build from an official-foundation native model with its newly initialized PatchDecode."""
    return PhaseODE(native)


def encoder_state(model):
    return {name: value for name, value in model.state_dict().items()
            if not name.startswith("up_projection.")}


def load_aligned(model, path=ALIGNED):
    from safetensors.torch import load_file
    tensors = load_file(str(path), device="cpu")
    expected = set(encoder_state(model))
    if set(tensors) != expected:
        raise ValueError(f"Encoder alignment key mismatch: missing={sorted(expected-set(tensors))}, "
                         f"extra={sorted(set(tensors)-expected)}")
    merged = model.state_dict()
    merged.update(tensors)
    model.load_state_dict(merged, strict=True)
    return model
