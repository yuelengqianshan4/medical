"""Stage-2 E1 arm factories. All encoder, pooled-anchor and segmentation paths are differentiable."""
from collections import Counter
import copy
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
LOOP = HERE.parent
for path in (LOOP / "stage1", LOOP / "infra", LOOP):
    if str(path) not in sys.path:
        sys.path.append(str(path))
import phase_model as historical
import stage0_symbasis as foundation


ARMS = ("S0", "S2", "S2a", "S1", "S1c", "S1f")
ELASTIC = ("S1", "S1c", "S1f")
SHALLOW = (0, 1, 3, 6, 9, 11, 14, 15)
CORE = (3, 6, 9, 11)
SLOTS = ((0, 0), (1, 0), (1, 1), (2, 0))
DEPTHS = {8: (1, 1, 1), 10: (2, 1, 2), 16: (4, 2, 4)}
RANK = 16


def arm_directory(arm):
    from e1_train import STAGE2_ROOT
    if arm not in ARMS:
        raise ValueError(f"Unknown E1 arm {arm}")
    return STAGE2_ROOT / arm


def steps(arm, depth):
    """Each row carries physical core, logical LN coordinates and same-core L16 LoRA slot."""
    if arm not in ELASTIC or depth not in DEPTHS:
        raise ValueError(f"Invalid elastic arm/depth {arm}/{depth}")
    phases = []
    cursor = 0
    for phase, (layers, count, horizon) in enumerate(zip(historical.LAYERS, DEPTHS[depth], historical.HORIZONS)):
        repeats = []
        for k in range(count):
            items = []
            # A shortened sequence uses the nearest original occurrence of the same physical core.
            # Exact midpoint ties select the later occurrence; each adapter remains rank 16.
            trained_k = min(horizon - 1, int((k + .5) * horizon / count))
            for j, layer in enumerate(layers):
                source = CORE.index(layer) if arm != "S1c" else cursor % len(CORE)
                ncoord = historical._coordinates(k * len(layers) + j, count * len(layers), 4)
                lora_index = phase * 4 + trained_k * len(layers) + j
                items.append((source, ncoord, lora_index))
                cursor += 1
            repeats.append(tuple(items))
        phases.append(tuple(repeats))
    return tuple(phases)


def layer_order(arm, depth):
    if arm == "S0":
        if depth != 16:
            raise ValueError("S0 is fixed at L16")
        return tuple(range(16))
    if arm in ("S2", "S2a"):
        if depth != 8:
            raise ValueError(f"{arm} is fixed at L8")
        return SHALLOW
    middle = tuple(CORE[i] for p in steps(arm, depth) for g in p for i, _, _ in g)
    return (0, 1, *middle, 14, 15)


class Dense(nn.Module):
    def __init__(self, native, arm):
        super().__init__()
        self.arm = arm
        self.depth = 16 if arm == "S0" else 8
        self.order = layer_order(arm, self.depth)
        if self.depth == 8:
            native.eva.blocks = nn.ModuleList(native.eva.blocks[i] for i in self.order)
        self.net = native

    @property
    def up_projection(self):
        return self.net.up_projection

    @property
    def norms(self):
        # The historical alignment criterion reads its channel-normalization epsilon here.
        return self.net.eva.blocks[2].norm1

    def set_depth(self, depth):
        if depth != self.depth:
            raise ValueError(f"{self.arm} has fixed depth {self.depth}")
        return self

    def _encoded(self, ct):
        grid = self.net.down_projection(ct)
        x, rope, _ = self.net.eva._pos_embed(grid.flatten(2).transpose(1, 2).contiguous())
        endpoints = (5, 9, 13) if self.depth == 16 else (3, 9, 11)
        mids = []
        for original, block in zip(self.order, self.net.eva.blocks):
            x = block(x, rope=rope)
            if original in endpoints:
                mids.append(x)
        return (*mids, self.net.eva.norm(x)), grid.shape[2:]

    def encode_phases(self, ct):
        return self._encoded(ct)[0]

    def encode(self, ct):
        return self.encode_phases(ct)[-1]

    def forward_joint(self, ct):
        states, grid = self._encoded(ct)
        x = states[-1]
        return self.up_projection(x.transpose(1, 2).reshape(x.shape[0], x.shape[2], *grid)), x

    def forward(self, ct):
        return self.forward_joint(ct)[0]


class LowRank(nn.Module):
    """Standard alpha/r=1, random input factor, zero output factor."""
    def __init__(self, in_features, out_features, ref):
        super().__init__()
        self.a = nn.Parameter(ref.new_empty(RANK, in_features))
        self.b = nn.Parameter(ref.new_zeros(out_features, RANK))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def delta(self):
        return self.b @ self.a


class StepLoRA(nn.Module):
    def __init__(self, block):
        super().__init__()
        a, m = block.attn, block.mlp
        split = all(isinstance(getattr(a, k + "_proj", None), nn.Linear) for k in ("q", "k", "v"))
        fused = isinstance(getattr(a, "qkv", None), nn.Linear)
        if not split and not fused:
            raise TypeError("The native attention exposes neither split nor fused QKV weights")
        self.split = split
        for k in ("q", "k", "v"):
            layer = getattr(a, k + "_proj") if split else a.qkv
            out = layer.out_features if split else layer.out_features // 3
            if not split and out * 3 != layer.out_features:
                raise ValueError("Unequal fused Q/K/V output widths")
            setattr(self, k, LowRank(layer.in_features, out, layer.weight))
        self.proj = LowRank(a.proj.in_features, a.proj.out_features, a.proj.weight)
        self.fc2 = LowRank(m.fc2.in_features, m.fc2.out_features, m.fc2.weight)

    def forward(self, block, x, rope, affines, width, eps):
        # Merge a differentiable rank-r update into each frozen projection for this call only.
        # Native EVA applies its original projections, RoPE, SDPA, LayerScale and SwiGLU.
        if self.split:
            overrides = {f"attn.{k}_proj.weight": getattr(block.attn, k + "_proj").weight + getattr(self, k).delta()
                         for k in ("q", "k", "v")}
        else:
            combined = torch.cat((self.q.delta(), self.k.delta(), self.v.delta()), dim=0)
            overrides = {"attn.qkv.weight": block.attn.qkv.weight + combined}
        overrides["attn.proj.weight"] = block.attn.proj.weight + self.proj.delta()
        overrides["mlp.fc2.weight"] = block.mlp.fc2.weight + self.fc2.delta()
        return torch.func.functional_call(block, overrides, (x, rope, affines, width, eps), strict=False)


class Elastic(historical.PhaseODE):
    def __init__(self, native, arm):
        super().__init__(native)
        self.arm = arm
        self.lora = nn.ModuleList()
        self.set_depth(16)

    def set_depth(self, depth):
        if depth not in DEPTHS:
            raise ValueError(f"E1 elastic depths are 8, 10 and 16, got {depth}")
        super().set_depth(depth)
        if hasattr(self, "arm"):
            self.logical_steps = steps(self.arm, depth)
            counts = Counter(layer_order(self.arm, depth)[2:-2])
            self.body_visits = tuple(counts[i] for i in CORE)
        return self

    def attach_adapters(self):
        self.requires_grad_(False)
        full = steps("S1f", 16)
        for phase in full:
            for group in phase:
                for source, _, slot in group:
                    if slot != len(self.lora):
                        raise RuntimeError("Invalid full-depth adapter indexing")
                    p, j = SLOTS[source]
                    self.lora.append(StepLoRA(self.generators[p][j]))
        self.norms.requires_grad_(True)
        self.up_projection.requires_grad_(True)

    def install_gradient_scaling(self):
        if self.arm not in ("S1", "S1c") or hasattr(self, "_body_grad_handles"):
            return
        self._body_grad_handles = []
        for source, (p, j) in enumerate(SLOTS):
            def divide_by_visits(gradient, source=source):
                return gradient / self.body_visits[source]
            for par in self.generators[p][j].parameters():
                self._body_grad_handles.append(par.register_hook(divide_by_visits))

    def _encoded(self, ct):
        if self.arm == "S1":
            return super()._encoded(ct)
        patch = self.down_projection(ct)
        x, rope, _ = self.position._pos_embed(patch.flatten(2).transpose(1, 2).contiguous())
        for block in self.prelude:
            x = block(x, rope=rope)
        phase_ends = []
        offset = 0
        for p, (groups, horizon, bridge) in enumerate(zip(self.logical_steps, historical.HORIZONS, self.bridges)):
            phase_entry = x
            n = len(groups)
            beta = horizon / n
            for k, group in enumerate(groups):
                start = x
                x = x + self.eta[p].to(x.dtype) * (phase_entry - x)
                for source, norm_coordinate, slot in group:
                    pi, j = SLOTS[source]
                    block = self.generators[pi][j]
                    affines = self.norms.affine(p, norm_coordinate)
                    if self.arm == "S1f":
                        x = self.lora[slot](block, x, rope, affines, self.norms.width, self.norms.eps)
                    else:
                        x = block(x, rope, affines, self.norms.width, self.norms.eps)
                residual = x - start
                base = x if beta == 1 else start + beta * residual
                damping = historical._sample(self.delta, offset, historical._coordinates(k, n, horizon)).tanh()
                x = base + (beta * damping).to(residual.dtype) * residual
            offset += horizon
            phase_ends.append(x)
            x = bridge(x)
        for block in self.coda:
            x = block(x, rope=rope)
        return (*phase_ends, self.position.norm(x)), patch.shape[2:]

    def forward_joint(self, ct):
        states, grid = self._encoded(ct)
        x = states[-1]
        return self.up_projection(x.transpose(1, 2).reshape(x.shape[0], x.shape[2], *grid)), x


def official():
    native = foundation.load_model()
    native.eva.grad_checkpointing = False
    for block in native.eva.blocks:
        block.attn.fused_attn = True
    return native


def alignment_model(arm, teacher):
    """Student parameters are independent of the teacher. Historical alignment had no 1/r hooks."""
    if arm == "S1c":
        return Elastic(teacher, arm)
    if arm == "S2a":
        return Dense(copy.deepcopy(teacher), arm)
    raise ValueError("Only S2a and S1c receive a new alignment")


def encoder_state(model):
    return {n: t for n, t in model.state_dict().items()
            if not n.startswith(("up_projection.", "net.up_projection."))}


def _load_encoder(model, arm, path, architecture):
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        if (meta.get("architecture") != architecture or meta.get("steps") != "1000"
                or meta.get("global_batch") != "16" or meta.get("decoder") != "excluded"
                or meta.get("teacher") != str(foundation.WEIGHTS)):
            raise ValueError(f"{arm} alignment metadata mismatch at {path}: {meta}")
        required, actual = set(encoder_state(model)), set(source.keys())
        if required != actual:
            raise ValueError(f"{arm} alignment keys mismatch: missing={sorted(required-actual)}, extra={sorted(actual-required)}")
        state = model.state_dict()
        for name in required:
            tensor = source.get_tensor(name)
            if state[name].shape != tensor.shape or state[name].dtype != tensor.dtype:
                raise ValueError(f"{arm} alignment tensor mismatch at {name}")
            state[name] = tensor
        model.load_state_dict(state, strict=True)


def build(arm, device, initialization=True):
    if arm not in ARMS:
        raise ValueError(f"Expected one of {ARMS}, got {arm}")
    native = official()
    model = Elastic(native, arm) if arm in ELASTIC else Dense(native, arm)
    if initialization and arm in ("S1", "S1f"):
        _load_encoder(model, arm, historical.ALIGNED, "PhaseODE-[3,6,9,11]")
    if initialization and arm in ("S2a", "S1c"):
        _load_encoder(model, arm, arm_directory(arm) / "aligned.safetensors", arm)
    if arm == "S1f":
        model.attach_adapters()
    model = model.to(device)
    if arm in ("S1", "S1c"):
        model.install_gradient_scaling()
    return model


def encoder_tokens(model, ct):
    return model.encode(ct)


def forward_joint(model, ct):
    return model.forward_joint(ct)


def set_depth(model, arm, depth):
    if model.arm != arm:
        raise ValueError(f"Arm/model mismatch: {arm}/{model.arm}")
    return model.set_depth(depth)


def _family(name):
    if name.startswith("net."):
        name = name[4:]
    if name.startswith("up_projection."):
        return "decoder"
    if name.startswith("down_projection."):
        return "stem"
    if name.startswith("eva.blocks."):
        return "native_blocks"
    if name.startswith("eva."):
        return "position_final_norm"
    token = name.split(".", 1)[0]
    return {"position": "position_final_norm", "norms": "logical_norms", "delta": "damping",
            "eta": "anchor_injection", "generators": "shared_bodies"}.get(token, token)


def parameter_groups(model):
    groups = {}
    for name, param in model.named_parameters():
        group = groups.setdefault(_family(name), {"trainable": 0, "frozen": 0, "trainable_names": [], "frozen_names": []})
        flag = "trainable" if param.requires_grad else "frozen"
        group[flag] += param.numel()
        group[flag + "_names"].append(name)
    trainable = sum(v["trainable"] for v in groups.values())
    frozen = sum(v["frozen"] for v in groups.values())
    visits = getattr(model, "body_visits", ())
    hooked = hasattr(model, "_body_grad_handles")
    return {"arm": model.arm, "total": trainable + frozen, "trainable": trainable,
            "frozen": frozen, "groups": groups, "active_depth": model.depth,
            "supervised_block_order": list(layer_order(model.arm, 8 if model.arm in ("S2", "S2a") else 16)),
            "shared_body_visits": dict(zip(map(str, CORE), visits)),
            "parameter_gradient_factors": {str(i): 1 / v for i, v in zip(CORE, visits)} if hooked else {},
            "registered_leaf_hooks": len(model._body_grad_handles) if hooked else 0,
            "adapter_projections": ["q", "k", "v", "proj", "fc2"] if model.arm == "S1f" else [],
            "adapter_logical_steps": len(model.lora) if model.arm == "S1f" else 0}
