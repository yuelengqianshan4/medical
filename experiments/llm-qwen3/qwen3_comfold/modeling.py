"""Two-visit Qwen3 blocks with Concertina routing and native attention/cache handling."""

import copy
from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import create_causal_mask

from .topology import NORMS, PROJECTIONS, verify_schema


class _Step:
    value = 0


class StepRMSNorm(nn.Module):
    """Scale in FP32 before casting. A singleton always uses its own scale."""

    def __init__(self, norms):
        super().__init__()
        self.eps = norms[0].variance_epsilon
        weights = [nn.Parameter(norm.weight.detach().clone()) for norm in norms]
        self.weight = nn.ParameterList(weights) if len(weights) == 2 else weights[0]

    def forward(self, x):
        scale = self.weight[_Step.value] if isinstance(self.weight, nn.ParameterList) else self.weight
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (scale.float() * y).to(x.dtype)


class FoldedLinear(nn.Module):
    def __init__(self, base, ranks, gate):
        super().__init__()
        self.base = base
        self.gate = gate
        self.d0 = False
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        zeros = base.weight.new_zeros
        out_dim, in_dim = base.weight.shape
        for step, rank in enumerate(ranks):
            if rank:
                self.A[str(step)] = nn.Parameter(zeros(rank, in_dim))
                self.B[str(step)] = nn.Parameter(zeros(out_dim, rank))
        if gate:
            self.Wg = nn.ParameterList()
            self.gb = nn.ParameterList()
            for step in range(2):
                self.Wg.append(nn.Parameter(zeros(in_dim, 2)))
                bias = zeros(2)
                bias[step] = 8
                self.gb.append(nn.Parameter(bias))

    def _correction(self, x, key):
        return (x @ self.A[key].t()) @ self.B[key].t()

    def forward(self, x):
        t = _Step.value
        if not self.gate:
            key = str(t)
            if key not in self.A:
                return self.base(x)
            if self.d0:
                return F.linear(x, self.base.weight + self.B[key] @ self.A[key])
            return self.base(x) + self._correction(x, key)

        out = self.base(x)
        logits = x @ self.Wg[t].to(x.dtype) + self.gb[t].to(x.dtype)
        g = torch.softmax(logits.float(), dim=-1).to(x.dtype)
        for key in self.A:
            k = int(key)
            out = out + g[..., k:k + 1] * self._correction(x, key)
        return out


class LoopBlock(nn.Module):
    def __init__(self, shared, layer_ids):
        super().__init__()
        self.shared = shared
        self.layer_ids = layer_ids
        self.attention_type = shared.attention_type
        self.checkpoint_pairs = False

    def visit(self, hidden_states, step, **kwargs):
        _Step.value = step
        self.shared.self_attn.layer_idx = self.layer_ids[step]
        return self.shared(hidden_states, **kwargs)

    def _pair(self, hidden_states, **kwargs):
        hidden_states = self.visit(hidden_states, 0, **kwargs)
        return self.visit(hidden_states, 1, **kwargs)

    def forward(self, hidden_states, **kwargs):
        if self.checkpoint_pairs and self.training and torch.is_grad_enabled():
            if kwargs.get("past_key_values") is not None:
                raise ValueError("pair checkpointing requires use_cache=False")
            return checkpoint(self._pair, hidden_states, use_reentrant=False, **kwargs)
        return self._pair(hidden_states, **kwargs)


class Passthrough(nn.Module):
    def __init__(self, attention_type):
        super().__init__()
        self.attention_type = attention_type

    def forward(self, hidden_states, **kwargs):
        return hidden_states


def set_checkpoint_pairs(model, enabled=True):
    if model.is_gradient_checkpointing:
        model.gradient_checkpointing_disable()
    for layer in model.model.layers:
        if isinstance(layer, LoopBlock):
            layer.checkpoint_pairs = enabled


def set_d0(model, enabled=True):
    """Form each active static matrix afresh on every visit."""
    if enabled and model.fold_spec.gated:
        raise ValueError("D0 requires a static model")
    for module in model.modules():
        if isinstance(module, FoldedLinear):
            module.d0 = enabled


def build_student(teacher, spec, *, checkpoint_pairs=False, d0=False):
    """Copy only the layers retained by the schedule. Conversion fills the zero factors."""
    if spec.arm == "T0":
        raise ValueError("T0 is the original teacher")
    originals = teacher.model.layers
    if len(originals) != spec.depth:
        raise ValueError("teacher depth and schedule disagree")
    student = copy.deepcopy(teacher, {id(originals): nn.ModuleList()})
    student.fold_spec = spec
    layers = student.model.layers
    for group in spec.groups:
        first = group[0]
        shared = copy.deepcopy(originals[first], {id(teacher.config): student.config})
        for path in NORMS:
            norms = [originals[i].get_submodule(path) for i in group]
            shared.set_submodule(path, StepRMSNorm(norms))
        if len(group) == 1:
            layers.append(shared)
            continue
        for module, name in PROJECTIONS:
            parent = getattr(shared, module)
            base = getattr(parent, name)
            setattr(parent, name, FoldedLinear(base, spec.ranks(first, name), spec.gated))
        layers.append(LoopBlock(shared, group))
        layers.append(Passthrough(originals[group[1]].attention_type))

    student.requires_grad_(True)
    student.train(teacher.training)
    set_checkpoint_pairs(student, checkpoint_pairs)
    set_d0(student, d0)
    verify_schema(student, spec, dtype=teacher.model.embed_tokens.weight.dtype)
    return student


def _decoders(model):
    for layer in model.model.layers:
        if isinstance(layer, LoopBlock):
            yield layer.shared, True
        elif not isinstance(layer, Passthrough):
            yield layer, False


@contextmanager
def trace_visits(model):
    """Collect actual (logical layer, local step) entries, including backward replay."""
    events = []
    handles = []
    try:
        for decoder, paired in _decoders(model):
            def record(module, inputs, paired=paired):
                events.append((module.self_attn.layer_idx, _Step.value if paired else 0))

            handles.append(decoder.register_forward_pre_hook(record))
        yield events
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def visit_states(model, input_ids, attention_mask=None):
    """Return the embedding and every true decoder output before the final norm."""
    states = []

    def capture(module, inputs, output):
        if not states:
            states.append(inputs[0])
        states.append(output)

    handles = [decoder.register_forward_hook(capture) for decoder, _ in _decoders(model)]
    try:
        model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return states


@torch.no_grad()
def run_visits(model, hidden_states, layer_ids, attention_mask=None):
    """Run the specified original layer IDs from a fixed input, including split pairs."""
    backbone = model.model
    cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device)
    position_ids = cache_position.unsqueeze(0)
    mask = create_causal_mask(config=model.config, input_embeds=hidden_states,
                              attention_mask=attention_mask, cache_position=cache_position,
                              past_key_values=None, position_ids=position_ids)
    kwargs = dict(attention_mask=mask, cache_position=cache_position, position_ids=position_ids,
                  position_embeddings=backbone.rotary_emb(hidden_states, position_ids),
                  past_key_values=None, use_cache=False)
    for i in layer_ids:
        layer = backbone.layers[i]
        if isinstance(layer, Passthrough):
            hidden_states = backbone.layers[i - 1].visit(hidden_states, 1, **kwargs)
        elif isinstance(layer, LoopBlock):
            hidden_states = layer.visit(hidden_states, 0, **kwargs)
        else:
            hidden_states = layer(hidden_states, **kwargs)
    return hidden_states


@torch.no_grad()
def norm_drift(teacher, student, input_ids):
    """Isolate BF16 scale ordering at Step 0 on the same teacher activations."""
    rows = []

    def compare(layer_id, name, target, step):
        def measure(native, args, y):
            _Step.value = step
            scale = target.weight[step] if isinstance(target.weight, nn.ParameterList) else target.weight
            if not torch.equal(scale, native.weight) or y.dtype != torch.bfloat16:
                raise ValueError("norm drift requires matching Step-0 scales and BF16 inputs")
            delta = target(args[0]).float() - y.float()
            rows.append(dict(layer_id=layer_id, norm=name, max_abs=float(delta.abs().max()),
                             relative_l2=float(delta.norm() / y.float().norm().clamp_min(1e-30))))
        return measure

    with ExitStack() as stack:
        stack.callback(setattr, _Step, "value", _Step.value)
        for group in student.fold_spec.groups:
            block = student.model.layers[group[0]]
            decoder = block.shared if len(group) == 2 else block
            for step, i in enumerate(group):
                for name in NORMS:
                    source = teacher.model.layers[i].get_submodule(name)
                    hook = compare(i, name, decoder.get_submodule(name), step)
                    stack.enter_context(source.register_forward_hook(hook))
        final = compare(None, "model.norm", student.model.norm, 0)
        stack.enter_context(teacher.model.norm.register_forward_hook(final))
        teacher.model(input_ids=input_ids.to(teacher.device), use_cache=False)
    return rows
