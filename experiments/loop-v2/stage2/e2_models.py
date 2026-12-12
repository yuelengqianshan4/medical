"""A genuinely prefix-nested, two-exit COLIPRI encoder initialized from Stage-1 alignment."""
from typing import NamedTuple

import torch

import e1_models


PREFIX = (0, 1, 3, 6, 9, 11, 14, 15)
SUFFIX = (3, 3, 3, 6, 9, 11, 11, 11)
VISITS = (4, 2, 2, 4)


class PrefixState(NamedTuple):
    tokens: torch.Tensor
    rope: torch.Tensor


def select_state(state, indices):
    """Select only continuation windows. The native 8,000-position RoPE table is shared."""
    if indices.ndim != 1 or indices.dtype != torch.long:
        raise ValueError("Resume indices must be a 1D LongTensor")
    rope = state.rope
    if rope.ndim >= 3 and rope.shape[0] != 1 and rope.shape[0] == state.tokens.shape[0]:
        rope = rope.index_select(0, indices)
    return PrefixState(state.tokens.index_select(0, indices), rope)


class Nested(torch.nn.Module):
    """Prelude, one visit per generator, and both coda blocks form the shared first eight."""
    def __init__(self, native):
        super().__init__()
        source = e1_models.historical.PhaseODE(native)
        # Preserve the aligned checkpoint's names without inheriting its non-nested depth switch.
        for name, child in source.named_children():
            self.add_module(name, child)
        for name, param in source.named_parameters(recurse=False):
            self.register_parameter(name, param)
        for name, buffer in source.named_buffers(recurse=False):
            self.register_buffer(name, buffer, persistent=name not in source._non_persistent_buffers_set)

    def _group(self, x, rope, phase, occurrence, anchor):
        generator = self.generators[phase]
        start = x
        x = x + self.eta[phase].to(x.dtype) * (anchor - x)
        for j, body in enumerate(generator):
            # Use the original L16 logical norm row for every generator occurrence exactly once.
            row = occurrence * len(generator) + j
            affine = self.norms.affine(phase, (row, row, 0.))
            x = body(x, rope, affine, self.norms.width, self.norms.eps)
        # The full 4/2/4 repetition horizon gives unit base step; inherited delta is differentiable.
        delta_offset = (0, 4, 6)[phase]
        return x + self.delta[delta_offset + occurrence].tanh().to(x.dtype) * (x - start)

    def prefix_state(self, ct):
        grid = self.down_projection(ct)
        x, rope, _ = self.position._pos_embed(grid.flatten(2).transpose(1, 2).contiguous())
        for block in self.prelude:
            x = block(x, rope=rope)
        for p, bridge in enumerate(self.bridges):
            x = bridge(self._group(x, rope, p, 0, x))
        for block in self.coda:
            x = block(x, rope=rope)
        return PrefixState(x, rope)

    def _continue_tokens(self, state):
        x, rope = state
        # The one retained post-coda residual is also the refinement anchor for every suffix group.
        anchor = x
        for p, count in enumerate(e1_models.historical.HORIZONS):
            for k in range(1, count):
                x = self._group(x, rope, p, k, anchor)
        return self.position.norm(x)

    def _decode(self, tokens):
        return self.up_projection(tokens.transpose(1, 2).reshape(tokens.shape[0], self.norms.width, 20, 20, 20))

    def shallow(self, ct):
        state = self.prefix_state(ct)
        return self._decode(self.position.norm(state.tokens)), state

    def continue_from(self, state):
        return self._decode(self._continue_tokens(state))

    def forward_joint(self, ct):
        state = self.prefix_state(ct)
        z8 = self.position.norm(state.tokens)
        z16 = self._continue_tokens(state)
        return self._decode(z8), self._decode(z16), z8, z16

    def encode(self, ct):
        return self._continue_tokens(self.prefix_state(ct))

    def forward(self, ct):
        # The unconditional deep baseline avoids the shallow decoder, shallow readout norm and gate.
        return self.continue_from(self.prefix_state(ct))

    def install_gradient_scaling(self):
        if hasattr(self, "_e2_grad_handles"):
            return
        self._e2_grad_handles = []
        for index, (p, j) in enumerate(e1_models.SLOTS):
            for param in self.generators[p][j].parameters():
                self._e2_grad_handles.append(param.register_hook(
                    lambda grad, count=VISITS[index]: grad / count))


def build(device, initialization=True):
    model = Nested(e1_models.official())
    if initialization:
        e1_models._load_encoder(model, "E2", e1_models.historical.ALIGNED, "PhaseODE-[3,6,9,11]")
    model = model.to(device)
    model.install_gradient_scaling()
    return model
