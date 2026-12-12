"""Unscaled, bridge-free Clean backbone and the separately fitted pre-Coda gate."""
import numpy as np
import torch
from torch import nn

from clean_models import ElasticLoopClean, subset_rope


class PreCodaGateV2(nn.Module):
    def __init__(self, width=864):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.detector = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 16))
        self.head = nn.Linear(80, 3)

    def pooled_features(self, h6):
        scores = self.detector(self.norm(h6.detach()))
        # One sorted top-128 reduction supplies the three nested top-k means.
        top = scores.topk(min(128, scores.shape[1]), dim=1, sorted=True).values
        return torch.cat((scores.amax(1), top[:, :8].mean(1), top[:, :32].mean(1),
                          top.mean(1), scores.mean(1)), dim=-1)

    def forward(self, h6):
        return self.head(self.pooled_features(h6))


def route_scores(logits):
    fg, mass, hard = logits.float().sigmoid().unbind(dim=-1)
    return torch.maximum(fg, mass), (mass + hard) * .5


def select_thresholds(p_non_bg, has_fg, has_mass, *, core=False):
    """Highest admissible skip threshold under both empirical recall constraints."""
    def array(x, dtype):
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        return np.asarray(x, dtype=dtype)
    scores = array(p_non_bg, float)
    fg, mass = array(has_fg, bool), array(has_mass, bool)
    if (scores.ndim != 1 or fg.shape != scores.shape or mass.shape != scores.shape
            or not fg.any() or not mass.any() or (not core and np.any(mass & ~fg))
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Invalid calibration probabilities or foreground/mass cohorts")

    def bound(mask, recall):
        allowed = int(mask.sum()) * (1000 - recall) // 1000
        return np.partition(scores[mask], allowed)[allowed]
    fg_target, mass_target = (990, 992) if core else (995, 998)
    return float(min(.50, bound(fg, fg_target), bound(mass, mass_target)))


class ElasticLoopV2(ElasticLoopClean):
    shared_core_grad_divisor = 1

    def __init__(self, native, use_cycle_bridges=False):
        if use_cycle_bridges:
            raise ValueError("Iteration 2 requires the bridge-free Stage-I model")
        super().__init__(native, use_cycle_bridges=False)
        self.gate = PreCodaGateV2(self.norms.width)

    def route_state(self, state, ids, shallow_depth=8, out_channels=None):
        if shallow_depth not in (8, 12):
            raise ValueError("The shallow exit must be L8 or L12")
        h6, rope, grid = state
        n = h6.shape[0]
        channels = self.up_projection.decode[-1].out_channels if out_channels is None else out_channels
        output = None
        for tier, depth in ((1, shallow_depth), (2, 16)):
            index = torch.where(ids == tier)[0]
            if index.numel() == n:
                return self.finish(h6, rope, grid, depth)[:, :channels]
            if index.numel():
                pred = self.finish(h6.index_select(0, index), subset_rope(rope, index, n), grid, depth)
                if output is None:
                    output = pred.new_full((n, channels, *pred.shape[2:]), -8.)
                output.index_copy_(0, index, pred[:, :channels])
        if output is None:
            return h6.new_full((n, channels, *(8 * s for s in grid)), -8.)
        return output

    def route(self, ct, tau_bg, tau_deep, shallow_depth=8, out_channels=None):
        state = self.prefix(ct)
        keep, deep = route_scores(self.gate(state[0]))
        ids = (keep >= tau_bg).long() * (1 + (deep >= tau_deep).long())
        return self.route_state(state, ids, shallow_depth, out_channels), ids
