"""Next-token fidelity and teacher-input probes on ordered, unpadded packs."""

import math

import torch
from torch.nn import functional as F

from .modeling import run_visits, visit_states


def _batches(windows, mask, batch_size, device):
    if windows.ndim != 2 or not len(windows) or windows.size(1) < 2:
        raise ValueError("expected nonempty [windows, context + 1] token IDs")
    if mask is not None and mask.shape != windows[:, 1:].shape:
        raise ValueError("mask must align with the next-token targets")
    for start in range(0, len(windows), batch_size):
        rows = slice(start, start + batch_size)
        ids = windows[rows].to(device=device, dtype=torch.long)
        x, y = ids[:, :-1], ids[:, 1:]
        valid = (torch.ones_like(y, dtype=torch.bool) if mask is None
                 else mask[rows].to(device=device, dtype=torch.bool))
        yield x, y, valid


def _window_sums(t, s, y, valid, tile_rows):
    """Keep only a tile of FP32 log probabilities and one KL/NLL per target."""
    t, s = t.flatten(0, 1), s.flatten(0, 1)
    totals = s.new_zeros((len(s), 2), dtype=torch.float32)
    for start in range(0, len(s), tile_rows):
        rows = slice(start, start + tile_rows)
        log_t = F.log_softmax(t[rows].float(), dim=-1)
        log_s = F.log_softmax(s[rows].float(), dim=-1)
        totals[rows, 0] = F.kl_div(log_s, log_t, log_target=True, reduction="none").sum(-1)
        totals[rows, 1] = F.nll_loss(log_s, y.reshape(-1)[rows], reduction="none")
        del log_t, log_s
    sums = totals.view(*y.shape, 2).masked_fill_(~valid[..., None], 0).double().sum(1)
    return torch.cat((valid.sum(1, keepdim=True), sums), dim=1).tolist()


@torch.inference_mode()
def evaluate(teacher, student, windows, pack_ids, *, mask=None, batch_size=1, tile_rows=128):
    """Score [N,L+1] windows. Repeated pack IDs share one resampling unit.

    mask selects valid targets in windows[:, 1:]. All input tokens are context.
    """
    if len(pack_ids) != len(windows) or tile_rows <= 0:
        raise ValueError("expected one pack ID per window and a positive tile size")
    teacher.eval()
    student.eval()
    packs = {}
    if hasattr(pack_ids, "tolist"):
        pack_ids = pack_ids.tolist()
    keys = iter(pack_ids)
    for x, y, valid in _batches(windows, mask, batch_size, teacher.device):
        t = teacher(input_ids=x, use_cache=False).logits
        s = t if student is teacher else student(input_ids=x, use_cache=False).logits
        for tokens, kl, nll in _window_sums(t, s, y, valid, tile_rows):
            key = next(keys)
            row = packs.setdefault(key, dict(pack_id=key, tokens=0, kl_sum=0., nll_sum=0.))
            row["tokens"] += int(tokens)
            row["kl_sum"] += kl
            row["nll_sum"] += nll
        del t, s
    rows = [row for row in packs.values() if row["tokens"]]
    tokens = sum(row["tokens"] for row in rows)
    if not tokens:
        raise ValueError("no valid targets")
    kl = sum(row["kl_sum"] for row in rows) / tokens
    nll = sum(row["nll_sum"] for row in rows) / tokens
    return dict(kl=kl, nll=nll, ppl=math.exp(nll), tokens=tokens, packs=rows)


@torch.inference_mode()
def diagnostics(teacher, student, windows, *, mask=None, batch_size=1):
    """Measure fixed-window NMSE, native group NMSE and accumulated trajectory drift.

    Each local probe starts from the teacher state immediately before its first
    logical visit. Variance pools all valid output coordinates over the split.
    """
    teacher.eval()
    student.eval()
    depth = len(teacher.model.layers)
    fixed = tuple((i, i + 1) for i in range(0, depth, 2))
    native = (student.fold_spec.groups if hasattr(student, "fold_spec")
              else tuple((i,) for i in range(depth)))
    probes = tuple(dict.fromkeys((*fixed, *native)))
    device = teacher.device
    moments = torch.zeros(depth, 2, dtype=torch.float64, device=device)
    squared = torch.zeros(depth + len(probes), dtype=torch.float64, device=device)
    tokens = 0
    for x, _, valid in _batches(windows, mask, batch_size, device):
        t = visit_states(teacher, x)
        s = visit_states(student, x)
        tokens += int(valid.sum())
        weight = valid.unsqueeze(-1)
        for i in range(depth):
            target = t[i + 1].float()
            moments[i, 0] += (target * weight).sum(dtype=torch.float64)
            moments[i, 1] += (target.square() * weight).sum(dtype=torch.float64)
            squared[i] += ((s[i + 1].float() - target).square() * weight).sum(dtype=torch.float64)
        for j, ids in enumerate(probes, start=depth):
            pred = run_visits(student, t[ids[0]], ids)
            error = pred.float() - t[ids[-1] + 1].float()
            squared[j] += (error.square() * weight).sum(dtype=torch.float64)
        del t, s

    if not tokens:
        raise ValueError("no valid positions")
    n = tokens * teacher.config.hidden_size
    variance = (moments[:, 1] / n - (moments[:, 0] / n).square()).tolist()
    mse = (squared / n).tolist()

    def metric(ids, error):
        var = variance[ids[-1]]
        if var <= 0:
            raise ValueError(f"zero teacher variance at visit {ids[-1]}")
        return dict(layer_ids=list(ids), mse=error, rmse=math.sqrt(error),
                    teacher_variance=var, nmse=error / var)

    local = {ids: metric(ids, error) for ids, error in zip(probes, mse[depth:])}
    return dict(tokens=tokens, fixed_windows=[local[ids] for ids in fixed],
                max_fixed_nmse=max(local[ids]["nmse"] for ids in fixed),
                native_groups=[local[ids] for ids in native],
                drift=[metric((i,), mse[i]) for i in range(depth)])
