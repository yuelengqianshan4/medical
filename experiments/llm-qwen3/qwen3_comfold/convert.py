"""CPU conversion and isolated Pre-LN writeback diagnostics for Qwen3."""

from contextlib import ExitStack
import math

import torch
from torch.nn import functional as F

from .modeling import build_student, run_visits
from .moments import SPACES
from .solver import parallel_factors, solve_pair, waterfill, waterfill_scores
from .topology import ledger, make_spec, projection_shapes


_NATIVE = {"A-S", "A-G", "A-S-32", "A-G-32"}
_ANCHORS = _NATIVE | {"A-S-FP64", "B1", "B5"}


def _fold_space(teacher, spec, moments, pair, space, student, result):
    i, j = pair
    key = space[0][1]
    hs = None if moments is None else (moments[i, key], moments[j, key])
    anchor = spec.arm in _ANCHORS
    if anchor or spec.arm.startswith("I-"):
        factors = None
        center_chol = None
    else:
        if hs is None:
            raise ValueError(f"{spec.arm} requires calibrated teacher moments")
        factors = parallel_factors(hs, pooled=spec.arm.startswith(("P-", "PO-")))
        center_chol = (torch.linalg.cholesky(hs[0].double() + hs[1].double())
                       if spec.arm == "PO-G" else None)

    for module, name in space:
        path = f"{module}.{name}"
        w0, w1 = (teacher.model.layers[idx].get_submodule(path).weight for idx in pair)
        if student is None:
            result[i, name] = waterfill_scores(w0, w1, factors)
            continue

        ranks = spec.ranks(i, name)
        core, branches, audit = solve_pair(
            w0, w1, ranks, factors, anchor=anchor, native=spec.arm in _NATIVE,
            gated=spec.gated, anchor_audit=spec.arm in {"J-S", "J-G"},
            calibration=hs if anchor or spec.arm.startswith(("I-", "P-", "PO-")) else None,
            center_chol=center_chol,
        )
        target = student.model.layers[i].shared.get_submodule(path)
        target.base.weight.copy_(core)
        for visit, (a, b) in branches.items():
            target.A[str(visit)].copy_(a)
            target.B[str(visit)].copy_(b)
        result.append(dict(start=i, name=name, **audit))


def _allocate(teacher, spec, moments):
    # First pass retains only spectra. Recompute the selected vectors one space at a time.
    scores = {}
    for pair in spec.groups:
        for space in SPACES:
            _fold_space(teacher, spec, moments, pair, space, None, scores)
    shapes = projection_shapes(teacher.config)
    costs = {key: sum(shapes[key[1]]) for key in scores}
    budget = sum(cost * min(spec.rank or 64, len(scores[key])) for key, cost in costs.items())
    ranks = waterfill(scores, costs, budget)
    return make_spec("J-WF", spec.depth, rank_map=ranks)


@torch.no_grad()
@torch.autocast("cpu", enabled=False)
def convert(teacher, spec, moments=None, *, checkpoint_pairs=False, d0=False):
    """Build one student from CPU weights. Only the active space is promoted to FP64."""
    if teacher.model.embed_tokens.weight.device.type != "cpu":
        raise ValueError("move the teacher to CPU for conversion")
    if spec.arm == "J-WF" and not spec.rank_map:
        spec = _allocate(teacher, spec, moments)
    audit = dict(arm=spec.arm, projections=[], rank_map=spec.to_dict()["rank_map"],
                 adapter_scalars=ledger(spec, teacher.config)["adapter_parameters"])
    if spec.arm == "T0":
        return teacher, audit
    student = build_student(teacher, spec, checkpoint_pairs=checkpoint_pairs, d0=d0)
    for pair in spec.groups:
        if len(pair) == 2:
            for space in SPACES:
                _fold_space(teacher, spec, moments, pair, space, student, audit["projections"])
    return student, audit


_WRITEBACKS = (("self_attn.o_proj", "input_layernorm"),
               ("mlp.down_proj", "post_attention_layernorm"))


def _probe_pair(teacher, iso_student, pair, hidden, stats):
    """Replay the pair with one altered writeback, retaining all intervening teacher maps."""
    i, j = pair
    first, second = (teacher.model.layers[k] for k in pair)
    taps = {}
    with ExitStack() as stack:
        for paths in _WRITEBACKS:
            for path in paths:
                def capture(module, args, key=path):
                    taps[key] = args[0]
                stack.enter_context(second.get_submodule(path).register_forward_pre_hook(capture))
        output = run_visits(teacher, hidden, pair)
        clean = taps.copy()

        for path, norm in _WRITEBACKS:
            proj = first.get_submodule(path)
            w1 = second.get_submodule(path).weight.float()
            folded = iso_student.model.layers[i].shared.get_submodule(path)
            # T = D - (Delta1 - Delta0), using a common tail for both writebacks.
            tail = w1 - proj.weight.float()
            for key in folded.A:
                tail.addmm_(folded.B[key].float(), folded.A[key].float(),
                            alpha=1 if key == "0" else -1)

            def perturb(module, args, out):
                return (out.float() + 0.5 * F.linear(args[0].float(), tail)).to(out.dtype)

            with proj.register_forward_hook(perturb):
                run_visits(teacher, hidden, pair)

            # The residual entering the second writeback includes propagation through
            # the intervening teacher MLP (O probe) or attention (Down probe).
            dh = taps[norm].float() - clean[norm].float()
            z, z_new = clean[path].float(), taps[path].float()
            v = F.linear(z, tail)
            m1 = w1 - 0.5 * tail
            gu = 2 * (dh + F.linear(z_new - z, m1))
            error = dh + F.linear(z_new, m1) - F.linear(z, w1)
            terms = (gu.square(), v.square(), gu * v, error.square())
            totals = torch.stack([x.sum(dtype=torch.float64) for x in terms])
            index = i, path.split(".")[-1]
            stats[index] = stats.get(index, 0) + totals
    return output


@torch.no_grad()
def preln_cancellation(teacher, iso_student, batches):
    """Compare propagated first and direct second perturbations on unpadded input IDs."""
    spec = iso_student.fold_spec
    if spec.arm not in {"I-S", "I-B"}:
        raise ValueError("Pre-LN cancellation requires the static isotropic student")
    if teacher.training:
        raise ValueError("run the writeback probe with teacher.eval()")
    stats = {}
    embed = teacher.model.embed_tokens
    for ids in batches:
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        hidden = embed(ids.to(embed.weight.device))
        for pair in spec.groups:
            hidden = _probe_pair(teacher, iso_student, pair, hidden, stats)

    rows = []
    for (start, name), totals in stats.items():
        a, b, cross, error = totals.tolist()
        gamma = math.sqrt(a / b) if b else None
        rho = cross / math.sqrt(a * b) if a and b else None
        predicted = (1 + gamma**2 - 2 * cross / b) / 4 if b else None
        rows.append(dict(start=start, name=name, gamma=gamma, rho_G=rho,
                         predicted_ratio=predicted, observed_ratio=error / b if b else None))
    return rows
