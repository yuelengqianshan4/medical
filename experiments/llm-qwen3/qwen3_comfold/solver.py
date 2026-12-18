"""Two-visit projection solvers and discrete rank allocation."""

from collections import Counter
import heapq
import math

import torch


def top_left(y, k):
    """Leading left singular vectors and the complete squared spectrum, as in com_loop/fold.py."""
    if y.shape[0] <= y.shape[1]:
        ev, v = torch.linalg.eigh(y @ y.T)
        u = v[:, -k:]
    else:
        ev, v = torch.linalg.eigh(y.T @ y)
        u = (y @ v[:, -k:]) / ev[-k:].clamp_min(1e-24).sqrt()
    return u.flip(1).contiguous(), ev.flip(0).clamp_min(0)


def parallel_factors(hs, *, pooled=False):
    """Return H0, H1, chol(H0+H1), chol(H0:H1) for one regularized space."""
    h0, h1 = (h.double() for h in hs)
    if pooled:
        h = (h0 + h1) * 0.5
        return h, h, None, torch.linalg.cholesky(0.5 * h)
    chol = torch.linalg.cholesky(h0 + h1)
    f0 = h1 @ torch.cholesky_solve(torch.linalg.cholesky(h0), chol)
    f1 = h0 @ torch.cholesky_solve(torch.linalg.cholesky(h1), chol)
    lp = torch.linalg.cholesky(f0 @ f0.T + f1 @ f1.T)
    return h0, h1, chol, lp


def _energy(x, h=None):
    return float(x.square().sum() if h is None else ((x @ h) * x).sum())


def _relative(x, reference):
    return float((x - reference).norm() / reference.norm().clamp_min(1e-30))


def _native(delta, k):
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    root = s[:k].sqrt()
    a = (root[:, None] * vh[:k]).contiguous()
    b = (u[:, :k] * root).contiguous()
    return a, b


def _balance(a, b):
    """Reciprocal rescaling preserves BA and equalizes per-component norms."""
    aa, bb = a.norm(dim=1), b.norm(dim=0)
    scale = torch.where(aa > 0, (bb / aa).sqrt(), 1)
    left, right = a * scale[:, None], b / scale
    right[:, aa == 0] = 0
    product_rel = _relative(right.float() @ left.float(), b @ a)
    norms_a = left.float().double().norm(dim=1)
    norms_b = right.float().double().norm(dim=0)
    norm_rel = float(((norms_a - norms_b).abs() / norms_b.clamp_min(1e-30)).max())
    if not (product_rel < 1e-6 and norm_rel < 1e-6):
        raise ArithmeticError(f"FP32 factor errors: product={product_rel}, norms={norm_rel}")
    return (left, right), product_rel, norm_rel


def _products(branches, dtype):
    """Exact products of stored factors, excluding activation and GEMM rounding."""
    def product(i):
        if i not in branches:
            return 0
        a, b = branches[i]
        return b.to(dtype).double() @ a.to(dtype).double()
    return product(0), product(1)


@torch.no_grad()
def solve_pair(w0, w1, ranks, factors=None, *, anchor=False, native=False,
               gated=False, anchor_audit=False, calibration=None, center_chol=None):
    """Return core, {visit: (A,B)} and projection audit. None denotes isotropic geometry."""
    k = sum(ranks)
    if not 1 <= k <= min(w0.shape) or ranks[0] not in (0, k // 2):
        raise ValueError(f"invalid one-sided or alternating ranks {ranks} for {tuple(w0.shape)}")
    if (native or anchor) and ranks[0]:
        raise ValueError("an anchored first visit cannot have an adapter")
    dtype = w0.dtype
    h0, h1, chol, lp = factors or (None, None, None, None)
    d = w1.double() - w0.double()
    audit = dict(ranks=list(ranks), storage_dtype=str(dtype))
    if native:
        anchor = True
        delta = (w1 - w0).float()
        a, b = _native(delta, k)
        branches = {1: (a, b)}
        z = b.double() @ a.double()
        promoted = w1.float() - w0.float()
        ap, bp = _native(promoted, k) if not torch.equal(delta, promoted) else (a, b)
        native_product = b.to(dtype).float() @ a.to(dtype).float()
        promoted_product = bp.to(dtype).float() @ ap.to(dtype).float()
        audit.update(subtraction_rel=_relative(delta, promoted),
                     subtraction_product_rel=_relative(native_product, promoted_product))
    else:
        # Use the identical unweighted truncation for the FP64 anchor and Iso-CoM.
        u, sq = top_left(d if lp is None or anchor else d @ lp, k)
        if lp is None:
            sq *= 0.5
        a = u.T @ d
        z = u @ a
        if ranks[0]:
            # Visit zero takes the negative even (one-based) components.
            parts = {0: (a[1::2], -u[:, 1::2]), 1: (a[::2], u[:, ::2])}
        else:
            parts = {1: (a, u)}
        branches = {}
        audit.update(balance_product_rel=0., rank_l2_rel=0.)
        for visit, (a, b) in parts.items():
            branches[visit], rel, mismatch = _balance(a, b)
            audit["balance_product_rel"] = max(audit["balance_product_rel"], rel)
            audit["rank_l2_rel"] = max(audit["rank_l2_rel"], mismatch)

    m0 = w0.double()
    if not anchor:
        residual = d - z
        if center_chol is not None:
            _, h1_cal = (h.double() for h in calibration)
            offset = torch.cholesky_solve((residual @ h1_cal).T, center_chol).T
        else:
            offset = (0.5 * residual if chol is None else
                      torch.cholesky_solve((residual @ h1).T, chol).T)
        m0 = m0 + offset
    d0, d1 = _products(branches, torch.float64)
    core = m0 - d0
    e0, e1 = core + d0 - w0.double(), core + d1 - w1.double()
    risk = _energy(e0, h0) + _energy(e1, h1)
    local = risk
    if calibration is not None:
        h0, h1 = (h.double() for h in calibration)
        local = _energy(e0, h0) + _energy(e1, h1)
    audit.update(weighted_residual=risk, local_risk=local,
                 split_rel=max(_relative(core + d0, m0), _relative(core + d1, m0 + z)))
    if not anchor and center_chol is None:
        tail = float(sq[k:].sum())
        gap = abs(risk - tail) / max(float(sq.sum()), 1e-30)
        if not gap < 1e-7:
            raise ArithmeticError(f"FP64 relative residual gap {gap} exceeds tolerance")
        audit.update(spectral_tail=tail, relative_gap=gap)
        if anchor_audit:
            unweighted, _ = top_left(d, k)
            r = d - unweighted @ (unweighted.T @ d)
            anchored = _energy(r, h1)
            subspace = _energy(r @ lp) if lp is not None else 0.5 * _energy(r)
            audit.update(anchor_risk=anchored, anchoring_penalty=anchored - subspace,
                         subspace_penalty=subspace - tail)
    else:
        audit["anchor_risk"] = local

    cast_core = core.to(dtype).double()
    c0, c1 = _products(branches, dtype)
    audit["cast_static_rel"] = max(_relative(cast_core + c0, m0),
                                   _relative(cast_core + c1, m0 + z))
    if gated:
        eps = 1 / (1 + math.exp(8.))
        movement = eps * (d1 - d0)
        gate_risk = _energy(e0 + movement, h0) + _energy(e1 - movement, h1)
        own, cross = torch.tensor([8., 0.]).softmax(0).to(dtype).tolist()
        g0, g1 = m0 + eps * z, m0 + (1 - eps) * z
        audit.update(gate_epsilon=eps, gate_risk=gate_risk, gate_penalty=gate_risk - local,
                     gate_split_rel=max(_relative(core + d0 + movement, g0),
                                        _relative(core + d1 - movement, g1)),
                     cast_gate_rel=max(_relative(cast_core + own * c0 + cross * c1, g0),
                                       _relative(cast_core + cross * c0 + own * c1, g1)))
        if not anchor:
            audit["gate_formula_penalty"] = eps**2 * (_energy(z, h0) + _energy(z, h1))
    return core, branches, audit


def waterfill_scores(w0, w1, factors):
    """Marginal energy saved by each component, relative to mean teacher energy."""
    h0, h1, _, lp = factors
    w0, w1 = w0.double(), w1.double()
    energy = 0.5 * (_energy(w0, h0) + _energy(w1, h1))
    y = (w1 - w0) @ lp
    gram = y @ y.T if y.shape[0] <= y.shape[1] else y.T @ y
    sq = torch.linalg.eigvalsh(gram).flip(0).clamp_min_(0)
    return sq[:512] / energy


def _reachable(remainder, capacity):
    """Bounded subset sum. Bit j marks reachability of j cost units."""
    if remainder < 0:
        return False
    bits = 1
    mask = (1 << (remainder + 1)) - 1
    for cost, available in capacity.items():
        n = min(available, remainder // cost)
        chunk = 1
        while n:
            take = min(n, chunk)
            bits |= (bits << (take * cost)) & mask
            if bits >> remainder:
                return True
            n -= take
            chunk *= 2
    return bool(bits >> remainder)


def waterfill(scores, costs, budget=66_060_288, *, minimum=8, maximum=512):
    """Buy the largest energy-per-scalar gains that preserve exact budget reachability."""
    unit = math.gcd(*costs.values())  # 512 on Qwen3-4B, with costs 7/13/24.
    remaining, spare = divmod(budget - minimum * sum(costs.values()), unit)
    ranks, limits, capacity, heap = {}, {}, Counter(), []

    def offer(key):
        k = ranks[key]
        if k < limits[key]:
            heapq.heappush(heap, (-float(scores[key][k]) / costs[key], key))

    for key, cost in costs.items():
        ranks[key], limits[key] = minimum, min(maximum, len(scores[key]))
        if limits[key] < minimum:
            raise ValueError(f"{key} has fewer than {minimum} components")
        capacity[cost // unit] += limits[key] - minimum
        offer(key)
    if spare or not _reachable(remaining, capacity):
        raise ValueError(f"unreachable rank budget {budget}")
    while remaining:
        _, key = heapq.heappop(heap)
        cost = costs[key] // unit
        capacity[cost] -= 1
        if _reachable(remaining - cost, capacity):
            ranks[key] += 1
            remaining -= cost
            offer(key)
    if sum(ranks[key] * cost for key, cost in costs.items()) != budget:
        raise ArithmeticError("rank map and adapter budget disagree")
    return ranks
