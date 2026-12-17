"""Paired resampling by pack or item, and the pre-registered Step-0 tests."""

import numpy as np
from scipy.stats import binomtest

from .eval_lmeval import BASE7

CONTRASTS = (("J-G", "A-G"), ("J-S", "A-S"), ("J-BG", "J-G"),
             ("B3", "B2"), ("B4", "B2"), ("B6", "B2"))
ENDPOINTS = (("c4", "kl"), ("wikitext2", "ppl"), ("base7", "macro"))


def _pairs(left, right, field):
    def index(rows):
        result = {row[field]: row for row in rows}
        if not result or len(result) != len(rows):
            raise ValueError(f"expected nonempty, unique {field} values")
        return result

    a, b = index(left), index(right)
    if a.keys() != b.keys():
        raise ValueError(f"unpaired {field} values")
    return [(a[key], b[key]) for key in a]


def _pack_pairs(left, right):
    pairs = _pairs(left, right, "pack_id")
    if len(pairs) < 2:
        raise ValueError("paired inference requires at least two independent packs")
    if any(a["tokens"] != b["tokens"] or a["tokens"] <= 0 for a, b in pairs):
        raise ValueError("paired pack target counts must agree and be positive")
    return pairs


def _result(a, b, boot, *, null=None, exact=None):
    difference = float(a - b)
    if exact is None:
        # Include ties even when an equivalent sum is rounded in a different order.
        exceed = np.count_nonzero(np.abs(null) >= abs(difference) * (1 - 1e-12))
        p = (1 + exceed) / (len(null) + 1)
    else:
        p = exact
    return dict(candidate_value=float(a), reference_value=float(b), difference=difference,
                ci95=np.percentile(boot, [2.5, 97.5]).tolist(), p=float(p))


def paired_distribution(candidate, reference, *, seed=17, draws=10_000):
    """Resample whole paired packs and compute candidate minus reference."""
    pairs = _pack_pairs(candidate["packs"], reference["packs"])
    tokens = np.array([a["tokens"] for a, _ in pairs], dtype=float)
    n = len(pairs)
    rng = np.random.default_rng(seed)
    indices = rng.integers(n, size=(draws, n))
    swap = rng.integers(2, size=(draws, n), dtype=bool)
    counts = tokens[indices].sum(axis=1)
    results = {}
    for name in ("kl", "nll"):
        a, b = np.array([[x[name + "_sum"], y[name + "_sum"]] for x, y in pairs], float).T
        point_a, point_b = a.sum() / tokens.sum(), b.sum() / tokens.sum()
        boot_a = a[indices].sum(axis=1) / counts
        boot_b = b[indices].sum(axis=1) / counts
        null_a = np.where(swap, b, a).sum(axis=1) / tokens.sum()
        null_b = np.where(swap, a, b).sum(axis=1) / tokens.sum()
        results[name] = _result(point_a, point_b, boot_a - boot_b, null=null_a - null_b)
        if name == "nll":
            results["ppl"] = _result(np.exp(point_a), np.exp(point_b),
                                     np.exp(boot_a) - np.exp(boot_b),
                                     null=np.exp(null_a) - np.exp(null_b))
    for metric in results.values():
        metric["n_packs"] = n
    return results


def kl_interaction(scores, *, seed=17, draws=10_000):
    """H4 KL interaction, with the same pack draw for all four arms."""
    base = scores["J-G"]["packs"]
    tokens = np.array([row["tokens"] for row in base], dtype=float)
    delta = np.array([row["kl_sum"] for row in base], dtype=float)
    for arm, sign in (("A-G", -1), ("J-S", -1), ("A-S", 1)):
        pairs = _pack_pairs(base, scores[arm]["packs"])
        delta += sign * np.array([b["kl_sum"] for _, b in pairs])
    idx = np.random.default_rng(seed).integers(len(base), size=(draws, len(base)))
    boot = delta[idx].sum(axis=1) / tokens[idx].sum(axis=1)
    return dict(n_packs=len(base), difference=float(delta.sum() / tokens.sum()),
                ci95=np.percentile(boot, [2.5, 97.5]).tolist())


def paired_accuracy(candidate, reference, *, seed=17, draws=10_000):
    """Exact two-sided McNemar per task, stratified paired inference for raw macro."""
    tasks = {}
    if candidate.get("revisions") != reference.get("revisions"):
        raise ValueError("paired task dataset revisions must match")
    left, right = candidate["tasks"], reference["tasks"]
    if not left or left.keys() != right.keys():
        raise ValueError("paired task sets must agree")
    rng = np.random.default_rng(seed)
    macro_boot = np.zeros(draws)
    macro_null = np.zeros(draws)
    for task in sorted(left):
        pairs = _pairs(left[task]["items"], right[task]["items"], "item_id")
        a, b = np.array([[x["acc"], y["acc"]] for x, y in pairs], dtype=float).T
        if not np.isin([a, b], [0, 1]).all():
            raise ValueError("expected binary item outcomes")
        n = len(pairs)
        wins, losses = int((a > b).sum()), int((a < b).sum())
        discordant = wins + losses
        p = binomtest(wins, discordant, 0.5).pvalue if discordant else 1.0
        # Paired item differences have exactly three values, +1, -1 and 0.
        counts = rng.multinomial(n, [wins / n, losses / n, (n - discordant) / n], size=draws)
        boot = (counts[:, 0] - counts[:, 1]) / n
        tasks[task] = dict(items=n, wins=wins, losses=losses,
                           **_result(a.mean(), b.mean(), boot, exact=p))
        macro_boot += boot
        macro_null += (2 * rng.binomial(discordant, 0.5, size=draws) - discordant) / n
    k = len(tasks)
    a = sum(row["candidate_value"] for row in tasks.values()) / k
    b = sum(row["reference_value"] for row in tasks.values()) / k
    return dict(tasks=tasks, macro=_result(a, b, macro_boot / k, null=macro_null / k))


def holm(p_values):
    """Holm-adjusted p-values in input order."""
    ordered = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.] * len(ordered)
    running = 0.
    for remaining, i in zip(range(len(ordered), 0, -1), ordered):
        if not 0 <= p_values[i] <= 1:
            raise ValueError("expected p-values between 0 and 1")
        running = max(running, remaining * p_values[i])
        adjusted[i] = min(1., running)
    return adjusted


def step0_family(results_by_arm, *, seed=17, draws=10_000):
    """Use only reporting C4, WikiText-2 and uncapped Base-7. Retain all 18 slots."""
    rows = []
    for candidate, reference in CONTRASTS:
        for split, metric in ENDPOINTS:
            a, b = (results_by_arm.get(arm, {}).get(split) for arm in (candidate, reference))
            included = a is not None and b is not None
            if included and split == "base7":
                included = all(x.get("limit") is None and set(x["tasks"]) == set(BASE7)
                               for x in (a, b))
            row = dict(candidate=candidate, reference=reference, split=split,
                       metric=metric, claimed=included, p=1.)
            if included:
                compare = paired_accuracy if split == "base7" else paired_distribution
                row.update(compare(a, b, seed=seed, draws=draws)[metric])
            rows.append(row)
    for row, adjusted in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = adjusted
    return rows


def h1_joint_kl(rows):
    required = set(CONTRASTS[:2])
    supported = {(r["candidate"], r["reference"]) for r in rows
                 if r["split"] == "c4" and r["claimed"] and r["p_holm"] < .01
                 and r["difference"] < 0}
    return required <= supported
