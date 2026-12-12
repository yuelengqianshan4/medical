"""Frozen PhaseODE selection, blind evaluation and paired raw-CT encoder latency."""
import copy
import math
from itertools import product

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel


CHOICES = tuple((a1, a2, b2, a3) for a1, (a2, b2), a3 in
                product(range(2, 6), ((6, 8), (6, 9), (7, 9)), range(10, 14)))
REPEATS = {16: (4, 2, 4), 10: (2, 1, 2), 8: (1, 1, 1)}
NORMS = ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias")
METRICS = ("rel_l2", "cos_attn", "cos_proj")


def choice_fields(choice):
    return dict(zip(("a1", "a2", "b2", "a3"), choice))


def schedule(choice, length, cycle=False):
    """Return ordered (beta, ((generator block, logical norm coordinate), ...)) groups."""
    a1, a2, b2, a3 = choice
    if cycle:
        if length != 16:
            raise ValueError("The registered Cycle control uses L16")
        return tuple((1., ((layer, depth),)) for depth, layer in enumerate(choice * 3, 2))
    result = []
    for start, generator, count, tau in zip(
            (2, 6, 10), ((a1,), (a2, b2), (a3,)), REPEATS[length], (4, 2, 4)):
        n = count * len(generator)
        # Sample the centres of equal-width original depth intervals within each phase.
        for k in range(count):
            steps = tuple((layer, start - 0.5 + 4 * (k * len(generator) + j + 0.5) / n)
                          for j, layer in enumerate(generator))
            result.append((tau / count, steps))
    return tuple(result)


class FrozenBlocks:
    """One compiled native EVA block, parametrized by the actual frozen tensors."""
    def __init__(self, eva):
        self.eva = eva
        self.native = [dict(list(b.named_parameters()) + list(b.named_buffers())) for b in eva.blocks]
        self.states = {}
        self.norms = {}
        prototype = eva.blocks[2]

        def forward(tokens, rope, state):
            return torch.func.functional_call(prototype, state, (tokens,), {"rope": rope}, strict=True)

        self.block = torch.compile(forward, mode="default", fullgraph=True, dynamic=False)

    def norm_state(self, position):
        if position not in self.norms:
            lo, hi = math.floor(position), math.ceil(position)
            self.norms[position] = {
                name: self.native[lo][name] if lo == hi else
                torch.lerp(self.native[lo][name], self.native[hi][name], position - lo)
                for name in NORMS
            }
        return self.norms[position]

    def state(self, layer, position):
        key = (layer, position)
        if key not in self.states:
            self.states[key] = {**self.native[layer], **self.norm_state(position)}
        return self.states[key]

    def step(self, x, rope, layer, position):
        return self.block(x, rope, self.state(layer, position))

    def finish(self, x, rope):
        for i in (14, 15):
            x = self.step(x, rope, i, i)
        return self.eva.norm(x)

    def features(self, x, rope, groups):
        for beta, steps in groups:
            start = x
            for layer, position in steps:
                x = self.step(x, rope, layer, position)
            if beta != 1:
                x = start + beta * (x - start)
        return self.finish(x, rope)

    def fixed_block(self, layer, position):
        """Share the generator's complete native block, substituting only the logical LNs."""
        block = copy.copy(self.eva.blocks[layer])
        block._modules = block._modules.copy()
        lo, hi = math.floor(position), math.ceil(position)
        tensors = self.norm_state(position)
        for name in ("norm1", "norm2"):
            if lo == hi:
                setattr(block, name, getattr(self.eva.blocks[lo], name))
            else:
                norm = copy.copy(getattr(self.eva.blocks[lo], name))
                norm._parameters = norm._parameters.copy()
                for field in ("weight", "bias"):
                    setattr(norm, field, nn.Parameter(tensors[name + "." + field], requires_grad=False))
                setattr(block, name, norm)
        return block


class FixedEncoder(nn.Module):
    """Raw CT through the native patch projection, complete PhaseODE and native output norm."""
    def __init__(self, ctx, blocks, choice, length):
        super().__init__()
        self.make_tokens = ctx.tokens
        self.prelude = nn.ModuleList(ctx.eva.blocks[i] for i in (0, 1))
        self.coda = nn.ModuleList(ctx.eva.blocks[i] for i in (14, 15))
        self.norm = ctx.eva.norm
        groups = schedule(choice, length)
        self.generators = nn.ModuleList(
            nn.ModuleList(blocks.fixed_block(i, pos) for i, pos in steps) for _, steps in groups)
        self.beta = tuple(beta for beta, _ in groups)

    def forward(self, images):
        x, rope = self.make_tokens(images)
        for block in self.prelude:
            x = block(x, rope=rope)
        for beta, generator in zip(self.beta, self.generators):
            start = x
            for block in generator:
                x = block(x, rope=rope)
            if beta != 1:
                x = start + beta * (x - start)
        for block in self.coda:
            x = block(x, rope=rope)
        return self.norm(x)


def dense_error(x, target, target_norm):
    return torch.linalg.vector_norm((x.float() - target).flatten(1), dim=1) / target_norm


def _finite(sequence):
    if not all(math.isfinite(v) for v in sequence):
        raise FloatingPointError("Nonfinite frozen PhaseODE metric")
    return sequence


def _anchor(ctx, engine):
    # This depth-12 trie identifies exact prefixes of both schedules across all 48 choices.
    # DFS retains only the current path's features. All leaves receive the real native coda.
    root = {}
    for index, choice in enumerate(CHOICES):
        for kind, is_cycle in (("sequence", False), ("cycle", True)):
            node = root
            for _, steps in schedule(choice, 16, is_cycle):
                for key in steps:
                    node = node.setdefault(key, {})
            node[None] = (index, kind)
    target = ctx.teacher[:4].float()
    target_norm = torch.linalg.vector_norm(target.flatten(1), dim=1)
    leaves = {}
    calls = 0

    def visit(node, x):
        nonlocal calls
        if None in node:
            final = engine.finish(x, ctx.rope)
            calls += 2
            leaves[node[None]] = dense_error(final, target, target_norm)
            return
        for (layer, position), following in node.items():
            calls += 1
            visit(following, engine.step(x, ctx.rope, layer, position))

    visit(root, ctx.pre[:4])
    ids = ctx.cases[:4]
    keys = [(i, family) for i in range(len(CHOICES)) for family in ("sequence", "cycle")]
    by_key = dict(zip(keys, torch.stack([leaves[k] for k in keys]).tolist()))
    rows = []
    for i, choice in enumerate(CHOICES):
        row = choice_fields(choice)
        for family in ("sequence", "cycle"):
            values = _finite(by_key[(i, family)])
            row[family] = {"rel_l2_mean": sum(values) / len(values), "per_case": dict(zip(ids, values))}
        row["sequence_damped"] = {"same_as": "sequence", "beta": [1., 1., 1.]}
        rows.append(row)
    best = min(range(len(rows)), key=lambda i: (rows[i]["sequence"]["rel_l2_mean"], CHOICES[i]))
    lock = {**choice_fields(CHOICES[best]), "grid_index": best,
            "anchor_rel_l2": rows[best]["sequence"]["rel_l2_mean"],
            "selection": "Minimum arithmetic mean of four per-crop Sequence relative L2s; lexicographic tie break."}
    return CHOICES[best], lock, rows, calls


def _blind(ctx, engine, choice):
    configs = (("L16", 16, False), ("L10", 10, False), ("L8", 8, False), ("Cycle", 16, True))
    out = {}
    for name, length, cycle in configs:
        values = []
        groups = schedule(choice, length, cycle)
        for i in (4, 8):  # Keep the same four-crop block specialization as the anchor.
            region = slice(i, i + 4)
            target = ctx.teacher[region].float()
            reference_norm = torch.linalg.vector_norm(target.flatten(1), dim=1)
            y = engine.features(ctx.pre[region], ctx.rope, groups)
            attn, proj = ctx.embed(y)
            a0, p0 = ctx.teacher_vectors
            values.append(torch.stack((
                dense_error(y, target, reference_norm),
                F.cosine_similarity(attn.float(), a0[region].float(), dim=-1),
                F.cosine_similarity(proj.float(), p0[region].float(), dim=-1)), dim=1))
        rows = torch.cat(values).tolist()
        per_case = {case: dict(zip(METRICS, _finite(row))) for case, row in zip(ctx.cases[4:], rows)}
        mean = {k: sum(v[k] for v in per_case.values()) / len(per_case) for k in METRICS}
        out[name] = {"per_case": per_case, "mean": mean,
                     "generator_steps": [{"beta": b, "blocks_and_norm_positions": steps} for b, steps in groups]}
    return out


def _checks(report):
    blind, speed = report.get("blind", {}), report["speed"]
    l2 = cos = gain = None
    if blind:
        l2 = blind["L16"]["mean"]["rel_l2"]
        cos = blind["L16"]["mean"]["cos_attn"]
        cycle = blind["Cycle"]["mean"]["rel_l2"]
        gain = 1 - l2 / cycle if cycle > 0 else None
    checks = {}
    for label, value, operator, threshold in (
            ("L16_rel_l2", l2, "<", .340), ("cycle_improvement", gain, ">=", .20),
            ("cos_attn", cos, ">=", .91), ("L8_speedup", speed.get("L8_speedup"), ">=", 1.75)):
        passed = None if value is None else (value < threshold if operator == "<" else value >= threshold)
        if label == "cycle_improvement" and blind and gain is None:
            passed = False
        checks[label] = {"value": value, "operator": operator, "threshold": threshold, "pass": passed}
    passed = [row["pass"] for row in checks.values()]
    report["checks"] = checks
    report["pass"] = False if False in passed else (True if all(p is True for p in passed) else None)


def run(ctx, *, defer_timing=False):
    if len(set(ctx.cases)) != 12 or list(ctx.cases[:4]) != [f"case_{n:05d}" for n in range(4)]:
        raise ValueError("Expected the registered four anchor and eight distinct blind cases")
    report = {"status": "selecting", "pass": None, "speed": {}, "anchor_cases": list(ctx.cases[:4]),
              "blind_cases": list(ctx.cases[4:]), "precision": "BF16 FlashAttention, compile(default)",
              "normalization": "Original logical outer norm1/2 affines; shortened phases sample uniform interval centres.",
              "stepping": "tau/r times the entire generator residual; zero initial transports/reinjections are identities."}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        engine = FrozenBlocks(ctx.eva)
        choice, lock, rows, calls = _anchor(ctx, engine)
        report.update(status="anchor_locked", anchor_lock=lock, anchor_grid=rows,
                      anchor_compiled_block_calls=calls)
        _checks(report)
        ctx.save("phaseode", report)
        report["blind"] = _blind(ctx, engine, choice)
        report["status"] = "quality_complete"
        _checks(report)
        ctx.save("phaseode", report)

    def finish():
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            speed = report["speed"]
            try:
                speed["native_b1_ms"] = float(ctx.base_ms[1])
                for length in (8, 10):
                    net = FixedEncoder(ctx, engine, choice, length).eval()
                    call = torch.compile(net, mode="default", fullgraph=True, dynamic=False)
                    ms = float(ctx.timing(call, ctx.images[:1]))
                    if not math.isfinite(ms) or ms <= 0:
                        raise ValueError(f"Invalid B1 L{length} elapsed time {ms!r}")
                    speed[f"L{length}_ms"] = ms
                    speed[f"L{length}_speedup"] = speed["native_b1_ms"] / ms
                    _checks(report)
                    ctx.save("phaseode", report)
                report["status"] = "complete"
            except Exception as exc:
                report["status"] = "timing_error"
                report["timing_error"] = f"{type(exc).__name__}: {exc}"
            _checks(report)
            ctx.save("phaseode", report)
            return report

    return finish if defer_timing else finish()
