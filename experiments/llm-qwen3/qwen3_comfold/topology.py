"""Logical decoder visits and the Qwen3 parameter ledger."""

from dataclasses import dataclass
from typing import Mapping

PROJECTIONS = (
    ("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"),
    ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"),
)
NORMS = ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")
ARMS = (
    "T0", "A-G", "J-G", "A-S", "J-S", "I-B", "P-B", "J-B", "J-BG",
    "A-S-FP64", "I-S", "P-S", "J-WF",
    "B1", "B2", "B2-S", "B3", "B4", "B5", "B6",
    "L-End", "L-Mid", "L-End-G", "L-Mid-G", "A-S-32", "A-G-32",
)
_ONE_SIDED_LOC = ("L-End-S", "L-Mid-S", "L-End-SG", "L-Mid-SG")
_PYTHAGOREAN_GATED = ("P-G", "PO-G")
_GATED = {"A-G", "J-G", "J-BG", "A-G-32", "L-End-G", "L-Mid-G", "L-End-SG", "L-Mid-SG", "P-G", "PO-G"}
_BILATERAL = {
    "I-B", "P-B", "J-B", "J-BG", "B2", "B3", "B4", "B6", "L-End", "L-Mid", "L-End-G", "L-Mid-G",
}


@dataclass(frozen=True)
class FoldSpec:
    arm: str
    depth: int
    groups: tuple[tuple[int, ...], ...]
    gated: bool
    bilateral: bool
    rank: int | None
    rank_map: Mapping[tuple[int, str], int]

    def ranks(self, start: int, name: str) -> tuple[int, int]:
        k = self.rank_map[start, name] if self.rank_map else self.rank
        if k is None:
            raise ValueError("J-WF needs an allocated rank map before construction")
        return (k // 2, k - k // 2) if self.bilateral else (0, k)

    def to_dict(self):
        rows = [[start, name, rank] for (start, name), rank in sorted(self.rank_map.items())]
        return dict(arm=self.arm, depth=self.depth, rank=self.rank, rank_map=rows)

    @classmethod
    def from_dict(cls, data):
        ranks = {(start, name): k for start, name, k in data["rank_map"]}
        return make_spec(data["arm"], data["depth"], data["rank"], ranks)


def make_spec(arm, depth=36, rank=None, rank_map=None) -> FoldSpec:
    """Rank is the total across both visits. J-WF allocates it separately for each map."""
    if arm not in ARMS + _ONE_SIDED_LOC + _PYTHAGOREAN_GATED:
        raise ValueError(f"unknown arm {arm!r}")
    if depth < 2 or depth % 2 or (arm.startswith("L-") and depth < 4):
        raise ValueError("use an even depth with space for the protected layers")
    dense = set()
    if arm == "T0":
        dense = set(range(depth))
    elif arm in {"B3", "B5"}:
        dense = {0, depth - 1}
    elif arm == "B4":
        dense = {0, 1}
    elif arm.startswith("L-End"):
        dense = {0, 1, depth - 2, depth - 1}
    elif arm == "B6" or arm.startswith("L-Mid"):
        count = 2 if arm == "B6" else 4
        first = 2 * ((depth - count) // 4)
        dense = set(range(first, first + count))

    groups = []
    i = 0
    while i < depth:
        group = (i,) if i in dense else (i, i + 1)
        groups.append(group)
        i += len(group)

    rank_map = dict(rank_map or {})
    if rank_map:
        if arm != "J-WF" or rank is not None:
            raise ValueError("use rank_map alone for J-WF")
        keys = {(g[0], name) for g in groups for _, name in PROJECTIONS}
        if rank_map.keys() != keys or any(type(k) is not int or not 8 <= k <= 512 for k in rank_map.values()):
            raise ValueError("J-WF requires one integer rank in [8, 512] per pair and projection")
    elif rank is None and arm not in {"T0", "J-WF"}:
        if arm in {"B1", "B2", "B2-S"}:
            rank = 128
        elif arm in {"B3", "B4", "B5", "B6", "A-S-32", "A-G-32"}:
            rank = 32
        else:
            rank = 64
    bilateral = arm in _BILATERAL
    if rank is not None and (type(rank) is not int or rank < (2 if bilateral else 1)):
        raise ValueError("rank must be a positive integer for each active branch")
    return FoldSpec(arm, depth, tuple(groups), arm in _GATED, bilateral, rank, rank_map)


def projection_shapes(config):
    """Return (out_features, in_features), accounting for Qwen3's explicit head_dim."""
    h, f = config.hidden_size, config.intermediate_size
    q = config.num_attention_heads * config.head_dim
    kv = config.num_key_value_heads * config.head_dim
    return dict(q_proj=(q, h), k_proj=(kv, h), v_proj=(kv, h), o_proj=(h, q),
                gate_proj=(f, h), up_proj=(f, h), down_proj=(h, f))


def ledger(spec, config):
    """Count unique trainable-layout scalars and tensors, including the tied table once."""
    if config.num_hidden_layers != spec.depth or config.attention_bias or not config.tie_word_embeddings:
        raise ValueError("expected a depth-matched, bias-free Qwen3 with tied embeddings")
    shapes = projection_shapes(config)
    h = config.hidden_size
    common = (config.vocab_size + 1) * h + spec.depth * (2 * h + 2 * config.head_dim)
    bases = len(spec.groups) * sum(o * d for o, d in shapes.values())
    pairs = [g[0] for g in spec.groups if len(g) == 2]
    gates = len(pairs) * sum(4 * (d + 1) for o, d in shapes.values()) if spec.gated else 0
    # The J-WF budget is known before the spectral allocation.
    adapters = sum((o + d) * (spec.rank_map.get((i, name), spec.rank or 64))
                   for i in pairs for name, (o, d) in shapes.items())
    if spec.arm == "J-WF" and spec.depth == 36 and h == 2560 and adapters != 66_060_288:
        raise ValueError(f"J-WF adapter spend {adapters} != 66,060,288")
    tensors = 2 + 4 * spec.depth + len(shapes) * len(spec.groups)
    tensors += len(shapes) * len(pairs) * (2 * (1 + spec.bilateral) + 4 * spec.gated)
    return dict(parameters=common + bases + gates + adapters, tensors=tensors,
                adapter_parameters=adapters, gate_parameters=gates)


def parameter_shapes(spec, config):
    """Expected named parameter paths, including both names for the token table."""
    h = config.hidden_size
    table = (config.vocab_size, h)
    shapes = {"model.embed_tokens.weight": table, "lm_head.weight": table, "model.norm.weight": (h,)}
    projections = projection_shapes(config)
    for group in spec.groups:
        pair = len(group) == 2
        root = f"model.layers.{group[0]}" + (".shared" if pair else "")
        for path in NORMS:
            size = config.head_dim if path.startswith("self_attn.") else h
            for suffix in (".0", ".1") if pair else ("",):
                shapes[f"{root}.{path}.weight{suffix}"] = (size,)
        for module, name in PROJECTIONS:
            o, d = projections[name]
            path = f"{root}.{module}.{name}"
            if not pair:
                shapes[path + ".weight"] = (o, d)
                continue
            shapes[path + ".base.weight"] = (o, d)
            for step, k in enumerate(spec.ranks(group[0], name)):
                if k:
                    shapes[f"{path}.A.{step}"] = (k, d)
                    shapes[f"{path}.B.{step}"] = (o, k)
                if spec.gated:
                    shapes[f"{path}.Wg.{step}"] = (d, 2)
                    shapes[f"{path}.gb.{step}"] = (2,)
    return shapes


def verify_schema(model, spec, *, dtype=None, requires_grad=None):
    """Check identities directly, including on meta where data pointers are meaningless."""
    report = ledger(spec, model.config)
    expected = parameter_shapes(spec, model.config)
    actual = dict(model.named_parameters(remove_duplicate=False))
    if expected.keys() != actual.keys():
        raise ValueError(f"missing {expected.keys() - actual.keys()}, extra {actual.keys() - expected.keys()}")
    table = actual["model.embed_tokens.weight"]
    if table is not actual["lm_head.weight"]:
        raise ValueError("token table and lm_head are not tied")
    if dtype is None:
        dtype = table.dtype
    if requires_grad is None:
        requires_grad = spec.arm != "T0"
    for name, param in actual.items():
        if tuple(param.shape) != expected[name]:
            raise ValueError(f"{name}: shape {tuple(param.shape)} != {expected[name]}")
        if param.dtype != dtype or param.requires_grad != requires_grad:
            raise ValueError(f"{name}: {param.dtype}, requires_grad={param.requires_grad}, "
                             f"expected {dtype}, requires_grad={requires_grad}")
    unique = {id(p): p for p in actual.values()}
    if len(unique) != report["tensors"] or len(unique) != len(actual) - 1:
        raise ValueError("unexpected shared parameters or tensor count")
    if sum(p.numel() for p in unique.values()) != report["parameters"]:
        raise ValueError("unique parameter count disagrees with the analytic ledger")
    if len(model.model.layers) != spec.depth:
        raise ValueError("logical slot count disagrees with the schedule")
    for group in spec.groups:
        if len(group) == 2 and tuple(model.model.layers[group[0]].layer_ids) != group:
            raise ValueError(f"wrong logical layer IDs for {group}")
    return report
