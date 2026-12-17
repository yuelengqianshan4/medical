"""Offline acceptance on random Qwen3 modules and the pinned 4B meta layout."""

import copy
import io
import math
import runpy
from pathlib import Path

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from qwen3_comfold.convert import convert
from qwen3_comfold.distill_loss import tiled_backward
from qwen3_comfold.eval_dist import diagnostics, evaluate
from qwen3_comfold.modeling import (
    FoldedLinear, build_student, run_visits, set_checkpoint_pairs, trace_visits, visit_states,
)
from qwen3_comfold.moments import collect_moments
from qwen3_comfold.profile_systems import arithmetic_crossover, cache_bytes, profile
from qwen3_comfold.topology import ARMS, NORMS, PROJECTIONS, FoldSpec, make_spec, verify_schema
from qwen3_comfold.trainer import MasterAdamW

PLAN = Path(__file__).resolve().parents[3] / ".aris/workbench/outputs/llm_qwen3_plan"
UPSTREAM = runpy.run_path(str(PLAN / "concertina_official.py"))


def _tiny(depth=4, dtype=torch.float32):
    torch.random.default_generator.manual_seed(17)
    config = Qwen3Config(vocab_size=47, hidden_size=16, intermediate_size=32, head_dim=4,
                         num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=depth,
                         max_position_embeddings=128, tie_word_embeddings=True,
                         bos_token_id=1, eos_token_id=2, rope_theta=1e6,
                         rms_norm_eps=1e-6, attn_implementation="sdpa")
    model = Qwen3ForCausalLM(config).eval().requires_grad_(False)
    for layer in model.model.layers:
        for norm in NORMS:
            layer.get_submodule(norm).weight.normal_(mean=1., std=.1)
    return model.to(dtype=dtype)


def _ids(batch=2, length=9):
    return torch.randint(0, 47, (batch, length))


def test_upstream_self_test():
    UPSTREAM["_self_test"]()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_gates_both_visits_and_reload(dtype):
    teacher = _tiny(dtype=dtype)
    reference = UPSTREAM["fold_model"](copy.deepcopy(teacher), rank=4).eval()
    spec = make_spec("A-G", depth=4, rank=4)
    student, _ = convert(teacher, spec)
    verify_schema(student, spec, dtype=dtype)
    expected = dict(reference.named_parameters())
    assert expected.keys() == dict(student.named_parameters()).keys()
    for name, p in student.named_parameters():
        torch.testing.assert_close(p, expected[name], atol=0, rtol=0)
    inputs = _ids()
    upstream_visits = []
    hooks = [layer.shared.register_forward_hook(lambda m, args, y: upstream_visits.append(y))
             for layer in reference.model.layers[::2]]
    with torch.no_grad():
        logits = reference(inputs, use_cache=False).logits
    for handle in hooks:
        handle.remove()
    actual = visit_states(student, inputs)[1:]
    assert len(upstream_visits) == len(actual) == 4
    for x, y in zip(actual, upstream_visits):
        torch.testing.assert_close(x, y, atol=0, rtol=0)

    buffer = io.BytesIO()
    torch.save(dict(spec=spec.to_dict(), weights=student.state_dict()), buffer)
    buffer.seek(0)
    state = torch.load(buffer, weights_only=True)
    restored = build_student(teacher, FoldSpec.from_dict(state["spec"]))
    restored.load_state_dict(state["weights"], strict=True)
    verify_schema(restored, spec, dtype=dtype)
    torch.testing.assert_close(restored(inputs, use_cache=False).logits, logits, atol=0, rtol=0)


def test_full_size_meta_schemas():
    expected = {
        "T0": (4_022_468_096, 398),
        "A-G": (2_273_787_896, 1028), "J-G": (2_273_787_896, 1028),
        "J-BG": (2_273_787_896, 1280),
        "A-S-32": (2_238_840_320, 524), "A-G-32": (2_240_757_752, 1028),
    }
    expected.update(dict.fromkeys(("A-S", "J-S", "A-S-FP64", "I-S", "P-S", "J-WF"),
                                  (2_271_870_464, 524)))
    expected.update(dict.fromkeys(("I-B", "P-B", "J-B"), (2_271_870_464, 776)))
    for arm, count in zip(("B1", "B2", "B2-S", "B3", "B4", "B5", "B6"),
                          (524, 776, 524, 755, 755, 517, 755), strict=True):
        expected[arm] = 2_337_930_752, count
    for loc in ("L-End", "L-Mid"):
        expected[loc] = 2_466_381_312, 734
        expected[loc + "-G"] = 2_468_085_696, 1182
    assert set(expected) == set(ARMS)
    ranks = {(i, name): 64 for i in range(0, 36, 2) for _, name in PROJECTIONS}
    ranks[0, "q_proj"], ranks[2, "q_proj"] = 48, 80
    with torch.device("meta"):
        cfg = Qwen3Config.from_json_file(str(PLAN / "qwen3_4b_config.json"))
        teacher = Qwen3ForCausalLM(cfg).bfloat16().requires_grad_(False)
        for arm, counts in expected.items():
            spec = make_spec(arm, rank_map=ranks if arm == "J-WF" else None)
            assert [i for group in spec.groups for i in group] == list(range(36))
            model = teacher if arm == "T0" else build_student(teacher, spec)
            report = verify_schema(model, spec, dtype=torch.bfloat16)
            assert (report["parameters"], report["tensors"]) == counts, arm
            if arm in ("J-S", "J-B"):
                assert arithmetic_crossover(model) == 1760
    for arm, dense in (("B3", [0, 35]), ("B5", [0, 35]), ("B4", [0, 1]),
                       ("B6", [16, 17]), ("L-End", [0, 1, 34, 35]), ("L-Mid", [16, 17, 18, 19])):
        groups = make_spec(arm).groups
        assert [g[0] for g in groups if len(g) == 1] == dense


@pytest.mark.parametrize("arm,depth", [("A-G", 4), ("J-BG", 4), ("B3", 6)])
def test_pair_checkpoint_every_gradient(arm, depth):
    teacher = _tiny(depth)
    ids = _ids()
    moments = collect_moments(teacher, [_ids(4, 16)])
    spec = make_spec(arm, depth, rank=4)
    student, _ = convert(teacher, spec, moments)
    student.train()
    target = teacher(ids[:, :-1], use_cache=False).logits
    expected = [(i, step) for group in spec.groups for step, i in enumerate(group)]
    replay = [(i, step) for group in reversed(spec.groups) if len(group) == 2
              for step, i in enumerate(group)]
    runs = []
    for enabled in (False, True):
        set_checkpoint_pairs(student, enabled)
        student.zero_grad(set_to_none=True)
        with trace_visits(student) as events:
            logits = student(ids[:, :-1], use_cache=False).logits
            UPSTREAM["distill_loss"](logits, target, ids[:, 1:]).backward()
        assert events == expected + (replay if enabled else [])
        grads = {}
        for name, p in student.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            grads[name] = p.grad.detach().clone()
        assert student.lm_head.weight is student.model.embed_tokens.weight
        runs.append((logits.detach(), grads))
    torch.testing.assert_close(runs[0][0], runs[1][0], atol=0, rtol=0)
    torch.testing.assert_close(runs[0][1], runs[1][1], atol=0, rtol=0)


def _effective(layer, step):
    weight = layer.base.weight.clone()
    probs = layer.gb[step].softmax(0) if layer.gate else torch.eye(2, dtype=weight.dtype)[step]
    for key in layer.A:
        weight += probs[int(key)] * (layer.B[key] @ layer.A[key])
    return weight


@pytest.mark.parametrize("left,right", [("J-S", "J-B"), ("J-G", "J-BG")])
@torch.no_grad()
def test_joint_split_before_cast_and_bf16_drift(left, right, record_property):
    teacher = _tiny(dtype=torch.bfloat16)
    moments = collect_moments(teacher, [_ids(4, 16)])
    teacher.double()
    a, b = [convert(teacher, make_spec(arm, 4, rank=4), moments)[0] for arm in (left, right)]
    layers = [(layer, b.get_submodule(name)) for name, layer in a.named_modules()
              if isinstance(layer, FoldedLinear)]
    assert len(layers) == 14
    for x, y in layers:
        for step in (0, 1):
            if x.gate:
                assert not x.Wg[step].count_nonzero() and not y.Wg[step].count_nonzero()
            torch.testing.assert_close(_effective(x, step), _effective(y, step),
                                       atol=1e-12, rtol=1e-12)
    ids = _ids()
    p, q = [m.bfloat16()(ids, use_cache=False).logits.float() for m in (a, b)]
    drift = float((p - q).norm() / p.norm())
    assert math.isfinite(drift)
    record_property("bf16_split_logit_relative_l2", drift)
    print(f"{left} vs {right} BF16 relative logit drift {drift:.8g}")


@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_vs_tiled_loss_and_logit_gradient(batch, dtype):
    rng = torch.Generator().manual_seed(17)
    s = torch.randn(batch, 137, 47, generator=rng, dtype=dtype, requires_grad=True)
    t = torch.randn(batch, 137, 47, generator=rng, dtype=dtype)
    y = torch.randint(0, 47, (batch, 138), generator=rng)[:, 1:]
    expected = UPSTREAM["distill_loss"](s, t, y)
    gradient, = torch.autograd.grad(expected, s)
    actual = tiled_backward(s, t, y)
    torch.testing.assert_close(actual, expected.detach(), atol=5e-7, rtol=1e-6)
    torch.testing.assert_close(s.grad, gradient, atol=2e-9, rtol=1e-5)


@pytest.mark.parametrize("offload", [False, True])
def test_accumulated_fp32_adamw(offload):
    teacher = _tiny(dtype=torch.bfloat16)
    student, _ = convert(teacher, make_spec("A-G", 4, rank=4))
    reference = copy.deepcopy(student)
    opt = MasterAdamW(student, offload=offload, slab_elements=64)
    masters = [p.detach().float().requires_grad_() for p in reference.parameters()]
    adam = torch.optim.AdamW(masters, lr=3e-4, betas=(.9, .999), eps=1e-8, weight_decay=.1,
                             foreach=False)
    for master in masters:
        master.grad = torch.zeros_like(master)
    for ids in _ids(16, 9).split(4):
        x, y = ids[:, :-1], ids[:, 1:]
        target = teacher(x, use_cache=False).logits
        # Scale these random-model logits to exercise global clipping.
        s = student(x, use_cache=False).logits * 16
        t = reference(x, use_cache=False).logits * 16
        tiled_backward(s, target, y)
        opt.accumulate()
        UPSTREAM["distill_loss"](t, target, y).backward()
        for master, p in zip(masters, reference.parameters(), strict=True):
            master.grad.add_(p.grad)
        reference.zero_grad(set_to_none=True)
    for master, acc in zip(masters, opt.accumulators, strict=True):
        torch.testing.assert_close(acc, master.grad, atol=0, rtol=0)
        master.grad.div_(4)
    norm = torch.nn.utils.clip_grad_norm_(masters, max_norm=1., foreach=False)
    assert norm > 1
    adam.step()
    assert opt.step(3e-4) == pytest.approx(float(norm))
    for master, ref, p in zip(opt.masters, masters, student.parameters(), strict=True):
        torch.testing.assert_close(master, ref, atol=0, rtol=0)
        torch.testing.assert_close(p, ref.bfloat16(), atol=0, rtol=0)
        torch.testing.assert_close(opt.optimizer.state[master], adam.state[ref], atol=0, rtol=0)
    assert student.model.embed_tokens.weight is student.lm_head.weight


@torch.inference_mode()
def _cache_probe(model, prompt):
    full = model(prompt, use_cache=False).logits
    prefix = model(prompt, use_cache=True)
    cache = prefix.past_key_values
    assert isinstance(cache, DynamicCache) and len(cache) == 36
    batch, length = prompt.shape
    for i in range(36):
        assert cache.get_seq_length(i) == length
        for tensor in cache[i]:
            assert tensor.shape == (batch, 2, length, 4)
    token = prefix.logits[:, -1].argmax(-1, keepdim=True)
    assert torch.equal(token, full[:, -1].argmax(-1, keepdim=True))
    cached = model(token, past_key_values=cache, use_cache=True)
    assert [cached.past_key_values.get_seq_length(i) for i in range(36)] == [length + 1] * 36
    assert cached.past_key_values[35][0].shape == (batch, 2, length + 1, 4)
    assert cache_bytes(cached.past_key_values) == batch * 36 * 2 * 2 * (length + 1) * 4 * 4
    extended = model(torch.cat([prompt, token], dim=1), use_cache=False).logits
    assert torch.equal(cached.logits[:, 0].argmax(-1), extended[:, -1].argmax(-1))
    altered = prompt.clone()
    altered[:, -2:] = (altered[:, -2:] + 1) % 47
    past = model(altered, use_cache=False).logits[:, :-2]
    return max(float((prefix.logits - full).abs().max()),
               float((cached.logits - extended[:, -1:]).abs().max()),
               float((past - full[:, :-2]).abs().max()))


def test_all_36_cache_slots_and_causality():
    teacher = _tiny(36)
    prompt = _ids()
    teacher_error = _cache_probe(teacher, prompt)
    assert teacher_error < 1e-5
    tolerance = max(4 * teacher_error, 32 * torch.finfo(torch.float32).eps)
    moments = collect_moments(teacher, [_ids(4, 16)])
    for arm in ("J-G", "B3", "B4"):
        student, _ = convert(teacher, make_spec(arm, rank=4), moments)
        assert _cache_probe(student, prompt) <= tolerance, arm


@torch.no_grad()
def test_packed_scores_and_shifted_fixed_windows():
    teacher = _tiny(36)
    windows = _ids(3, 8)
    moments = collect_moments(teacher, [_ids(4, 16)])
    student, _ = convert(teacher, make_spec("B3", rank=4), moments)
    x, y = windows[:, :-1], windows[:, 1:]
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[0, 2:] = False
    metrics = evaluate(teacher, student, windows, ["a", "a", "b"], mask=mask, batch_size=2,
                       tile_rows=5)
    assert [p["tokens"] for p in metrics["packs"]] == [9, 7]
    s = student(x, use_cache=False).logits[mask].log_softmax(-1)
    t = teacher(x, use_cache=False).logits[mask].log_softmax(-1)
    expected_kl = (t.exp() * (t - s)).sum(-1).mean()
    expected_nll = -s[torch.arange(len(s)), y[mask]].mean()
    assert metrics["kl"] == pytest.approx(float(expected_kl), abs=1e-7)
    assert metrics["nll"] == pytest.approx(float(expected_nll))
    assert metrics["ppl"] == pytest.approx(math.exp(float(expected_nll)))
    probes = diagnostics(teacher, student, windows, mask=mask, batch_size=2)
    fixed = probes["fixed_windows"]
    assert [r["layer_ids"] for r in fixed] == [[i, i + 1] for i in range(0, 36, 2)]
    assert [r["layer_ids"] for r in probes["native_groups"]] == [
        list(g) for g in student.fold_spec.groups]
    assert len(probes["drift"]) == 36
    assert probes["max_fixed_nmse"] == max(r["nmse"] for r in fixed)
    states = visit_states(teacher, x)
    with trace_visits(student) as events:
        pred = run_visits(student, states[2], (2, 3))
    assert events == [(2, 1), (3, 0)]
    nmse = (pred[mask] - states[4][mask]).square().mean() / states[4][mask].var(correction=0)
    assert fixed[1]["nmse"] == pytest.approx(float(nmse), rel=1e-5)
    assert fixed[0]["nmse"] > 0 and fixed[-1]["nmse"] > 0
    assert probes["native_groups"][0]["nmse"] == 0
    assert probes["native_groups"][-1]["nmse"] == 0


def test_last_position_profile_and_cache_growth():
    teacher = _tiny()
    moments = collect_moments(teacher, [_ids(4, 16)])
    for arm in ("J-S", "J-B"):
        student, _ = convert(teacher, make_spec(arm, depth=4, rank=4), moments, d0=True)
        sizes = []
        with student.lm_head.register_forward_pre_hook(lambda m, args: sizes.append(args[0].size(1))):
            result = profile(student, _ids(4, 6), prefill_lengths=(3, 5), decode_prefix=3,
                             decode_length=2, warmup=1, repetitions=2)
        assert set(sizes) == {1}
        assert result["d0"] and result["arm"] == arm
        assert [row["prefix_length"] for row in result["prefill"]] == [3, 5]
        assert [row["batch"] for row in result["decode"]] == [1, 4]
        for row in result["prefill"] + result["decode"]:
            for phase in ("prefill", "decode"):
                parity = row["parity"][phase]
                assert parity["cache"]["greedy_equal"]
                assert parity["d0"]["relative_l2"] <= parity["d0_rtol"]
            assert 0 < row["median_ms"] <= row["p95_ms"]
            assert row["targets_s"] > 0
            assert row["peak_allocated_bytes"] is None
            per_token = row["batch"] * 4 * 2 * 2 * 4 * 4
            assert row["cache_growth_bytes"] == per_token * (row["decode_steps"] or row["prefix_length"])
