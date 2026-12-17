"""Offline checks for spending rules, integer budgets and optimizer restarts."""

import copy
import itertools
import json
import math
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from qwen3_comfold.modeling import build_student
from qwen3_comfold.solver import waterfill
from qwen3_comfold.topology import FoldSpec, ledger, make_spec, projection_shapes, verify_schema
from qwen3_comfold.trainer import DEV_STEPS, check_stage, h2_decision, learning_rate, track_b_decision, train


def test_discrete_waterfill():
    # The highest marginal gain costs 7. With 13 left to spend, taking it
    # leaves 6 and prevents exact allocation.
    costs = dict(q=13, k=7, down=24)
    scores = dict(q=[4, 1, 0.1], k=[5, 3, 2], down=[7, 1, 0.2])
    for allocation in itertools.product(range(1, 4), repeat=3):
        total = sum(n * c for n, c in zip(allocation, costs.values()))
        r = waterfill(scores, costs, total, minimum=1, maximum=3)
        assert all(1 <= n <= 3 for n in r.values())
        assert sum(r[key] * cost for key, cost in costs.items()) == total
    with pytest.raises(ValueError):
        waterfill(scores, costs, sum(costs.values()) + 6, minimum=1, maximum=3)

    config = SimpleNamespace(hidden_size=2560, intermediate_size=9728, vocab_size=151936,
                             head_dim=128, num_attention_heads=32, num_key_value_heads=8,
                             num_hidden_layers=36, attention_bias=False, tie_word_embeddings=True)
    costs = {(i, name): o + d for i in range(0, 36, 2)
             for name, (o, d) in projection_shapes(config).items()}
    rng = torch.Generator().manual_seed(17)
    scores = {key: torch.rand(512, generator=rng).sort(descending=True).values for key in costs}
    ranks = waterfill(scores, costs)
    assert len(ranks) == 126 and 8 <= min(ranks.values()) < max(ranks.values()) <= 512
    spec = make_spec("J-WF", rank_map=ranks)
    assert FoldSpec.from_dict(spec.to_dict()) == spec
    assert ledger(spec, config)["adapter_parameters"] == 66_060_288


def test_conditional_budget():
    for stage, (warmup, end) in enumerate(((16, 256), (128, 2048)), 1):
        assert learning_rate(stage, 1) == pytest.approx(3e-4 / warmup)
        assert learning_rate(stage, warmup) == 3e-4
        assert learning_rate(stage, end) == 0
    anchor = {u: dict(kl=0.4, nll=1.) for u in DEV_STEPS[1]}
    joint = {u: dict(kl=0.5 if u < 192 else 0.3, nll=1.) for u in DEV_STEPS[1]}
    d = h2_decision(anchor, joint, (-0.2, -0.01))
    assert d["first_crossing"] == 192 and d["stage2_eligible"] and d["pause"]
    with pytest.raises(PermissionError):
        check_stage("J-G", 2, decision=d)
    check_stage("J-G", 2, approved=True, decision=d)
    assert not h2_decision(anchor, joint, (-0.2, 0.))["stage2_eligible"]
    joint[256]["nll"] += 0.001
    assert not h2_decision(anchor, joint, (-0.2, -0.01))["stage2_eligible"]
    assert not track_b_decision(1., 0.8, 0.8)["track_b_eligible"]
    d = track_b_decision(1., 0.7, 0.7)
    assert d["selected"] == "B4" and d["track_b_eligible"]
    with pytest.raises(PermissionError):
        check_stage("B3", 1, approved=True, decision=d)
    with pytest.raises(PermissionError):
        check_stage("B4", 1, decision=d)


def _tiny(depth=2):
    cfg = Qwen3Config(hidden_size=8, vocab_size=23, intermediate_size=12,
                      head_dim=4, num_key_value_heads=1, num_attention_heads=2,
                      num_hidden_layers=depth, max_position_embeddings=2048,
                      rope_theta=1e6, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2)
    return Qwen3ForCausalLM(cfg).eval().requires_grad_(False)


def test_training_boundary_restart(tmp_path):
    from qwen3_comfold.convert import convert

    torch.random.default_generator.manual_seed(17)
    teacher = _tiny().bfloat16()
    spec = make_spec("A-G", 2, rank=2)
    initial, _ = convert(teacher, spec)
    windows = torch.randint(0, 23, (48, 1025))

    def run(model, folder, steps, resume=None):
        return train(model, teacher, windows, arm="A-G", stage=1, output_dir=folder,
                     dev=lambda m, step: {"kl": 0., "nll": 1.}, batch_size=4,
                     stream_id="fixed-fixture", stop_after=steps, resume=resume)

    full = copy.deepcopy(initial)
    run(full, tmp_path / "full", 3)
    split = tmp_path / "split"
    run(initial, split, 2)
    # Emulate save and reload measurements taken after the binary snapshot.
    trace = split / "updates.jsonl"
    rows = trace.read_text().splitlines()
    memory = [dict(phase="save"), dict(phase="reload")]
    rows[2] = json.dumps(dict(json.loads(rows[2]), memory=memory))
    trace.write_text("\n".join(rows) + "\n")
    rebuilt = build_student(teacher, spec)
    result = run(rebuilt, split, 3, split / "restart.pt")
    assert result["update"] == 3
    assert json.loads(trace.read_text().splitlines()[2])["memory"] == memory
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    verify_schema(rebuilt, spec, dtype=torch.bfloat16)
    for x, y in zip(full.parameters(), rebuilt.parameters(), strict=True):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    for path in (tmp_path / "full", split):
        checkpoint = torch.load(path / "restart.pt", weights_only=True, map_location="cpu")
        assert checkpoint["update"] == 3
        assert len(checkpoint["optimizer"]["masters"]) == len(list(rebuilt.parameters()))


def test_paired_inference():
    from qwen3_comfold.stats import paired_accuracy, paired_distribution, step0_family, h1_joint_kl

    def dist(packs):
        return dict(packs=[dict(pack_id=i, tokens=n, kl_sum=n*k, nll_sum=n*s)
                           for i, n, k, s in packs])

    a = dist([("p", 1, 0., 1.), ("q", 9, 1., 2.)])
    b = dist([("q", 9, 1., 0.5), ("p", 1, 2., 0.5)])
    m = paired_distribution(a, b)
    assert all(row["n_packs"] == 2 for row in m.values())
    assert m["kl"]["difference"] == pytest.approx(-0.2)
    assert m["nll"]["difference"] == pytest.approx(1.4)
    assert m["ppl"]["difference"] == pytest.approx(math.exp(1.9) - math.exp(.5))
    assert m["ppl"]["ci95"] == pytest.approx([math.exp(s) - math.exp(.5) for s in (1, 2)])
    with pytest.raises(ValueError):
        paired_distribution(a, dist([("p", 2, 0., 1.), ("q", 8, 0., 1.)]))

    from qwen3_comfold.stats import kl_interaction
    single = dist([("single", 65536, 0.1, 1.)])
    with pytest.raises(ValueError, match="two independent"):
        paired_distribution(single, single)
    with pytest.raises(ValueError, match="two independent"):
        kl_interaction(dict.fromkeys(("J-G", "A-G", "J-S", "A-S"), single))

    def task(outcomes):
        return dict(items=[dict(item_id=i, acc=x) for i, x in enumerate(outcomes)])
    win = {"tasks": {"tiny": task([1] * 5), "larger": task([1] * 20)}}
    loss = {"tasks": {"tiny": task([0] * 5), "larger": task([1] * 20)}}
    r = paired_accuracy(win, loss)
    assert r["tasks"]["tiny"]["p"] == pytest.approx(2 / 32)
    assert r["macro"]["difference"] == pytest.approx(.5)
    assert r["macro"]["ci95"] == [.5, .5]

    with pytest.raises(ValueError, match="revisions"):
        paired_accuracy(dict(win, revisions={"tiny": "v1", "larger": "v1"}),
                        dict(loss, revisions={"tiny": "v2", "larger": "v1"}))

    low = dist([(i, 50, .1, 1.) for i in range(30)])
    high = dist([(i, 50, .2, 1.) for i in range(30)])
    inputs = {"A-G": {"c4": high}, "J-G": {"c4": low}}
    rows = step0_family(inputs)
    assert len(rows) == 18 and sum(row["claimed"] for row in rows) == 1
    one = next(row for row in rows if row["claimed"])
    assert one["p_holm"] == pytest.approx(18 * one["p"])
    assert not h1_joint_kl(rows)
    inputs.update({"A-S": {"c4": high}, "J-S": {"c4": low}})
    assert h1_joint_kl(step0_family(inputs))


def test_offline_likelihood_wrapper():
    pytest.importorskip("lm_eval")
    from lm_eval.api.instance import Instance
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from qwen3_comfold.eval_lmeval import likelihood_model

    tok = Tokenizer(WordLevel({str(i): i for i in range(23)}, unk_token="0"))
    tok.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="0", bos_token="1",
                                       eos_token="2", pad_token="3", model_max_length=64)
    spec = make_spec("A-G", 2, rank=2)
    model = build_student(_tiny(), spec)
    request = Instance(request_type="loglikelihood", doc={}, arguments=("7", " 8"), idx=0)
    with torch.no_grad():
        expected = model(torch.tensor([[7]]), use_cache=False).logits[0, 0].log_softmax(-1)[8]
    with likelihood_model(model, tokenizer) as wrapper:
        actual = wrapper.loglikelihood([request])[0][0]
    assert actual == pytest.approx(expected.item(), abs=1e-5)
    verify_schema(model, spec)


def test_moments_and_local_diagnostics():
    from qwen3_comfold.convert import convert, preln_cancellation
    from qwen3_comfold.eval_dist import diagnostics
    from qwen3_comfold.moments import collect_moments

    torch.random.default_generator.manual_seed(17)
    teacher = _tiny()
    windows = torch.randint(0, 23, (3, 17))
    ids = windows[:, :-1]
    captured = []

    def record(_, args):
        captured.append(args[0].flatten(0, 1).float())

    def reject_head(*_):
        pytest.fail("Moment collection executed the vocabulary projection")

    q = teacher.model.layers[0].self_attn.q_proj
    with q.register_forward_pre_hook(record), teacher.lm_head.register_forward_pre_hook(reject_head):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            grams = collect_moments(teacher, ids.split(2), expected_rows=48)
    x = torch.cat(captured)
    h = x.T @ x / len(x)
    h.diagonal().add_(.001 * h.diagonal().mean())
    assert len(grams) == 8
    torch.testing.assert_close(grams[0, "q_proj"], h, rtol=1e-5, atol=1e-7)
    joint, audit = convert(teacher, make_spec("J-G", 2, rank=2), grams)
    for row in audit["projections"]:
        assert row["relative_gap"] < 1e-7 and row["balance_product_rel"] < 1e-6
        assert row["gate_penalty"] == pytest.approx(row["gate_formula_penalty"], abs=1e-12)
        assert row["anchor_risk"] == pytest.approx(
            row["weighted_residual"] + row["anchoring_penalty"] + row["subspace_penalty"])
    assert diagnostics(teacher, joint, windows)["tokens"] == 48
    iso, _ = convert(teacher, make_spec("I-S", 2, rank=2))
    probes = preln_cancellation(teacher, iso, ids.split(2))
    assert {r["name"] for r in probes} == {"o_proj", "down_proj"}
    for row in probes:
        assert row["predicted_ratio"] == pytest.approx(row["observed_ratio"], abs=1e-6)


def test_admission_with_simulated_device(monkeypatch):
    from qwen3_comfold import trainer

    launches = []
    device = SimpleNamespace(is_initialized=lambda: False,
                             init=lambda: launches.append("init"),
                             reset_peak_memory_stats=lambda i: None,
                             synchronize=lambda i: None,
                             mem_get_info=lambda i: (7 * trainer.GIB, 96 * trainer.GIB),
                             memory_allocated=lambda i: 0, max_memory_allocated=lambda i: 0,
                             memory_reserved=lambda i: 0, max_memory_reserved=lambda i: 0)
    monkeypatch.setattr(trainer, "torch", SimpleNamespace(cuda=device))
    status = {"free_mib": 65000, "pids": ""}

    def query(index, flag):
        assert index == "1"
        if "compute-apps" in flag:
            return status["pids"]
        return f"GPU-local, RTX PRO 6000, {status['free_mib']}"

    monkeypatch.setattr(trainer, "_smi", query)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(PermissionError):
        trainer.admit("A6000s")
    with pytest.raises(RuntimeError, match="available"):
        trainer.admit("A6000s", owner_released=True)
    status.update(free_mib=96000, pids="99999999")
    with pytest.raises(RuntimeError, match="another compute"):
        trainer.admit("A6000s", owner_released=True)
    assert launches == []
    status.update(pids="")
    admission = trainer.admit("A6000s", owner_released=True)
    assert launches == ["init"]
    assert admission.sample("backward")["min_free_gib"] == 7
    device.mem_get_info = lambda i: (5 * trainer.GIB, 96 * trainer.GIB)
    with pytest.raises(RuntimeError, match="margin"):
        admission.sample("step")


def test_multiple_choice_keys_and_generation_exclusion():
    from qwen3_comfold.eval_lmeval import math_indices, mc_task

    redux = mc_task("redux", subject="abstract_algebra", revision="fixture")
    doc = dict(choices=["10", "11", "12", "13"], answer=2, correct_answer="B")
    assert redux["doc_to_target"](doc) == 1
    pro = mc_task("pro", revision="fixture")
    assert pro["doc_to_choice"](dict(options=list(range(10)))) == list("ABCDEFGHIJ")
    bbh = mc_task("bbh", subject="date_understanding", revision="fixture")
    options = dict(input="Options:\n(A) 1\n(B) 2", target="(B)")
    assert bbh["doc_to_target"](options) == 1
    literal = mc_task("bbh", subject="boolean_expressions", revision="fixture")
    assert literal["doc_to_choice"]({}) == ["True", "False"]
    for c in (redux, pro, bbh, literal):
        assert c["num_fewshot"] == 0 and c["output_type"] == "multiple_choice"
        assert "generation_kwargs" not in c and "filter_list" not in c
    with pytest.raises(ValueError, match="free-response"):
        mc_task("bbh", subject="word_sorting", revision="fixture")
    assert sum(map(len, math_indices({"a": 1002, "b": 1999, "c": 1999}).values())) == 1250

@torch.no_grad()
def test_scale_rounding_order():
    from qwen3_comfold.modeling import norm_drift
    from qwen3_comfold.topology import NORMS

    torch.random.default_generator.manual_seed(17)
    teacher = _tiny(4).bfloat16()
    for layer in teacher.model.layers:
        for name in NORMS:
            layer.get_submodule(name).weight.normal_(mean=1., std=.25)
    teacher.model.norm.weight.normal_(mean=1., std=.25)
    student = build_student(teacher, make_spec("B3", depth=4, rank=2))
    rows = norm_drift(teacher, student, torch.randint(0, 23, (4, 16)))
    assert {(r["layer_id"], r["norm"]) for r in rows[:-1]} == {
        (i, name) for i in range(4) for name in NORMS}
    assert rows[-1]["norm"] == "model.norm" and rows[-1]["max_abs"] == 0
    for i in range(4):
        assert any(r["relative_l2"] > 0 for r in rows if r["layer_id"] == i)
    print(f"BF16 scale order max abs {max(r['max_abs'] for r in rows):.8g}, "
          f"max relative L2 {max(r['relative_l2'] for r in rows):.8g}")
