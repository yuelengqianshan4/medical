"""Offline CPU unit tests for EXP-Q17 (P-G and PO-G)."""
import math
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from qwen3_comfold.convert import convert
from qwen3_comfold.moments import SPACES, collect_moments
from qwen3_comfold.solver import parallel_factors, solve_pair, top_left
from qwen3_comfold.topology import NORMS, FoldSpec, ledger, make_spec, verify_schema
from qwen3_comfold.trainer import check_stage


def _tiny(depth=4, dtype=torch.bfloat16):
    torch.random.default_generator.manual_seed(17)
    cfg = Qwen3Config(
        vocab_size=47, hidden_size=16, intermediate_size=32, head_dim=4,
        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=depth,
        max_position_embeddings=128, tie_word_embeddings=True,
        bos_token_id=1, eos_token_id=2, rope_theta=1e6,
        rms_norm_eps=1e-6, attn_implementation="sdpa",
    )
    model = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
    for layer in model.model.layers:
        for norm in NORMS:
            layer.get_submodule(norm).weight.normal_(mean=1.0, std=0.1)
    return model.to(dtype=dtype)


def test_q17_full_schema_delta_zero():
    cfg = SimpleNamespace(
        hidden_size=2560, intermediate_size=9728, vocab_size=151936,
        head_dim=128, num_attention_heads=32, num_key_value_heads=8,
        num_hidden_layers=36, attention_bias=False, tie_word_embeddings=True,
    )
    ref = ledger(make_spec("J-G"), cfg)
    assert ref["parameters"] == 2_273_787_896 and ref["tensors"] == 1028
    for arm in ("P-G", "PO-G"):
        spec = make_spec(arm)
        assert spec.gated and not spec.bilateral and spec.rank == 64
        assert FoldSpec.from_dict(spec.to_dict()) == spec
        rep = ledger(spec, cfg)
        assert rep == ref
        check_stage(arm, 2, approved=True, decision={"stage2_eligible": True})


def test_q17_pg_pog_exact_math_and_bit_identity():
    teacher = _tiny(depth=4, dtype=torch.bfloat16)
    ids = torch.randint(0, 47, (3, 16))
    grams = collect_moments(teacher, ids.split(2), expected_rows=48)

    spec_pg = make_spec("P-G", depth=4, rank=4)
    spec_pog = make_spec("PO-G", depth=4, rank=4)
    for pair in spec_pg.groups:
        i, j = pair
        for space in SPACES:
            key = space[0][1]
            hs = (grams[i, key], grams[j, key])
            h0, h1 = hs[0].double(), hs[1].double()
            h_sum = h0 + h1
            l_sum = torch.linalg.cholesky(h_sum)
            f_pool = parallel_factors(hs, pooled=True)
            for module, name in space:
                path = f"{module}.{name}"
                w0 = teacher.model.layers[i].get_submodule(path).weight
                w1 = teacher.model.layers[j].get_submodule(path).weight
                core_pg, br_pg, _ = solve_pair(w0, w1, (0, 4), f_pool, gated=True, calibration=hs)
                core_pog, br_pog, _ = solve_pair(
                    w0, w1, (0, 4), f_pool, gated=True, calibration=hs, center_chol=l_sum
                )
                assert torch.equal(br_pg[1][0], br_pog[1][0])
                assert torch.equal(br_pg[1][1], br_pog[1][1])
                w0d, w1d = w0.double(), w1.double()
                d = w1d - w0d
                u_a, _ = top_left(d @ f_pool[3], 4)
                z_a = u_a @ (u_a.T @ d)
                normal_eq = (w0d @ h0 + (w1d - z_a) @ h1) @ torch.linalg.inv(h_sum)
                c_h = w0d + torch.cholesky_solve((d @ h1).T, l_sum).T
                w_avg = 0.5 * (w0d + w1d)
                diff_c = c_h - w_avg
                orth = core_pg + (diff_c - u_a @ (u_a.T @ diff_c))
                assert float((core_pog - normal_eq).abs().max()) < 1e-11
                assert float((core_pog - orth).abs().max()) < 1e-11

    pg, _ = convert(teacher, spec_pg, grams)
    pog, _ = convert(teacher, spec_pog, grams)
    verify_schema(pg, spec_pg, dtype=torch.bfloat16)
    verify_schema(pog, spec_pog, dtype=torch.bfloat16)
    p_pg = dict(pg.named_parameters())
    p_pog = dict(pog.named_parameters())
    assert p_pg.keys() == p_pog.keys()
    n_adapters = n_gates = 0
    for name in p_pg:
        if ".A." in name or ".B." in name:
            assert torch.equal(p_pg[name], p_pog[name]), f"Adapter mismatch: {name}"
            n_adapters += 1
        elif ".Wg." in name or ".gb." in name:
            assert torch.equal(p_pg[name], p_pog[name]), f"Gate mismatch: {name}"
            n_gates += 1
        elif ".base.weight" not in name:
            assert torch.equal(p_pg[name], p_pog[name]), f"Non-base mismatch: {name}"
    assert n_adapters == 28 and n_gates == 56
