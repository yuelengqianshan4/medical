"""Part A (EXP-Q17): Exact float64 126-projection Pythagorean excess-error decomposition on CPU."""
import math
import os
import time
from collections import defaultdict

import torch

from qwen3_comfold.moments import SPACES
from qwen3_comfold.solver import _energy, _native, parallel_factors, top_left
from qwen3_comfold.topology import make_spec
from study_runtime import OUT, load, now, put, teacher


def _gate_risk(e0, e1, z, h0, h1, eps):
    move = eps * z
    return _energy(e0 + move, h0) + _energy(e1 - move, h1)


@torch.no_grad()
@torch.autocast("cpu", enabled=False)
def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
    assert load(OUT / "stage0/collection.json")["status"] == "passed"
    torch.set_num_threads(16)

    t0 = time.monotonic()
    print(now(), "EXP-Q17 Part A: loading teacher and 144 regularized calibration Grams on CPU", flush=True)
    net = teacher()
    grams = torch.load(OUT / "moments.pt", map_location="cpu", mmap=True, weights_only=True)
    assert len(grams) == 144

    spec = make_spec("J-G")
    k = 64
    eps = 1.0 / (1.0 + math.exp(8.0))
    rows = []

    for pair in spec.groups:
        i, j = pair
        for space in SPACES:
            key = space[0][1]
            h0 = grams[i, key].double()
            h1 = grams[j, key].double()
            h_sum = h0 + h1
            l_sum = torch.linalg.cholesky(h_sum)
            _, _, _, l_a = parallel_factors((h0, h1), pooled=True)
            _, _, _, l_p = parallel_factors((h0, h1), pooled=False)

            for module, name in space:
                path = f"{module}.{name}"
                w0_bf16 = net.model.layers[i].get_submodule(path).weight
                w1_bf16 = net.model.layers[j].get_submodule(path).weight
                w0 = w0_bf16.double()
                w1 = w1_bf16.double()
                d = w1 - w0
                w_avg = 0.5 * (w0 + w1)
                c_h = w0 + torch.cholesky_solve((d @ h1).T, l_sum).T

                u_a, _ = top_left(d @ l_a, k)
                z_a = u_a @ (u_a.T @ d)
                u_p, _ = top_left(d @ l_p, k)
                z_p = u_p @ (u_p.T @ d)

                core_pg = w0 + 0.5 * (d - z_a)
                core_pog = w0 + torch.cholesky_solve(((d - z_a) @ h1).T, l_sum).T
                core_jg = w0 + torch.cholesky_solve(((d - z_p) @ h1).T, l_sum).T

                r_pg = _energy(core_pg - w0, h0) + _energy(core_pg + z_a - w1, h1)
                r_pog = _energy(core_pog - w0, h0) + _energy(core_pog + z_a - w1, h1)
                r_jg = _energy(core_jg - w0, h0) + _energy(core_jg + z_p - w1, h1)

                diff_c = c_h - w_avg
                orth_diff_c = diff_c - u_a @ (u_a.T @ diff_c)
                e_center = _energy(orth_diff_c @ l_sum)
                e_sub = _energy((d - z_a) @ l_p) - _energy((d - z_p) @ l_p)

                excess_pg = r_pg - r_jg
                pyth_sum = e_center + e_sub
                rel_err = abs(excess_pg - pyth_sum) / max(abs(excess_pg), 1e-30)
                rel_err_vs_pg = abs(excess_pg - pyth_sum) / max(r_pg, 1e-30)
                center_step_err = abs((r_pg - r_pog) - e_center) / max(abs(r_pg - r_pog), 1e-30)
                sub_step_err = abs((r_pog - r_jg) - e_sub) / max(abs(r_pog - r_jg), 1e-30)
                assert rel_err < 1e-10, f"Closure failed at ({i},{j}) {name}: rel_err={rel_err}"

                # Native Concertina A-G (BF16 subtraction + FP32 SVD, anchored at W0)
                a_nat, b_nat = _native((w1_bf16 - w0_bf16).float(), k)
                z_ag = b_nat.double() @ a_nat.double()
                r_ag = _energy(z_ag - d, h1)
                r_ag_optcenter = _energy((d - z_ag) @ l_p)
                ag_anchoring_penalty = r_ag - r_ag_optcenter
                ag_subspace_penalty = r_ag_optcenter - r_jg

                # FP64 unweighted anchor audit (matching solver.py anchor_audit)
                u_unw, _ = top_left(d, k)
                r_unw = d - u_unw @ (u_unw.T @ d)
                r_anchor_fp64 = _energy(r_unw, h1)
                r_anchor_fp64_opt = _energy(r_unw @ l_p)
                anchor_fp64_penalty = r_anchor_fp64 - r_anchor_fp64_opt
                anchor_fp64_subspace = r_anchor_fp64_opt - r_jg

                # Finite-gate-bias gate_risk (eps = (1 + exp(8))^-1)
                gr_pg = _gate_risk(core_pg - w0, core_pg + z_a - w1, z_a, h0, h1, eps)
                gr_pog = _gate_risk(core_pog - w0, core_pog + z_a - w1, z_a, h0, h1, eps)
                gr_jg = _gate_risk(core_jg - w0, core_jg + z_p - w1, z_p, h0, h1, eps)
                gr_ag = _gate_risk(torch.zeros_like(w0), z_ag - d, z_ag, h0, h1, eps)

                rows.append(dict(
                    pair=[i, j],
                    name=name,
                    shape=list(w0.shape),
                    rank=k,
                    r_ag=r_ag,
                    r_pg=r_pg,
                    r_pog=r_pog,
                    r_jg=r_jg,
                    e_center=e_center,
                    e_sub=e_sub,
                    excess_pg_over_jg=excess_pg,
                    pythagorean_sum=pyth_sum,
                    rel_err=rel_err,
                    rel_err_vs_r_pg=rel_err_vs_pg,
                    center_step_rel_err=center_step_err,
                    sub_step_rel_err=sub_step_err,
                    center_share=e_center / excess_pg if excess_pg > 0 else 0.0,
                    sub_share=e_sub / excess_pg if excess_pg > 0 else 0.0,
                    ag_excess_over_jg=r_ag - r_jg,
                    ag_anchoring_penalty=ag_anchoring_penalty,
                    ag_subspace_penalty=ag_subspace_penalty,
                    anchor_fp64_risk=r_anchor_fp64,
                    anchor_fp64_anchoring_penalty=anchor_fp64_penalty,
                    anchor_fp64_subspace_penalty=anchor_fp64_subspace,
                    gate_risk_ag=gr_ag,
                    gate_risk_pg=gr_pg,
                    gate_risk_pog=gr_pog,
                    gate_risk_jg=gr_jg,
                    gate_penalty_ag=gr_ag - r_ag,
                    gate_penalty_pg=gr_pg - r_pg,
                    gate_penalty_pog=gr_pog - r_pog,
                    gate_penalty_jg=gr_jg - r_jg,
                ))

    assert len(rows) == 126

    def aggregate(subset):
        r_ag = sum(r["r_ag"] for r in subset)
        r_pg = sum(r["r_pg"] for r in subset)
        r_pog = sum(r["r_pog"] for r in subset)
        r_jg = sum(r["r_jg"] for r in subset)
        e_c = sum(r["e_center"] for r in subset)
        e_s = sum(r["e_sub"] for r in subset)
        exc = r_pg - r_jg
        ag_anc = sum(r["ag_anchoring_penalty"] for r in subset)
        ag_sub = sum(r["ag_subspace_penalty"] for r in subset)
        fp64_r = sum(r["anchor_fp64_risk"] for r in subset)
        fp64_anc = sum(r["anchor_fp64_anchoring_penalty"] for r in subset)
        fp64_sub = sum(r["anchor_fp64_subspace_penalty"] for r in subset)
        gr_ag = sum(r["gate_risk_ag"] for r in subset)
        gr_pg = sum(r["gate_risk_pg"] for r in subset)
        gr_pog = sum(r["gate_risk_pog"] for r in subset)
        gr_jg = sum(r["gate_risk_jg"] for r in subset)
        return dict(
            count=len(subset),
            r_ag=r_ag,
            r_pg=r_pg,
            r_pog=r_pog,
            r_jg=r_jg,
            e_center=e_c,
            e_sub=e_s,
            excess_pg_over_jg=exc,
            pythagorean_sum=e_c + e_s,
            aggregate_rel_err=abs(exc - (e_c + e_s)) / max(abs(exc), 1e-30),
            max_proj_rel_err=max(r["rel_err"] for r in subset),
            max_proj_rel_err_vs_r_pg=max(r["rel_err_vs_r_pg"] for r in subset),
            max_center_step_rel_err=max(r["center_step_rel_err"] for r in subset),
            max_sub_step_rel_err=max(r["sub_step_rel_err"] for r in subset),
            center_share=e_c / exc,
            sub_share=e_s / exc,
            pg_excess_over_jg_pct=100.0 * exc / r_jg,
            pog_excess_over_jg_pct=100.0 * (r_pog - r_jg) / r_jg,
            ag_excess_over_jg=r_ag - r_jg,
            ag_excess_over_jg_pct=100.0 * (r_ag - r_jg) / r_jg,
            ag_anchoring_penalty=ag_anc,
            ag_subspace_penalty=ag_sub,
            ag_anchoring_share=ag_anc / (r_ag - r_jg),
            ag_subspace_share=ag_sub / (r_ag - r_jg),
            anchor_fp64_risk=fp64_r,
            anchor_fp64_anchoring_penalty=fp64_anc,
            anchor_fp64_subspace_penalty=fp64_sub,
            gate_risk=dict(ag=gr_ag, pg=gr_pg, pog=gr_pog, jg=gr_jg),
            gate_penalty=dict(ag=gr_ag - r_ag, pg=gr_pg - r_pg, pog=gr_pog - r_pog, jg=gr_jg - r_jg),
        )

    by_proj = defaultdict(list)
    by_pair = defaultdict(list)
    for r in rows:
        by_proj[r["name"]].append(r)
        by_pair[f"{r['pair'][0]}-{r['pair'][1]}"].append(r)

    totals = aggregate(rows)
    elapsed = time.monotonic() - t0
    payload = dict(
        experiment="EXP-Q17-PartA",
        model="Qwen3-4B",
        dtype_math="float64",
        rank=k,
        n_pairs=18,
        n_projections=len(rows),
        calibration_inputs=262144,
        ridge="0.001 * tr(H) / d",
        gate_epsilon=eps,
        closure_tolerance=1e-10,
        closure_passed=totals["max_proj_rel_err"] < 1e-10,
        seconds=elapsed,
        totals=totals,
        by_projection={name: aggregate(subset) for name, subset in by_proj.items()},
        by_pair={pair: aggregate(subset) for pair, subset in by_pair.items()},
        projections=rows,
    )
    out_path = OUT / "receipts/QWEN3_PYTHAGOREAN_126PROJ_CPU.json"
    put(out_path, **payload)
    print(now(), f"EXP-Q17 Part A COMPLETE in {elapsed:.1f}s -> {out_path}", flush=True)
    print(
        f"TOTALS: R(A-G)={totals['r_ag']:.6f}, R(P-G)={totals['r_pg']:.6f}, "
        f"R(PO-G)={totals['r_pog']:.6f}, R(J-G)={totals['r_jg']:.6f} | "
        f"E_center={totals['e_center']:.6f} ({100*totals['center_share']:.2f}%), "
        f"E_sub={totals['e_sub']:.6f} ({100*totals['sub_share']:.2f}%) | "
        f"max_rel_err={totals['max_proj_rel_err']:.3e}",
        flush=True,
    )


if __name__ == "__main__":
    run()
