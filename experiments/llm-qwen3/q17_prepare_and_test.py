"""EXP-Q17 Part B prep: build P-G and PO-G folds via production convert() and run all mandatory unit gates."""
import os
import time

import torch

from qwen3_comfold import convert as convert_mod
from qwen3_comfold.moments import SPACES
from qwen3_comfold.solver import solve_pair as orig_solve_pair
from qwen3_comfold.topology import make_spec, verify_schema
from study_runtime import FOLDS, OUT, S0, disk, load, now, put, save_torch, teacher


@torch.no_grad()
@torch.autocast("cpu", enabled=False)
def run():
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == ""
    assert load(S0 / "collection.json")["status"] == "passed"
    torch.set_num_threads(16)

    t0 = time.monotonic()
    print(now(), "EXP-Q17 Part B prep: loading teacher and 144 calibration Grams on CPU", flush=True)
    net = teacher()
    grams = torch.load(OUT / "moments.pt", map_location="cpu", mmap=True, weights_only=True)
    assert len(grams) == 144

    spec_pg = make_spec("P-G")
    spec_pog = make_spec("PO-G")

    # Capture exact pre-BF16 float64 outputs from production convert() without redundant decompositions
    captured = {"P-G": [], "PO-G": []}
    active_arm = [None]

    def spy_solve_pair(*args, **kwargs):
        core, branches, audit = orig_solve_pair(*args, **kwargs)
        captured[active_arm[0]].append((core.clone(), branches[1][0].clone(), branches[1][1].clone()))
        return core, branches, audit

    disk()
    convert_mod.solve_pair = spy_solve_pair
    try:
        active_arm[0] = "P-G"
        t_pg = time.monotonic()
        student_pg, info_pg = convert_mod.convert(net, spec_pg, grams)
        sec_pg = time.monotonic() - t_pg

        active_arm[0] = "PO-G"
        t_pog = time.monotonic()
        student_pog, info_pog = convert_mod.convert(net, spec_pog, grams)
        sec_pog = time.monotonic() - t_pog
    finally:
        convert_mod.solve_pair = orig_solve_pair

    assert len(captured["P-G"]) == 126 and len(captured["PO-G"]) == 126

    # Gate 1 & Gate 2: pre-BF16 float64 normal-equation and (I - Q_A)(C_H - W_avg) checks across all 126 projections
    max_normal_abs = 0.0
    max_sym_normal_abs = 0.0
    max_orth_abs = 0.0
    max_rel_grad = 0.0
    max_adapter_pre_diff = 0.0
    worst_normal = None
    worst_sym_normal = None
    worst_orth = None
    idx = 0
    for pair in spec_pg.groups:
        i, j = pair
        for space in SPACES:
            key = space[0][1]
            h0 = grams[i, key].double()
            h1 = grams[j, key].double()
            h_sum = h0 + h1
            l_sum = torch.linalg.cholesky(h_sum)

            for module, name in space:
                path = f"{module}.{name}"
                w0d = net.model.layers[i].get_submodule(path).weight.double()
                w1d = net.model.layers[j].get_submodule(path).weight.double()
                core_pg, a_pg, b_pg = captured["P-G"][idx]
                core_pog, a_pog, b_pog = captured["PO-G"][idx]
                idx += 1

                assert torch.equal(a_pg, a_pog), f"Pre-cast A.1 mismatch at ({i},{j}) {name}"
                assert torch.equal(b_pg, b_pog), f"Pre-cast B.1 mismatch at ({i},{j}) {name}"
                max_adapter_pre_diff = max(
                    max_adapter_pre_diff,
                    float((a_pg - a_pog).abs().max()),
                    float((b_pg - b_pog).abs().max()),
                )

                z_a = b_pg @ a_pg
                u_a = b_pg / b_pg.norm(dim=0, keepdim=True)
                d = w1d - w0d
                rhs = w0d @ h0 + (w1d - z_a) @ h1
                normal_eq = torch.cholesky_solve(rhs.T, l_sum).T
                sym_normal = (w1d - z_a) - torch.cholesky_solve(((d - z_a) @ h0).T, l_sum).T
                grad_norm = ((core_pog - w0d) @ h0 + (core_pog + z_a - w1d) @ h1).norm()
                grad_denom = (w0d @ h0).norm() + ((w1d - z_a) @ h1).norm()
                c_h = w0d + torch.cholesky_solve((d @ h1).T, l_sum).T
                w_avg = 0.5 * (w0d + w1d)
                diff_c = c_h - w_avg
                orth = core_pg + (diff_c - u_a @ (u_a.T @ diff_c))

                err_norm = float((core_pog - normal_eq).abs().max())
                err_sym = float((core_pog - sym_normal).abs().max())
                err_orth = float((core_pog - orth).abs().max())
                rel_grad = float(grad_norm / grad_denom.clamp_min(1e-30))
                if err_norm > max_normal_abs:
                    max_normal_abs = err_norm
                    worst_normal = [i, j, name, err_norm]
                if err_sym > max_sym_normal_abs:
                    max_sym_normal_abs = err_sym
                    worst_sym_normal = [i, j, name, err_sym]
                if err_orth > max_orth_abs:
                    max_orth_abs = err_orth
                    worst_orth = [i, j, name, err_orth]
                max_rel_grad = max(max_rel_grad, rel_grad)

    assert idx == 126
    assert max_sym_normal_abs < 1e-11, f"Symmetric normal eq gate failed worst={worst_sym_normal}"
    assert max_orth_abs < 1e-11, f"Orthogonal shift gate failed worst={worst_orth}"
    assert max_rel_grad < 1e-13, f"First-order optimality gate failed: {max_rel_grad}"
    assert max_normal_abs < 1e-10, f"Unshifted normal eq gate failed worst={worst_normal}"
    print(
        now(),
        f"Pre-BF16 unit gates PASSED on all {idx} projections: "
        f"max_sym_normal_abs={max_sym_normal_abs:.3e}, max_orth_abs={max_orth_abs:.3e}, "
        f"max_rel_grad={max_rel_grad:.3e}, max_unshifted_normal_abs={max_normal_abs:.3e}",
        flush=True,
    )

    # Gate 3: Schema parity (Delta = 0 vs A-G & J-G)
    rep_pg = verify_schema(student_pg, spec_pg, dtype=torch.bfloat16)
    rep_pog = verify_schema(student_pog, spec_pog, dtype=torch.bfloat16)
    assert all(torch.isfinite(p).all() for p in student_pg.parameters())
    assert all(torch.isfinite(p).all() for p in student_pog.parameters())
    ref_ag = load(S0 / "A-G/conversion.json")["ledger"]
    ref_jg = load(S0 / "J-G/conversion.json")["ledger"]
    for label, rep in (("P-G", rep_pg), ("PO-G", rep_pog)):
        assert rep["parameters"] == 2_273_787_896, f"{label} params {rep}"
        assert rep["tensors"] == 1028, f"{label} tensors {rep}"
        assert rep == ref_ag == ref_jg, f"{label} schema differs from A-G/J-G: {rep}"

    # Gate 4: Bit-identical 252 adapter tensors and 504 gate tensors (and all non-base tensors)
    p_pg = dict(student_pg.named_parameters())
    p_pog = dict(student_pog.named_parameters())
    assert p_pg.keys() == p_pog.keys()
    n_adapters = n_gates = n_other_equal = n_base_diff = n_base_same = 0
    for name in p_pg:
        if ".A." in name or ".B." in name:
            assert torch.equal(p_pg[name], p_pog[name]), f"BF16 adapter mismatch: {name}"
            n_adapters += 1
        elif ".Wg." in name or ".gb." in name:
            assert torch.equal(p_pg[name], p_pog[name]), f"BF16 gate mismatch: {name}"
            n_gates += 1
        elif ".base.weight" in name:
            if torch.equal(p_pg[name], p_pog[name]):
                n_base_same += 1
            else:
                n_base_diff += 1
        else:
            assert torch.equal(p_pg[name], p_pog[name]), f"BF16 non-base mismatch: {name}"
            n_other_equal += 1

    assert n_adapters == 252, f"Expected 252 adapter tensors, got {n_adapters}"
    assert n_gates == 504, f"Expected 504 gate tensors, got {n_gates}"
    assert n_base_diff + n_base_same == 126 and n_base_diff > 0

    for arm, student, info, rep, sec in (
        ("P-G", student_pg, info_pg, rep_pg, sec_pg),
        ("PO-G", student_pog, info_pog, rep_pog, sec_pog),
    ):
        fold_path = FOLDS / f"{arm}.pt"
        save_torch(fold_path, dict(spec=student.fold_spec.to_dict(), state_dict=student.state_dict()))
        put(S0 / arm / "conversion.json", status="passed", ledger=rep, seconds=sec, audit=info)
        print(now(), f"Saved fold {fold_path} ({fold_path.stat().st_size / 2**30:.3f} GiB)", flush=True)

    receipt = dict(
        experiment="EXP-Q17-UnitGates",
        status="passed",
        n_projections=idx,
        pre_bf16_max_abs_sym_normal_eq=max_sym_normal_abs,
        pre_bf16_max_abs_unshifted_normal_eq=max_normal_abs,
        pre_bf16_worst_unshifted_normal=worst_normal,
        pre_bf16_max_rel_normal_grad=max_rel_grad,
        pre_bf16_max_abs_orth_shift=max_orth_abs,
        pre_bf16_tolerance=1e-11,
        pre_bf16_adapter_max_diff=max_adapter_pre_diff,
        bf16_adapter_tensors_equal=n_adapters,
        bf16_gate_tensors_equal=n_gates,
        bf16_other_nonbase_tensors_equal=n_other_equal,
        bf16_base_weight_tensors_differing=n_base_diff,
        bf16_base_weight_tensors_unchanged=n_base_same,
        ledger_pg=rep_pg,
        ledger_pog=rep_pog,
        delta_scalars_vs_AG_JG=0,
        delta_tensors_vs_AG_JG=0,
        conversion_seconds=dict(pg=sec_pg, pog=sec_pog),
        total_seconds=time.monotonic() - t0,
        disk_free_gib=disk(),
    )
    out_path = OUT / "receipts/Q17_UNIT_GATES.json"
    put(out_path, **receipt)
    print(now(), f"ALL EXP-Q17 UNIT GATES PASSED -> {out_path}", flush=True)


if __name__ == "__main__":
    run()
