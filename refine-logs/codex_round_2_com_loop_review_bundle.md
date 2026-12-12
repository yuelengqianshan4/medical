# ARIS `research-refine` Phase 4 Re-Evaluation Bundle — `CoM-Loop` Round 2

[Round 2 re-evaluation on the same reviewer thread]

I revised the proposal based on your Round-1 Nightmare review (`6.65/10 — REVISE`), cross-examined by `writer` (`w1:p3`) and 3 independent forensic sub-agents against the executable code and newly completed Stage-D JSONs.

First, check whether the original **Problem Anchor** (3D medical foundation model report-free post-hoc loop compression & multi-task transfer) is preserved without drifting into either an ungrounded linear-algebra note or an inflated "universal teacher-beating" over-claim.
Second, judge whether every mathematical, code-to-text, statistical, and experimental-design objection from Round 1 is now resolved cleanly and parsimoniously.

## Key Changes Made in Round 1 Refinement
1. **Exact Mathematical Scope & Anderson–Duffin Attribution**: Replaced over-claimed novelty/covariance/saddle wording with Proposition 1 (citing Anderson & Duffin 1969 for $H_\parallel = H_1(H_1+H_2)^{-1}H_2$, scoping optimality strictly to the fixed-ridge-uncentered-second-moment two-matrix rank-$r$-residual quadratic problem, framing odd/even as an energy-balanced partition among optimal $(r,r)$ splits of the top-$2r$ subspace, renaming `SharedLarge` to Rank-$r$ Shared-Factor Subspace Ceiling, scoping `4×3` as a 3-step ALS heuristic extension, and separating `160³` `0.972715` vs `192³` `0.972408` [`23/24`] on the 24-patient fixed-crop selection set).
2. **1-to-1 Code-to-Equation Fidelity**: Fixed `SignedReadoutMemory` to exact `D: 1728->32, U: 32->864` (`83,808` params = `0.0856%`) conditioned on `[h - f, h + e_k]`; explicitly listed both depth-specific parameter families (`6.25M` folded adapters + `83.8K` readout); renamed the `682`-row matrix to what `viewcache.py:35` actually builds (**patient-masked teacher 3D image embedding bank**, `0` text encoder calls); renamed `0.05` regularization to **Stage-B anchored decoupled shrinkage**; distinguished `-32.63%` parameter/storage savings from `-2.15%` unmerged-adapter training VRAM (noting inference-time $C + B_k A_k$ pre-merging); and corrected *Recursive CLIP* (`arXiv:2610.34563`) visual compression (`-49.4%`, distilled non-recursive comparator).
3. **Radical Simplification & Honest Statistical Framing**:
   - Downgraded `SignedReadoutMemory` to a **provisional supporting component** gated by the already-running bit-matched native `150ep` dense segmentation control `Lung_H_6x2_NoMem_150ep` (`outputs/engineer/com-loop-stagec/lung-controls/Lung_step20.json`, matching stream `b8ea83da74853016` and decoder `d6b8e504be21a2e0`); deleted quantile "bimodality" and Nodule "boundary" claims.
   - Demoted Stage-B core thawing (`H_6x2` vs `F_6x2` near-tie) to an optional ablation and removed `Dynamic-Voronoi` skipping from the causal method story.
   - Reconciled `A6000s` (`allow_tf32=False` in `benchmark.py:357`) vs `4090s` (`allow_tf32=True` in `run_staged_moats.py`) on `NoduleMNIST3D` seed-17 and framed 3-seed `Nodule` (`+0.564 pp [-0.392, +1.619]`) + `CT-RATE` (`ZS18 +0.038 pp`, `LP18 -0.311 pp`, `R@10 -1.53/-1.79 pp` vs `>11 pp` naive drop) honestly without statistical-equivalence/superiority inflation.
4. **Upgraded `Moat D2-v2` Specification & Dual-Hypothesis Read-Only `150ep` Probe**:
   - Specified `Moat D2-v2` with exact parameter-matched `LLM_AttentionHeavy` (`>= 6.25M / 5.16M`), removal of the extra $H_\parallel$ ridge, physical `5×2` shared-core execution, and native natural-image 2D CLIP zero-shot image-text evaluation, while documenting the denominator difference behind rank-64 percentages.
   - Pre-registered the conditional post-`LUNG_150EP_NATIVE_BENCHMARK.json` read-only 10-batch probe testing **both** your shared-core visit-interference hypothesis ($\rho_{\text{loop}} = \cos(g_C^{(1)}, g_C^{(2)})$ → $\eta_{\text{core}} = \eta_t/2$) AND the empirical `+0.35` asymmetric readout cap saturation observed in `Lung_H_6x2_150ep.json` (`p50 = +0.336, p90 = +0.3495`, attenuating $\delta'(z)$ by `20×–630×` → symmetric $\delta = \tanh(z/2) \in (-1, +1)$), strictly choosing **at most one** zero-bloat single-variable ablation if needed.

Revised proposal path (read this file yourself, along with `.aris/workbench/outputs/writer/COM_LOOP_IDEA_REFINE_R1.md` and `outputs/engineer/com-loop-stagec/lung-controls/Lung_step20.json` if helpful):
`/Users/moon/.gemini/antigravity/scratch/superaris-workspace/refine-logs/round-1-com-loop-refinement.md`

Please:
- Re-score the same 7 dimensions (`Problem Fidelity 15%`, `Method Specificity 25%`, `Contribution Quality 25%`, `Frontier Leverage 15%`, `Feasibility 10%`, `Validation Focus 5%`, `Venue Readiness 5%`) and weighted **OVERALL SCORE**
- Note clearly how much of any remaining `Venue Readiness` deduction is purely waiting on the in-flight `150ep` full-volume evaluations (`Lung` at Ep 145/150 right now, `Hepatic` running on `3090`, `KiTS23` queued next) vs any remaining methodological/conceptual defect in the proposal itself!
- Evaluate the two-branch read-only probe ($\eta_{\text{core}} = \eta_t/2$ vs symmetric $\delta \in (-1, +1)$ cap release): is that pre-registered decision rule scientifically sound and free of kitchen-sink risk?
- State whether the Problem Anchor is preserved, whether the dominant contribution is sharp, and use the strict verdict rule (`READY` if overall score >= 9 and no blocking methodological issue remains; otherwise `REVISE` with exact remaining items).
