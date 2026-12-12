# Refinement Report — `Elastic-Loop COLIPRI`

**Problem**: Post-hoc weight-inherited loopification of `COLIPRI-CRM / PrimusV1-M` (16× `EvaBlock`, `145.3M`) into a single efficient, inference-depth-adaptive looped backbone for 3D multi-task medical imaging.
**Initial Approach**: Stage-2 post-mortem v5 proposal (after Stage-0 `SymBasis`/`FocusLoop` FAIL, Stage-1 `AMR` KILL, Stage-2 `S2a` `67.68%` / `cos=0.999`, `S1f` FAIL, and `S1`/`S1c` `InductorError`).
**Date**: 2026-12-10
**Rounds**: 3 / 5
**Final Score**: **9.00 / 10**
**Final Verdict**: **READY** *(method & validation design READY; empirical GO/PIVOT pending GPU availability on `A6000s`)*

## Output Files
- Canonical clean final proposal: [FINAL_PROPOSAL.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/refine-logs/FINAL_PROPOSAL.md)
- Review summary: [REVIEW_SUMMARY.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/refine-logs/REVIEW_SUMMARY.md)
- Score history: [score-history.md](file:///Users/moon/.gemini/antigravity/scratch/superaris-workspace/refine-logs/score-history.md)
- Round artifacts: `round-0-initial-proposal.md`, `round-1-review.md`, `round-1-refinement.md`, `round-2-review.md`, `round-2-refinement.md`, `round-3-review.md`

## Score Evolution

| Round | Problem Fidelity | Method Specificity | Contribution Quality | Frontier Leverage | Feasibility | Validation Focus | Venue Readiness | Overall | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 7 | 4 | 6 | 7 | 6 | 7 | 6 | **5.85** | REVISE |
| 2 | 9 | 7 | 8 | 8 | 9 | 8 | 8 | **8.00** | REVISE |
| 3 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | **9.00** | **READY** |

## Method Evolution Highlights
1. **Deleted Staged/PhaseODE & Transition Bridges → Pure Cyclic Prefix-Nested Recurrence**: Resolved the mathematical contradiction between staged unrolling and prefix-nesting, cutting new encoder parameters down to `20.7K` per-step outer `LayerNorm`s.
2. **Deleted Separate `1.2M` `L8` Decoder → 2-Output Pre-Coda Volumetric Gate `(g_fg, g_hard)` (`1,730` params)**: Overcame Amdahl's Law (`1.54×` ceiling with full `Coda+PatchDecode`) by skipping `Coda+PatchDecode` on pure-background windows (Tier 0) and routing hard/small-lesion windows via dataset-agnostic online `L8`-loss self-supervision (Tier 2) with 0% wasted recomputation.
3. **Eliminated Training & Eval Traps**: Replaced in-graph backward hooks with post-backward `p.grad.div_(3)` outside `torch.compile`, fixed Stage-I `h_6` target conflict (`Cycle k → T_{5+4(k-1)}`), separated Regime-A (`Loop-Once`) vs Regime-B (non-destructive dense fine-tuning), and removed 391-patient E0 clinical probe leakage for Stage-II models.

## Remaining Empirical Gate (Next Execution Steps)
1. Finish `engineer`'s pure-code `InductorError` fix (`outputs/engineer/STAGE2_INDUCTOR_FIX.md`).
2. Once `A6000s` GPUs free up, run fixed **`S1c ‖ S1`** (with prefix-consistent Stage-I alignment for `S1c` and post-backward `p.grad.div_(r_eff)`):
   - **GO**: `S1c ≥ 70.68%` Mean FG (`S2a + 3.0 pp`) & `≥ 54.00%` Tumor (`S2a + 2.0 pp`) → launch **E2** with 2-output Pre-Coda Gate `(g_fg, g_hard)` + 2-tier ablation.
   - **PIVOT**: `S1c` within `S2a ± 1.5 pp` → launch **Middle-Band 12-block Prefix Loop** (`Prelude[0..5] → Middle[6..9]^r → Coda[10..15]`, Tier-0 skip on `h_6`, `L12/L16/L20`).
3. Verify official 30,522-vocab BERT tokenizer and score all 311 E0 validation crops (`< 1 min` compute).
