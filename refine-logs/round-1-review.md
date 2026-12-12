# Round 1 Independent Method Review

- **Reviewer**: Fresh-context independent reviewer subagent (`9346e6f9-5cc5-42b5-a2ea-3d896f8d6939`, read-only, zero prior conversation history)
- **Review Independence**: `same-family` (`acceptance_status: provisional` per ARIS coordination contract; cross-family Codex is currently assigned to the active `engineer` pane `w1:p2`)
- **Overall Score**: **5.85 / 10**
- **Verdict**: **REVISE**

## Parsed Scores

| Dimension | Weight | Score |
|---|---:|---:|
| Problem Fidelity | 15% | 7 |
| Method Specificity | 25% | 4 |
| Contribution Quality | 25% | 6 |
| Frontier Leverage | 15% | 7 |
| Feasibility | 10% | 6 |
| Validation Focus | 5% | 7 |
| Venue Readiness | 5% | 6 |
| **Overall** | **100%** | **5.85** |

## Critical Action Items
1. **[CRITICAL] Resolve Staged vs. Prefix-Nesting contradiction**: Commit cleanly to **Cyclic Prefix-Nested Recurrence** (`Prelude[0,1] → Core[3,6,9,11]^r → Coda[14,15]`, `r ∈ {1,2,3}` → `L8, L12, L16`). Demote Staged `S1` to a non-prefix-nested E1 ablation; delete unspecified transition projections (`~212K`), keeping only per-step outer `LayerNorm` (`20.7K`).
2. **[CRITICAL] Fix `h_6` / `Coda` exit interface & Amdahl's Law**: Delete the separate `1.2M` `L8` `PatchDecode` head. Add a tiny pre-Coda foreground gate (`Linear(864→1)` + top-k/max pool, `<1K` params) on `h_6` with 3-tier routing: pure background (`< τ_bg`) skips `Coda` + `PatchDecode` entirely (6 blocks, 0 decoder); easy foreground (`τ_bg ≤ s < τ_deep`) exits via shared `Coda + PatchDecode` (8 blocks); hard/lesion (`≥ τ_deep`) continues `h_6 → Core^2 → Coda + PatchDecode` (16 blocks, 0% wasted recomputation). Report both GPU-inference and end-to-end 98-case speedups.
3. **[CRITICAL] Fix `1/r` hook & `e_T` teacher anchor**: Replace in-graph backward hooks with 2-line post-backward `p.grad.div_(r_eff)` outside `torch.compile`. Clarify `e_T` as online `torch.no_grad()` frozen teacher forward (or deterministic seed-matched cache when using a fixed augmentation stream) with `pooler/projector` explicitly frozen; specify exact Stage-I `ℓ_m`, loss weights, and `α=0.5`.
4. **[CRITICAL] Sharpen ONE dominant contribution & fix 12-block pivot drift**: Demote `1/r` and `λ(1-cos)` to clean training recipes; clarify 12-block pivot's efficiency/extrapolation story explicitly.
5. **[IMPORTANT] Separate Stage-I vs Stage-II multi-task regimes, fix E0 391-patient leakage, and unblock official tokenizer** before claiming VLM preservation.

<details>
<summary>Raw Reviewer Response (Verbatim)</summary>

# Round 1 Senior Reviewer Critique — `Elastic-Loop COLIPRI`

## Score Summary

| # | Dimension | Weight | Score (1–10) | Weighted |
|---|---|---:|---:|---:|
| 1 | Problem Fidelity | 15% | 7 | 1.05 |
| 2 | Method Specificity | 25% | 4 | 1.00 |
| 3 | Contribution Quality | 25% | 6 | 1.50 |
| 4 | Frontier Leverage | 15% | 7 | 1.05 |
| 5 | Feasibility | 10% | 6 | 0.60 |
| 6 | Validation Focus | 5% | 7 | 0.35 |
| 7 | Venue Readiness | 5% | 6 | 0.30 |
| | **OVERALL SCORE** | **100%** | | **5.85 / 10** |

**Verdict: REVISE** — The core Problem Anchor and **cyclic prefix-nested post-hoc loopification** are sound and worth pursuing, so this is not a full RETHINK. However, the proposal currently contains **three CRITICAL mathematical/architectural contradictions** (Staged vs. Prefix-Nesting, `h_6`/`Coda` compute accounting & Amdahl's Law vs. the `1.4×` speedup claim, and `e_T_cached` on random augmentations) plus an unaddressed conflict between the 12-block pivot and the speedup goal. Fix these cleanly before rerunning `S1`/`S1c` and E2.

### Key Critiques & Fixes
- **Problem Fidelity (7)**: Separate Stage-I `Loop-Once` cross-task backbone from Stage-II non-destructive dense fine-tuning; restrict 391-patient E0 clinical probe to unlabeled/frozen checkpoints and evaluate Stage-II clinical probes on the 98 held-out patients only.
- **Method Specificity (4)**: Only Cyclic `[3,6,9,11]^r` is strictly prefix-nested (`h_6` after 6 blocks). Use pre-Coda lightweight foreground gate (`Linear(864→1)`) on `h_6` with shared `Coda+PatchDecode` and background skipping. Replace backward hooks with post-backward `p.grad.div_(r_eff)` outside `torch.compile`. Specify exact `ℓ_m`, weights, `α`, frozen `pooler/projector`, and online `torch.no_grad()` teacher forward.
- **Contribution Quality (6)**: One dominant contribution = Prefix-Nested Post-Hoc Loopification for 3D Medical VLMs; demote `1/r` and `λ(1-cos)` to training hygiene; resolve 12-block pivot speedup ceiling (`16/12 = 1.33×`).
- **Frontier Leverage (7)**: Unblock official 30,522-vocab BERT tokenizer and score all 311 E0 validation crops.
- **Feasibility (6)**: Account for Amdahl's Law (`6.68 / 4.33 = 1.54×` ceiling with full `Coda+PatchDecode`); skip `Coda+PatchDecode` on pure-background windows (`< τ_bg`) to push real end-to-end speedup to `1.4×–1.7×`; account for online teacher compute.
- **Validation Focus (7)**: Add `1/r` ablation or treat as standard recipe; evaluate `cos_proj` on all 311 E0 validation crops.
- **Venue Readiness (6)**: Pending `S1c > S2a` and tokenizer unblock.

</details>
