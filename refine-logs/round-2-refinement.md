# Round 2 Refinement — `Elastic-Loop COLIPRI`

## Problem Anchor
- **Bottom-line problem**: Transform an existing non-looped pretrained 3D medical vision-language foundation Transformer (`COLIPRI-CRM / PrimusV1-M`, 16× `EvaBlock`, `D=864`, `145.3M` params) into a parameter-shared **Looped Transformer** via weight inheritance and lightweight adaptation, so that **one loopified foundation backbone** achieves both high efficiency / inference-depth adaptivity and strong **multi-task downstream transfer** (3D volumetric segmentation + 3D clinical classification + zero-shot image-text retrieval/classification).
- **Must-solve bottleneck**: Three empirically verified bottlenecks on `COLIPRI-CRM` / KiTS23:
  1. **Irreducible 3D Depth Gap**: Directly halving depth to 8 non-looped blocks (`S2`) drops 98-case Mean FG by `-12.33 pp` (`75.71% → 63.38%`) and Tumor Dice by `-18.22 pp` (`63.68% → 45.46%`). Even after 1,000-step unlabeled teacher alignment (`S2a`, reaching `cos_proj=0.9988`), the 8-block non-looped model STILL suffers an **`-8.03 pp` Mean FG / `-11.68 pp` Tumor ceiling** (`67.68% / 52.00%`) because 3D tumor/boundary reasoning requires deep iterative computation.
  2. **Multimodal Forgetting vs. Adaptation Collapse**: Full dense fine-tuning destroys the 3D VLM embedding space (`cos_proj: 1.00 → 0.483` in `S0`, `0.584` in `S2a`), while freezing the looped core with rank-16 step-specific LoRA (`S1f`, `3.18M` trainable) collapses segmentation (`46.18%` FG, `-21.50 pp` vs `S2a`) and still drifts (`cos_proj=0.850`).
  3. **3D Sliding-Window Compute Mismatch**: Full-volume 3D inference evaluates `9,949` overlapping `160³` windows (98 cases), ~70% of which are background/simple anatomy where an 8-layer pass is `1.90×` faster, yet fixed 16-layer models pay full depth everywhere and non-nested loops must recompute from scratch when deepening.
- **Non-goals**:
  - Not training a 3D foundation model from scratch; must inherit weights from `COLIPRI-CRM` (`model.safetensors`).
  - Not building a segmentation-only spatial token router (`FocusLoop`/`AMR-Loop3D` falsified: 12–18% boundary recall, `0.81×` end-to-end slowdown) or static low-rank weight basis (`SymBasis` falsified: inter-layer weights near-orthogonal, 31% energy).
  - Not downloading TB-scale pretraining datasets or relying on 150ep task-specific segmentation teacher KD during pilot validation.
- **Constraints**:
  - Compute: `A6000s` only (2× RTX PRO 6000 Blackwell 96GB), existing `.conda/envs/primus/bin/python`, pilot runs `≤ 2 h`, zero edits to original baseline code.
  - Data: KiTS23 fold 0 (`391` train / `98` val, `kits23.json` clinical labels, `0 GB` download) + existing 581-key `COLIPRI` dual-encoder weights + optional lightweight `< 5 GB` cross-dataset transfer (BTCV / MSD Pancreas / MedMNIST3D).
  - Venue bar: CVPR / ICLR / MICCAI top-venue methodological rigor (fair equal-distillation controls, no overstated math, real wall-clock speedups).
- **Success condition**: On a fair matched-budget protocol, a single weight-inherited looped `COLIPRI` backbone (1) closes a substantial share of the `-8.03 pp` FG / `-11.68 pp` Tumor Depth Gap over the equally-aligned 8-block shallow control `S2a` (`≥ +3.0 pp` FG and `≥ +2.0 pp` Tumor, or via the pre-registered 12-block middle-loop pivot if 8-block recurrence hits an iso-depth capacity wall); (2) enables **zero-recompute prefix-nested anytime early exit** (`L8 → L16`) delivering `≥ 1.4×` real end-to-end 98-case wall-clock speedup at `≤ 0.5 pp` FG drop; and (3) transfers cleanly across 3D segmentation, clinical classification, and zero-shot VLM tasks while preserving `cos_proj ≥ 0.90`.

## Anchor Check
- **Original bottleneck**: Preserved verbatim with zero drift.
- **Why the revised method still addresses it**: Fixing the Stage-I `h_6` target conflict and upgrading the pre-Coda gate to a 2-output `(g_fg, g_hard)` head directly sharpens both depth recovery and easy-vs-hard volumetric routing without adding structural bloat.
- **Reviewer suggestions rejected as drift**: None.

## Simplicity Check
- **Dominant contribution after revision**: **Prefix-Nested Cyclic Post-Hoc Loopification with 2-Output Pre-Coda Volumetric Gating (`Elastic-Loop COLIPRI`)**.
- **Components changed**: Gate output dim `1 → 2` (`865 → 1,730` params; total new encoder params = **`22,466` = `0.031%`** of `73.5M`). Zero new decoders, zero extra forward passes (single shared `h_6` pass in E2, online `y_hard` computed for free from `L8` loss).

## Changes Made

### 1. Stage-I Prefix-Consistent Intermediate Supervision (Fixes Bug A)
- **Reviewer said**: Supervising `Cycle1` (`h_6`) against `T11` (`r=1`), `T7` (`r=2`), and `T5` (`r=3`) pulls the exact same deterministic tensor toward three conflicting teacher layers.
- **Action**: Locked cycle-boundary MSE strictly to prefix-consistent teacher layers: `Cycle k → T_{5 + 4(k-1)}` (`Cycle1 → T5`, `Cycle2 → T9`, `Cycle3 → T13`), while all depths `r ∈ {1, 2, 3}` receive full output alignment (`L_dense_cos` vs `T15` + `L_pool_cos` vs `e_T`) after `Coda[14,15]`.

### 2. 2-Output Pre-Coda Gate `(g_fg, g_hard)` with Online Self-Supervision (Fixes Bug B)
- **Reviewer said**: A single `has_fg` gate routes easy healthy kidneys (`g ≈ 0.999`) to `L16` and subtle `≤4 cm` tumors to `L8`.
- **Action**: Upgraded to `Linear(864 → 2)` (`1,730` params, `< 0.1 ms`):
  - `g_fg(h_6)` trained with binary `y_fg = 1[window has any foreground]` → **Tier 0** (`g_fg < τ_bg` skips `Coda[14,15] + PatchDecode`).
  - `g_hard(h_6)` trained with **dataset-agnostic online self-supervision** `y_hard = 1[L_seg_win(L8) > δ]` (with `δ` set to the running median / EMA of foreground-window `L8` loss, detached from `L8` gradients) → **Tier 2** (`g_fg ≥ τ_bg` and `g_hard ≥ τ_deep` continues `h_6 → Core^2 → Coda + PatchDecode`; else **Tier 1 `L8`**).
  - Added the zero-code **2-tier ablation** (`τ_deep = 0`: pure background skips `Coda + PatchDecode`, all foreground goes to `L16`) to E2 to cleanly separate Tier-0 background skipping from Tier-1 `L8` early exit.

### 3. Single-Pass Shared `h_6` in E2 (Fixes Minor Polish)
- **Reviewer said**: Computing `h_6` once per E2 batch and branching to `L8` and `L16` saves ~25% E2 training compute and keeps `r_eff = 3` uniform with E1.
- **Action**: Updated E2 forward pass to compute `h_6` once, branch `h_6 → Coda → PatchDecode` (`L8`, weighted `α = 0.5`) and `h_6 → Core^2 → Coda → PatchDecode` (`L16`, weighted `1.0`), with uniform post-backward `p.grad.div_(3)` on shared core blocks.

---

## Revised Proposal

# Research Proposal: Elastic-Loop COLIPRI — Prefix-Nested Cyclic Loopification and Pre-Coda Volumetric Gating for 3D Medical VLMs

## Problem Anchor
*(Identical verbatim to Round 0 above.)*

## Technical Gap
1. **Unlabeled distillation alone does not close the 3D Depth Gap**: Stage-2 `S2a` proves that an 8-block non-looped model matches 16-layer `COLIPRI-CRM` embeddings (`cos_proj = 0.9988`) via 1,000-step unlabeled alignment, yet still plateaus at `67.68%` FG / `52.00%` Tumor (`-8.03 / -11.68 pp` behind 16-layer `S0`). Static shallow models lack iterative computational depth.
2. **Prior loopification attempts failed for verifiable reasons**: `SymBasis` (near-orthogonal layer weights, 31% energy), `FocusLoop`/`AMR` (12–18% boundary recall, `0.81×` slowdown), zero-training `PhaseODE` (only 3.37% over Cycle; incompatible with prefix-nesting), and frozen-core `S1f` Loop-LoRA (`46.18%` FG, `-21.5 pp` vs `S2a`).
3. **Missing mechanism**: A **strictly prefix-nested cyclic loop** (`Prelude[0,1] → Core[3,6,9,11]^r → Coda[14,15]`) paired with a **2-output pre-Coda volumetric gate `(g_fg, g_hard)` on `h_6`** that skips `Coda + PatchDecode` on pure-background CT windows, exits easy foreground at `L8`, and continues hard/lesion windows from `h_6` to `L16` with **0% wasted recomputation**.

## Method Thesis
- **One-sentence thesis**: Restructuring a pretrained 3D medical VLM (`COLIPRI-CRM`) into a **prefix-nested cyclic looped Transformer** (`Prelude[0,1] → Core[3,6,9,11]^r → Coda[14,15]`) with a **2-output pre-Coda volumetric gate** enables a single half-parameter backbone (`73.5M`) to recover iterative 3D depth over equally-distilled shallow models, achieve real `≥ 1.4×` end-to-end 3D sliding-window acceleration with zero prefix recomputation, and transfer across segmentation, classification, and zero-shot VLM tasks.
- **Smallest adequate intervention**: Adds only **`22.5K` parameters (`0.031%`)** to 8 intact pretrained `EvaBlock`s (`20.7K` per-step outer `LayerNorm` + `1.73K` 2-output pre-Coda gate), reusing the single `Coda[14,15]` and single `PatchDecode`. Standard training hygiene (`post-backward 1/r` scaling + frozen-head online VLM anchoring) is kept distinct from the architectural contribution.

## Contribution Focus
- **Dominant contribution**: **Prefix-Nested Cyclic Post-Hoc Loopification with 2-Output Pre-Coda Volumetric Gating (`Elastic-Loop COLIPRI`)** — turning a fixed 16-layer 3D medical VLM into a single half-parameter anytime encoder (`L6-skip / L8 / L12 / L16`) with zero wasted recomputation.
- **Supporting contribution**: **Controlled Empirical Decomposition of 3D Post-Hoc Loopification** — isolating unlabeled alignment (`S2 → S2a`), cyclic recurrence (`S2a → S1c`), recurrence ordering (`S1c` vs non-nested `S1`), Tier-0 vs Tier-1/2 gating (`2-tier` vs `3-tier`), and Regime-A (`Loop-Once`) vs Regime-B (non-destructive dense fine-tuning) multi-task transfer.
- **Explicit non-contributions**: No ODE theory, no spatial token router, no frozen-core PEFT, no downstream seg-teacher KD.

## Proposed Method

### Complexity Budget
- **Reused pretrained backbone (`73.5M`, `-49.3%`)**: `Prelude[0,1]`, `Core[3,6,9,11]`, `Coda[14,15]` from 581-key `COLIPRI-CRM`; frozen `image_encoder.pooler/projector` and `text_encoder`.
- **New trainable encoder components (`22,466` params = `0.031%`)**:
  1. Per-step outer `LayerNorm` for up to `r=3` cycles (`12 × 2 × 864 = 20,736` params).
  2. 2-output Pre-Coda volumetric gate on `h_6`: `Linear(864 → 2)` + spatial top-k (`k=64`) mean pooling (`1,730` params, `< 0.1 ms`).
- **Shared task decoder**: Single standard `PatchDecode` (`1.2M`, identical to `S0/S2/S2a`; NO separate `L8` decoder).

### System Overview
```
Input 3D CT Window (160³, 20³=8000 tokens, 3D RoPE)
   │
   ▼
[Shared Prefix — 6 blocks, zero recomputation]
   Prelude[0,1] ──► Core[3 → 6 → 9 → 11] (cycle 1) ──► state h_6
                                                          │
                              2-Output Pre-Coda Gate (g_fg, g_hard) on h_6 (<0.1 ms)
              ┌───────────────────────────────────────────┼───────────────────────────────────────────┐
              ▼ g_fg < τ_bg (~50% pure bg)                ▼ g_fg ≥ τ_bg & g_hard < τ_deep (~20-25%)   ▼ g_fg ≥ τ_bg & g_hard ≥ τ_deep (~25-30%)
     [Tier 0: Skip Coda & Decoder]              [Tier 1: Fast L8 Exit]                      [Tier 2: Deep L16 Continuation]
     Emit zero foreground logits                h_6 → Coda[14,15] → PatchDecode             h_6 → Core[3,6,9,11]^2 → Coda[14,15] → PatchDecode
     (6 blocks, 0 decoder)                      (8 blocks, 1 decoder)                       (16 blocks, 1 decoder, 0% wasted compute)
```

### Core Mechanism & Training Recipe

#### Stage I — Unlabeled Multi-Depth Cyclic Self-Alignment (`Loop-Once`, 0 labels, ~20 min)
- **Data**: 391 unlabeled KiTS23 CT volumes (`16,000` crops, global `B=16`, `1,000` AdamW steps, `LR=1e-4`, `wd=0.05`, `BF16`).
- **Depth sampling**: Uniformly sample `r ∈ {1 (L8), 2 (L12), 3 (L16)}` per batch.
- **Prefix-consistent teacher taps (`ℓ_k`)** from frozen 16-layer `COLIPRI-CRM`:
  - For every executed cycle `k ∈ {1, ..., r}`, supervise normalized cycle output strictly against `T_{5 + 4(k-1)}` (`Cycle1 → T5`, `Cycle2 → T9`, `Cycle3 → T13`), guaranteeing zero gradient conflict on deterministic prefix `h_6` across `r ∈ {1,2,3}`.
  - After `Coda[14,15]`, apply output dense cosine loss `1 - cos_dense(Z_S,out^(r), Z_T,15)` and global pooler cosine loss `1 - cos(e_S^(r), e_T)` (frozen `pooler`).
  - Loss weights: `1.0 · L_mid_mse + 1.0 · L_dense_cos + 1.0 · L_pool_cos`.
- **Output**: Single **Regime-A `Loop-Once` foundation checkpoint** (`73.5M`) used directly for zero-shot VLM retrieval, clinical probing, and cross-dataset transfer (BTCV / MSD Pancreas).

#### Stage II — Non-Destructive Downstream Adaptation (`Transfer-Many`)
- **Shared E1 / E2 recipe**: `3,750` updates, `B=4` (`15,000` crops, `33%` foreground oversampling), seed 17, peak `LR=1.41e-4` (10% warmup + poly 0.9), AdamW `(0.9, 0.98)`, `wd=0.05`, clip `1.0`.
- **Frozen VLM readout**: `image_encoder.pooler` and `projector` remain **strictly frozen** to lock `e_S` to the `text_encoder` subspace.
- **Single-Pass Shared-Prefix E2 Forward & Loss**:
  Compute `h_6` **once** per batch, branch to `L8` (`h_6 → Coda → PatchDecode`) and `L16` (`h_6 → Core^2 → Coda → PatchDecode`). Train gate on `h_6.detach()` (so gate loss never distorts encoder features):
  `L_total = L_seg(L16) + 0.5 · L_seg(L8) + 0.2 · [BCE(g_fg, y_fg) + y_fg · BCE(g_hard, y_hard)] + 0.1 · (1 - cos(e_S^(L16), e_T))`
  where `y_fg = 1[window has foreground]`, `y_hard = 1[L_seg_win(L8).detach() > δ_ema]` (`δ_ema` = running EMA of foreground-window `L8` loss, dataset-agnostic), and `e_T` is computed via an **online `torch.no_grad()`** forward pass of frozen `COLIPRI-CRM` (`+~10 min` wall-clock, or deterministic seed-matched cache when matching E1's fixed stream).
- **Post-Backward `1/r` Gradient Normalization (Zero Graph Breaks)**:
  Zero in-graph backward hooks. Immediately after `loss.backward()` and before `clip_grad_norm_`, scale shared core leaf gradients in-place: `p.grad.div_(3)` (uniform across both E1 `L16`-only and single-pass shared-prefix E2).

### Failure Modes and Pre-Registered Pivot
1. **`InductorError` on `S1`/`S1c`**: Fixed cleanly by removing in-graph backward hooks (post-backward `p.grad.div_(r_eff)`), currently being verified by `engineer` (`w1:p2`).
2. **8-block `3×` recurrence capacity wall (`S1c ≈ S2a`, `Δ < +1.5 pp`)**: Pivot to **Middle-Band 12-block Prefix Loop** (`Prelude[0..5] → Middle[6..9]^r → Coda[10..15]`, `-25%` params). Tier-0 background skipping still runs on `h_6` (after `Prelude[0..5]`, 6 blocks + 0 decoder) preserving `≥ 1.4×` volumetric speedup, while framing its foreground depth axis honestly as **`L12 → L16 → L20` depth extrapolation**.
3. **Tokenizer availability**: Verify official `COLIPRI` 30,522-vocab BERT tokenizer before reporting zero-shot VLM metrics on all 311 E0 validation crops.

## Claim-Driven Validation Sketch

### Claim 1 (Depth Gap Recovery & Recurrence Isolation)
- **Minimal experiment**: Complete E1 with fixed **`S1c`** (Cyclic, primary) and **`S1`** (Staged, non-nested ablation) under exact E1 protocol vs completed **`S0` (75.71/63.68)**, **`S2` (63.38/45.46)**, **`S2a` (67.68/52.00)**.
- **GO gate**: `S1c` achieves `Mean FG ≥ 70.68%` (`S2a + 3.0 pp`) and `Tumor ≥ 54.00%` (`S2a + 2.0 pp`), with `cos_proj ≥ 0.85` across all **311 E0 validation crops** (vs `S0` `0.483`).
- **Pivot gate**: If `S1c` is within `S2a ± 1.5 pp`, trigger the 12-block Middle-Band pivot.

### Claim 2 (Real Volumetric Anytime Acceleration)
- **Minimal experiment**: E2 on cyclic `S1c` with 2-output Pre-Coda Gate `(g_fg, g_hard)` benchmarked on all 98 cases (`9,949` windows) on a single GPU, comparing: (a) fixed `L16`, (b) **2-tier ablation** (`τ_deep = 0`: Tier-0 background skip + all foreground to `L16`), and (c) **3-tier** `(τ_bg, τ_deep)` operating points.
- **Metrics & Gate**: Report **both** GPU-inference speedup (encoder+decoder, target `≥ 1.5×`) and full 98-case end-to-end wall-clock speedup (target `≥ 1.4×`) at `≤ 0.5 pp` Mean FG drop vs fixed `L16`.

### Claim 3 (Two-Regime Multi-Task Transfer & VLM Retention)
- **Regime A (Stage-I `Loop-Once` backbone)**: (1) Unblock verified BERT tokenizer and score all **311 E0 validation crops** (4-class Top-1, macro AUROC, Text→Image R@1/R@5); (2) 391-patient 5-fold clinical probe (`Official CRM` vs `Stage-I Cyclic` vs `Stage-I S2a`, zero label leakage); (3) Cross-dataset transfer to `BTCV` (`~1.5 GB`) or `MSD Pancreas` (`~4.2 GB`) without re-loopifying.
- **Regime B (Stage-II Non-Destructive Fine-Tuning)**: Compare `S0` vs `S1c` on all 311 validation crops (VLM retention + zero-shot retrieval) and clinical linear probe strictly on the **98 held-out validation patients**.

## Compute & Timeline Estimate
- **Immediate (once A6000s GPUs free up)**: Rerun fixed `S1c ‖ S1` (~1.0 h wall-clock on 2 GPUs) → GO/PIVOT gate → E2 (~1.5 h).
- **Post-GO**: E0 311-crop text scoring (`< 1 min`), BTCV/Pancreas transfer (`~1 h`), 3-seed 150ep KiTS23 final table (`~6–8 GPU·h`).
