# Research Proposal: Elastic-Loop COLIPRI — Prefix-Nested Cyclic Loopification and Pre-Coda Volumetric Gating for 3D Medical VLMs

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
- **Success condition**: On a fair matched-budget protocol, a single weight-inherited looped `COLIPRI` backbone (1) closes a substantial share of the `-8.03 pp` FG / `-11.68 pp` Tumor Depth Gap over the equally-aligned 8-block shallow control `S2a` (`≥ +3.0 pp` FG and `≥ +2.0 pp` Tumor, or via the pre-registered 12-block middle-loop pivot if 8-block recurrence hits an iso-depth capacity wall); (2) enables **zero-recompute prefix-nested anytime early exit** (`L6-skip / L8 / L16`) delivering `≥ 1.4×` real end-to-end 98-case wall-clock speedup at `≤ 0.5 pp` FG drop; and (3) transfers cleanly across 3D segmentation, clinical classification, and zero-shot VLM tasks while preserving `cos_proj ≥ 0.90`.

---

## Technical Gap
1. **Unlabeled distillation alone does not close the 3D Depth Gap**: Stage-2 `S2a` proves that an 8-block non-looped model matches 16-layer `COLIPRI-CRM` embeddings (`cos_proj = 0.9988`) via 1,000-step unlabeled alignment, yet still plateaus at `67.68%` FG / `52.00%` Tumor (`-8.03 / -11.68 pp` behind 16-layer `S0`). Static shallow models lack iterative computational depth.
2. **Prior loopification attempts failed for verifiable reasons**: `SymBasis` (near-orthogonal layer weights, 31% energy), `FocusLoop`/`AMR` (12–18% boundary recall, `0.81×` slowdown), zero-training `PhaseODE` (only 3.37% over Cycle; incompatible with prefix-nesting), and frozen-core `S1f` Loop-LoRA (`46.18%` FG, `-21.5 pp` vs `S2a`).
3. **Missing mechanism**: A **strictly prefix-nested cyclic loop** (`Prelude[0,1] → Core[3,6,9,11]^r → Coda[14,15]`) paired with a **2-output pre-Coda volumetric gate `(g_fg, g_hard)` on `h_6`** that skips `Coda + PatchDecode` on pure-background CT windows, exits easy foreground at `L8`, and continues hard/lesion windows from `h_6` to `L16` with **0% wasted recomputation**.

---

## Method Thesis
- **One-sentence thesis**: Restructuring a pretrained 3D medical VLM (`COLIPRI-CRM`) into a **prefix-nested cyclic looped Transformer** (`Prelude[0,1] → Core[3,6,9,11]^r → Coda[14,15]`) with a **2-output pre-Coda volumetric gate** enables a single half-parameter backbone (`73.5M`) to recover iterative 3D depth over equally-distilled shallow models, achieve real `≥ 1.4×` end-to-end 3D sliding-window acceleration with zero prefix recomputation, and transfer across segmentation, classification, and zero-shot VLM tasks.
- **Smallest adequate intervention**: Adds only **`+29.4K` net parameters (`0.040%`)** to 8 intact pretrained `EvaBlock`s (`+27,648` net per-visit pre-Attention `norm1` & pre-MLP `norm2` across 12 core visits—`41,472` total replacing `13,824` shared core LNs, initialized directly from pretrained layers `2..13` with zero extra LN kernel launches—plus `1,730` 2-output pre-Coda gate, `β ≡ 1`, `0` `δ/η`, `0` bridges), reusing the single `Coda[14,15]` and single `PatchDecode`. Standard training hygiene (`post-backward 1/r` scaling + frozen-head online VLM anchoring, ablated across `S2a+0.1A`, `S2a-init 3× cyclic`, and `S0+0.1A`) is kept strictly distinct from the architectural contribution.

---

## Contribution Focus
- **Dominant contribution**: **Prefix-Nested Cyclic Post-Hoc Loopification with 2-Output Pre-Coda Volumetric Gating (`Elastic-Loop COLIPRI`)** — turning a fixed 16-layer 3D medical VLM into a single half-parameter anytime encoder (`L6-skip / L8 / L12 / L16`) with zero wasted recomputation.
- **Supporting contribution**: **Controlled Empirical Decomposition of 3D Post-Hoc Loopification** — isolating unlabeled alignment (`S2 → S2a`), cyclic recurrence (`S2a → S1c`), recurrence ordering (`S1c` vs non-nested `S1`), Tier-0 vs Tier-1/2 gating (`2-tier` vs `3-tier`), and Regime-A (`Loop-Once`) vs Regime-B (non-destructive dense fine-tuning) multi-task transfer.
- **Explicit non-contributions**: No ODE theory, no spatial token router, no frozen-core PEFT, no downstream seg-teacher KD.

---

## Proposed Method

### Complexity Budget
- **Reused pretrained backbone (`73.5M`, `-49.3%`)**: `Prelude[0,1]`, `Core[3,6,9,11]`, `Coda[14,15]` from 581-key `COLIPRI-CRM`; frozen `image_encoder.pooler/projector` and `text_encoder`.
- **New trainable encoder components (`+29,378` net params = `0.040%`; `0` bridges, `0` `δ/η`, `β ≡ 1`)**:
  1. Discrete per-visit `norm1` and `norm2` across `3 × 4 = 12` core visits (`12 × 2 × 2 × 864 = 41,472` params replacing the 4 core blocks' `13,824` internal LNs → **`+27,648` net params**, initialized from pretrained layers `2..13` with zero additional LN kernel overhead). *(Pre-registered empirical fallback: ONLY if bridge-free `E2-Clean` drops `> 1.5 pp` vs bridged `S1c = 76.56%`, retain rank-32 inter-cycle transition bridges `+171,072` at `k ∈ {4, 8[, 12]}` with `β ≡ 1`—preserving 100% bit-exact `h_6` tensor prefix—and report `w/ vs w/o bridges` in Table 3.)*
  2. 2-output Pre-Coda volumetric gate on `h_6`: `Linear(864 → 2)` + hybrid pooling `0.5 · max_token + 0.5 · topk_mean(k=16)` (`1,730` params, `< 0.1 ms`, preserving 2–4 token small-lesion peak response).
- **Shared task decoder**: Single standard 3-channel Sigmoid `PatchDecode` (`1.2M`, nested regions `[Kidney+Masses, Masses, Tumor]`, identical to `S0/S2/S2a`; NO separate `L8` decoder).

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
     Emit blender-consistent bg logits          h_6 → Coda[14,15] → PatchDecode             h_6 → Core[3,6,9,11]^2 → Coda[14,15] → PatchDecode
     (6 blocks, 0 decoder)                      (8 blocks, 1 decoder)                       (16 blocks, 1 decoder, 0% wasted compute)
```
*Tier-0 Stitching Consistency*: Because `predict_case` blends **3-channel pre-Sigmoid logits** weighted by a 3D Gaussian kernel and divides by accumulated Gaussian weights, on Tier-0 skipped windows (`g_fg < τ_bg`, with `τ_bg` calibrated strictly on training patients at `≥ 99.5%` foreground-window recall), emit **`[-8.0, -8.0, -8.0]` pre-Sigmoid logits (`sigmoid(-8) ≈ 3.4×10⁻⁴`) while still accumulating the 3D Gaussian kernel weight into the denominator** (NEVER `[0, 0, 0]` logits, since `sigmoid(0) = 0.5`, and NEVER 4-channel Softmax `[+10, -10, -10, -10]`).

### Core Mechanism & Training Recipe

#### Stage I — Unlabeled Multi-Depth Cyclic Self-Alignment (`Loop-Once`, 0 labels, ~20 min)
- **Data**: 391 unlabeled KiTS23 CT volumes (`16,000` crops, global `B=16`, `1,000` AdamW steps, `LR=1e-4`, `wd=0.05`, `BF16`).
- **Depth sampling**: Uniformly sample `r ∈ {1 (L8), 2 (L12), 3 (L16)}` per batch.
- **Multi-exit alignment**:
  - For fair E1 tiebreaker (`S1c` vs `S2a`), preserve E1's existing Stage-I alignment protocol (`L8/L10/L16` + `mix_order_reduction=False`).
  - For E2 / Stage-I v2 multi-exit training, supervise every executed cycle `k ∈ {1, ..., r}` consistently **after shared `Coda[14,15]`** via `L_dense_cos(Coda(h_{2+4k}), T_15) + L_pool_cos(e_S^(k), e_T)` (plus light `0.2` pre-Coda anchor on `r=3`), avoiding both random-`r` target conflict on `h_6` and shallow-`T_5` tension with shared `Coda`.
- **Output**: Single **Regime-A `Loop-Once` foundation checkpoint** (`73.5M`) used directly for zero-shot VLM retrieval, clinical probing, and cross-dataset transfer (BTCV / MSD Pancreas).

#### Stage II — Non-Destructive Downstream Adaptation (`Transfer-Many`)
- **Shared E1 / E2 recipe**: `3,750` updates, `B=4` (`15,000` crops, `33%` foreground oversampling), seed 17, peak `LR=1.41e-4` (10% warmup + poly 0.9), AdamW `(0.9, 0.98)`, `wd=0.05`, clip `1.0`.
- **Frozen VLM readout**: `image_encoder.pooler` and `projector` remain **strictly frozen** to lock `e_S` to the `text_encoder` subspace.
- **Single-Pass Shared-Prefix E2 Forward & Loss**:
  Compute `h_6` **once** per batch, branch to `L8` (`h_6 → Coda → PatchDecode`) and `L16` (`h_6 → Core^2 → Coda → PatchDecode`). Train gate on `h_6.detach()` (so gate loss never distorts encoder features):
  `L_total = L_seg(L16) + 0.5 · L_seg(L8) + 0.2 · [BCE(g_fg, y_fg) + m_warm · y_fg · BCE(g_hard, y_hard)] + 0.1 · (1 - cos(e_S^(L16), e_T))`
  where `y_fg = 1[window has foreground]`, `y_hard = 1[L_seg_win(L8).detach() > δ_ema]` (`δ_ema` = running EMA of foreground-window `L8` loss, dataset-agnostic; `m_warm = 0` for the first 100 foreground steps to warm up `δ_ema`, then `1`), and `e_T` is computed via an **online `torch.no_grad()`** forward pass of frozen `COLIPRI-CRM` (`+~10 min` wall-clock, or deterministic seed-matched cache when matching E1's fixed stream).
- **Post-Backward `1/r` Gradient Normalization (Zero Graph Breaks)**:
  Zero in-graph backward hooks. Immediately after `loss.backward()` and before `clip_grad_norm_`, scale shared core leaf gradients in-place: `p.grad.div_(3)` (uniform across both E1 `L16`-only and single-pass shared-prefix E2).

### Failure Modes and Pre-Registered Pivot
1. **`InductorError` on `S1`/`S1c`**: Root cause confirmed by `STAGE2_INDUCTOR_FIX.md` as PyTorch 2.10 `FusedMixOrderReductions` scheduler assertion (independent of `1/r` hooks). Fixed by wrapping all compiled looped scripts with `mix_order_reduction(s)=False` (in addition to post-backward `p.grad.div_(3)`).
2. **8-block `3×` recurrence capacity wall (`S1c ≈ S2a`, `Δ < +1.5 pp`)**: Pivot to **`Pivot-12B` (12 distinct blocks, `109.4M`, `-24.7%` params)**: `Prelude[0..4] (5) → Core[6,9]^r (2) → Coda[11..15] (5)` (`r=1/2/3/4 → L12/L14/L16/L18`, reusing the historically `+2.09 pp` `[6,9]` pair). Tier-0 background skipping runs on `h_5` (5 blocks + 0 decoder, `≥ 1.45×` speedup), paired strictly against equally-aligned 12-block shallow control `S2a-12`.
3. **Tokenizer & COLIPRI Original Paper Multi-Task Alignment (`arXiv:2510.15042`)**: Unlock `< 2 MB` official `microsoft/BiomedVLP-CXR-BERT-specialized` tokenizer (pure Python WordPiece, zero conda edits) for E0 + flagship **`CT-RATE valid_fixed`** (`1,304` patients, `2mm 192³`, streaming `< 25 GB` peak: 18-class Zero-Shot + 18-class Linear Probe + Report↔CT Retrieval), and align 3D segmentation directly with COLIPRI Table D.3 (**`KiTS23` + `MSD Task06_Lung` `8.5 GB` + `MSD Task08_HepaticVessel` `8.7 GB`**). RRG is cleanly exempted because official `model.safetensors` (581 keys) releases no RRG decoder weights.

---

## Claim-Driven Validation Sketch

### Claim 1 (Depth Gap Recovery & Clean Single-Variable Recurrence Isolation)
- **Empirical status & de-confounding controls**: Bridged `S1c-L16` (`76.56%` FG / `63.58%` Tumor) beat `S2a-L8` (`67.68% / 52.00%`) by `+8.88 / +11.57 pp` ($p < 10^{-9}$) and **matched** 15ep `145.3M` `S0` (`75.71% / 63.68%`, $p = 0.297$). Isolate every confounder using the verified `3,750/3,750` read-through teacher cache (`53.47 MiB` on `/data2`): (i) `Arm A: S2a-L8 + 0.1·A`, (ii) `Arm B: S2a-init 3× pure cyclic (shared LN, 0 bridges, 0 hook, λ=0.1)` (`B − A` isolates pure cyclic computation), and (iii) `S0-L16 + 0.1·A` (fair `λ=0.1` full-model VLM/seg baseline), alongside code-clean **`E2-Clean`** and a mandatory seed-17 **`150ep` (`37,500`-step)** cyst-awakening convergence gate (`Cyst+ ~53%`).

### Claim 2 (Real Volumetric Anytime Acceleration on Idle Hardware)
- **Minimal experiment**: True tensor-prefix `E2-Clean` (`L8/L12/L16`, `β ≡ 1`) with 2-output Pre-Coda Gate `(g_fg, g_hard)` benchmarked on all 98 cases (`9,949` windows) on **one verified exclusively idle GPU** (warmed-up, interleaved, `route-all-deep` verified bit-equivalent to `Fixed-L16`), comparing: (a) `S0-L16`, (b) `E2-Clean Fixed-L16`, (c) **2-tier ablation** (`Tier-0 [-8,-8,-8]` bg-skip + `L16`), and (d) **3-tier** (`Tier-0` + `L8` + `L16`).
- **Metrics & Gate**: Achieve **`≥ 1.40×` real 98-case end-to-end wall-clock speedup over same-GPU `S0`** (`≥ 1.50×` encoder+decoder CUDA speedup) at **`≤ 0.5 pp` Mean FG drop** vs `Fixed-L16` (`≤ 7/98` zero-overlap tumor patients).

### Claim 3 (Two-Regime COLIPRI Multi-Task Transfer & VLM Retention — `arXiv:2510.15042`)
- **Regime A (Stage-I `Loop-Once` backbone)**: Evaluate `Official CRM (145M)` vs `Stage-I Loop-Once (L8/L12/L16)` on **`CT-RATE valid_fixed`** (`1,304` thoracic CTs, `2mm 192³`, pure-Python `BiomedVLP-CXR-BERT`: 18-class Zero-Shot AUROC + 18-class Linear Probe + Report↔CT `R@1/5/10`), and transfer directly to COLIPRI Table D.3 **`MSD Task06_Lung`** (`8.5 GB`) + **`Task08_HepaticVessel`** (`8.7 GB`) without re-loopifying.
- **Regime B (Stage-II Non-Destructive Fine-Tuning)**: Compare KiTS23-tuned `S0 (λ=0)`, `S0 + 0.1·A`, and `E2-Clean (λ=0.1)` on **`CT-RATE valid_fixed`** (measuring real thoracic VLM retention vs catastrophic forgetting) plus leakage-free 98-patient KiTS23 clinical probing.

## Compute & Timeline Estimate
- **Immediate (once A6000s GPUs free up)**: Rerun fixed `S1c ‖ S1` (~1.0 h wall-clock on 2 GPUs) → GO/PIVOT gate → E2 (~1.5 h).
- **Post-GO**: E0 311-crop text scoring (`< 1 min`), BTCV/Pancreas transfer (`~1 h`), 3-seed 150ep KiTS23 final table (`~6–8 GPU·h`).
