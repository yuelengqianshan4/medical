# Research Proposal: Elastic-Loop COLIPRI — Prefix-Nested Weight-Inherited Looping for 3D Medical Vision-Language Foundation Models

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

---

## Technical Gap
1. **Why naive compression fails**: Static pruning + unlabeled distillation (`S2a`) matches the 16-layer teacher's global embedding (`cos_proj = 0.9988`) with only 8 blocks, **disproving the naive claim that 0.997+ alignment is unique to looping**. However, once transferred to dense 3D tumor segmentation, `S2a` plateaus at `67.68%` FG / `52.00%` Tumor (`-8.03 / -11.68 pp` behind `S0`). Static shallow networks lack iterative computational depth.
2. **Why prior loopification attempts failed in this codebase**:
   - *Weight-space compression (`SymBasis`)* fails because pretrained 3D `EvaBlock` weights are near-orthogonal across depth (`B=3` explains only `31%` variance).
   - *Spatial sparse looping (`FocusLoop`/`AMR`)* fails because 3D tumor boundaries occupy small, low-contrast token subsets that heuristic and learned routers miss (`12–18%` recall) while adding gather/scatter overhead (`0.81×` end-to-end).
   - *Over-parameterized "PhaseODE" framing* failed zero-training falsification (Sequence beats Cycle by only `3.37%`; `L16` damping degenerates to `1.0`).
   - *Frozen-core Loop-LoRA (`S1f`)* failed dense transfer (`46.18%` FG, `-21.5 pp` vs `S2a`) because 3D dense segmentation requires full-rank adaptation of shared spatial-attention operators, not a `3.18M` low-rank bottleneck.
3. **Missing mechanism**: A **minimal, prefix-nested block recurrence architecture** that (a) keeps full-rank pretrained `EvaBlock` operators intact, (b) structures its unrolling so that the fast `L8` pass is a **strict computational prefix** of the deep `L16` pass (zero recomputation on hard windows), and (c) adapts via **recurrence-normalized (`1/r`) VLM-anchored full fine-tuning** so dense 3D tasks gain full iterative depth without collapsing the multimodal space (`0.483 → ≥0.90`).

---

## Method Thesis
- **One-sentence thesis**: By restructuring a pretrained 3D medical VLM (`COLIPRI-CRM`) into a **prefix-nested weight-inherited looped Transformer** trained with unlabeled multi-depth self-alignment and adapted via **recurrence-normalized VLM-anchored tuning**, a single half-parameter backbone closes the 3D depth gap over equally-distilled shallow models, preserves multimodal transfer, and achieves real zero-recompute anytime sliding-window acceleration (`L8 → L16`).
- **Why this is the smallest adequate intervention**: Drops all falsified or redundant machinery (no ODE damping narrative, no spatial token router, no frozen-core LoRA bottleneck, no task-specific teacher KD). Uses only (1) 8 intact pretrained blocks with per-step LayerNorm, (2) a prefix-nested unrolling order (`L8` state directly continues to `L16`), and (3) a single `1/r` gradient scaling rule + cached cosine anchor `λ(1 - cos)` during downstream adaptation.
- **Why this route is timely in the foundation-model era**: Directly addresses *post-hoc loopification* of pretrained 3D multimodal foundation models—bridging *Iso-Depth Scaling* (NeurIPS 2026) and *Recursive CLIP* (Oct 2026, which requires paired CC3M/CC12M text and fixed depth) to the unlabeled, compute-asymmetric 3D volumetric medical setting.

---

## Contribution Focus
- **Dominant contribution**: **Prefix-Nested Post-Hoc Loopification with Recurrence-Normalized VLM-Anchored Adaptation (`Elastic-Loop COLIPRI`)** — turning a fixed 16-layer 3D VLM into a single half-parameter anytime encoder (`L8 ⊂ L16`) that recovers iterative 3D depth without multimodal collapse.
- **Supporting contribution**: **Empirical Decomposition of 3D Loopification** — isolating what comes from unlabeled alignment (`S2 → S2a`: `+4.30 pp`), what comes from iterative recurrence (`S2a → Loop`), what comes from recurrence ordering (`Staged` vs `Cyclic`), and demonstrating real end-to-end 3D sliding-window wall-clock acceleration via zero-recompute `L8 → L16` continuation.
- **Explicit non-contributions (intentionally excluded)**:
  - No continuous-time ODE / damping theory claim (already falsified at `L16`).
  - No token-level spatial sparsity router (`AMR-Loop3D` killed).
  - No frozen-backbone PEFT claim (`S1f` killed).

---

## Proposed Method

### Complexity Budget
- **Frozen / reused backbone**: Official 581-key `COLIPRI-CRM` (`model.safetensors`); 8 intact pretrained `EvaBlock`s (`Prelude [0,1]`, `Core [3,6,9,11]`, `Coda [14,15]`, `73.5M` params = `-49.3%`), plus official `image_encoder.pooler/projector` and `text_encoder` (frozen teacher in Stage I & anchor cache in Stage II).
- **New trainable components (≤ 2, minimal)**:
  1. **Per-step outer LayerNorm + lightweight transition projections** (`~212K` params, `0.29%` overhead) differentiating logical depth steps while keeping the 4 core `EvaBlock`s 100% shared.
  2. **Lightweight `L8` prefix readout head** (one `LayerNorm` + shared/lightweight `PatchDecode` branch, `~1.2M`) enabling anytime exit directly from the `L8` prefix state before optional continuation to `L16`.
- **Tempting additions intentionally not used**:
  - Learned spatial token routers / sparse FlashAttention kernels (`AMR` killed).
  - Step-specific LoRA adapters with frozen core (`S1f` killed).
  - Downstream 150ep segmentation teacher KD (excluded to prevent attribution leakage).
  - Complex ODE step-size / damping schedules (dropped unless `S1` clearly beats `S1c`).

### System Overview
```
Input 3D CT Crop (160³, 20³=8000 tokens, 3D RoPE)
   │
   ▼
[Prefix Pass — L8, 8 blocks, ~18.7 ms/win, 1.90× faster]
   Prelude[0,1] ──► Core[3 → 6 → 9 → 11] (1 pass) ──► state h_8
                                                         │
        ┌────────────────────────────────────────────────┴───────────────────────┐
        ▼ (Exit if window confidence/entropy < τ: ~65-75% background windows)   ▼ (Continue if hard/lesion window: zero recompute!)
  Coda[14,15] ──► L8 Out (Seg / Pooler / VLM)                     Loop Core (+8 steps: staged or cyclic) ──► Coda[14,15] ──► L16 Out
```
*Note on Coda placement*: Keeping `h_8` **before** `Coda[14,15]` (or branching a lightweight `L8` Coda-exit while continuing `h_8` through the remaining 8 core recurrences before `Coda[14,15]`) guarantees **exact zero recomputation** of blocks `[0,1,3,6,9,11]` for every continued window, and keeps `Coda[14,15]` strictly at the final representation boundary! (This is cleaner than running `Coda` inside the prefix and looping after `Coda`.)

### Core Mechanism
- **Input / output**: `160³` 3D CT patch → `20³` token sequence (`D=864`) → dense feature map `Z_out ∈ R^{8000×864}` (for 3D `PatchDecode` segmentation) + pooled global embedding `e_out ∈ R^{768}` (via `COLIPRI` attention pooler + projector, for classification and zero-shot text retrieval).
- **Architecture & Unrolling Schedule**:
  - **Primary (8-block, `-49.3%` params)**: `Prelude[0,1]` → **Prefix Core** `[3, 6, 9, 11]` (produces `h_8`) → **Continuation Core** (8 additional calls to `[3, 6, 9, 11]`: either **Cyclic** `[3,6,9,11]×2` or **Staged** `[3,3,3,6,9,11,11,11]`, chosen strictly by `S1` vs `S1c` empirical winner!) → `Coda[14,15]`.
  - **Pre-registered Architectural Pivot (if `S1 ≈ S2a`, i.e., 8-block 4× sharing hits iso-depth capacity wall)**: **Middle-Band 12-block Prefix Loop** (`Prelude[0..5]` → `Middle[6,7,8,9]^r` → `Coda[10..15]`, `109M` params = `-25%`, where `r=1` is `L12` fast exit, `r=2` is `L16` standard, and `r=3` is `L20` test-time depth extrapolation; historically validated at `+2.09 pp` at 15ep on KiTS23!).
- **Training Signal / Loss**:
  - **Stage I — Unlabeled Multi-Depth Self-Alignment (`Loop-Once`, 0 labels, ~20 min)**:
    On unlabeled 3D CT crops (391 cases), freeze official 16-layer `COLIPRI-CRM` as teacher. Sample `d ∈ {L8, L16}` (plus optional `L12`). Minimize:
    `L_align(d) = Σ_m MSE(LN(Z_S,m^(d)), LN(Z_T,ℓ_m)) + (1 - cos_dense(Z_S,out^(d), Z_T,15)) + (1 - cos(e_S^(d), e_T))`.
  - **Stage II — Recurrence-Normalized VLM-Anchored Downstream Adaptation (`Transfer-Many`)**:
    1. **Recurrence Gradient Normalization (`1/r`)**: Register backward hooks on the shared core blocks so gradients accumulated across `r_b` invocations are scaled by `1 / r_b` before global clipping and AdamW. Prevents shared blocks from taking `3×–4×` oversized steps.
    2. **Cached VLM Anchor Regularizer**: `L_task = L_seg(L16) + α·L_seg(L8) + λ·(1 - cos(e_S, e_T_cached))` (`λ=0.1`, where `e_T_cached` is the frozen official `COLIPRI` pooler embedding on the same augmented crop). Preserves multimodal alignment during full-rank dense adaptation without freezing the backbone!
- **Why this is the main novelty**: First post-hoc **prefix-nested** loopification of a pretrained 3D medical VLM that cleanly decouples (i) unlabeled alignment (`S2 → S2a`), (ii) iterative depth recovery (`S2a → S1/S1c`), (iii) zero-recompute volumetric anytime exit (`L8 → L16`), and (iv) multimodal retention during dense 3D fine-tuning (`S0 → S1`).

### Modern Primitive Usage
- **Primitive**: Pretrained 3D Vision-Language Foundation Model (`COLIPRI-CRM`) acting as both **weight-inheritance source** and **unlabeled self-alignment / multimodal-anchor teacher**.
- **Why natural**: Eliminates the need for paired 3D radiology reports during loopification (unlike *Recursive CLIP*, Oct 2026) and prevents downstream dense fine-tuning from erasing pretrained VLM alignment (`cos_proj: 0.483`).

### Integration & Inference Path
- **Training**: Drop-in replacement for `PrimusV1-M` encoder inside `experiments/loop-v2/stage2/`; zero edits to original baseline code.
- **Inference (3D Volumetric Anytime Exit)**:
  1. Run shared prefix `Prelude[0,1] → Core[3,6,9,11]` on each `160³` sliding window (`h_8`).
  2. Evaluate lightweight `L8` exit head; compute window foreground activation score `s(w) = max_{fg} p_8(w)` (or top-k foreground probability).
  3. If `s(w) < τ` (`τ ∈ {0.05, 0.10, 0.20}`), emit `L8` prediction immediately (`~18.7 ms`).
  4. Otherwise, continue `h_8` directly through the remaining 8 core recurrences + `Coda[14,15]` (`0%` prefix recomputation!) and emit `L16` prediction.

### Failure Modes and Diagnostics
- **Failure Mode 1 — `torch.compile` `InductorError` on looped blocks with `1/r` hooks**: Already observed in Stage-2 `S1`/`S1c` (crashed at 1–2 min). *Mitigation*: Isolate exact failing op (in progress with `engineer`), apply localized compile disable / eager fallback for the looped core, verify 1-step CPU/GPU equivalence before rerun.
- **Failure Mode 2 — 8-block `4×` recurrence hits capacity ceiling (`S1 ≈ S2a`, Δ < +1.5 pp)**: *Diagnostic*: Direct `S1` vs `S2a` comparison on 98-case `fast_1view`. *Fallback*: Execute pre-registered pivot to **Middle-Band 12-block Prefix Loop** (`[0..5] + [6..9]^r + [10..15]`, `r ∈ {1,2,3}`), which trades 50% → 25% compression for proven `+2.09 pp` depth gain and `L12 → L16 → L20` anytime scaling.
- **Failure Mode 3 — `λ=0.1` VLM anchor under-protects `cos_proj` (stays `< 0.90`) or hurts Tumor Dice**: *Diagnostic*: Log `val16_cos_proj` and 98-case Tumor Dice in `S1`. *Fallback*: Tune `λ` only if `cos_proj < 0.90` (single ablation `λ=0.5`), or verify text retrieval once official BERT-family tokenizer is verified.
- **Failure Mode 4 — E0 Clinical Probe Interpretation**: Stage-2 E0 showed segmentation-finetuned encoders beat frozen `COLIPRI` on KiTS23 ISUP/ccRCC linear probes (`72%` vs `64%`). *Mitigation*: Reframe multi-task evaluation honestly—(a) **Zero-shot VLM retrieval/prompting** tests *retention* of pretrained multimodal space (`Loop-Aligned` & `VLM-Anchored S1` >> `S0`), while (b) **Clinical linear probe & cross-dataset seg (BTCV/Pancreas)** test *transferability* of the single `Loop-Once` backbone!

### Novelty and Elegance Argument
- **Closest works**: *Recursive CLIP* (Oct 2026: 2D, requires paired CC3M/CC12M text, fixed depth, no dense seg); *LoopDVR* (Nov 2026: 2D unimodal, fixed depth, 0% speedup); *ELT* (Apr 2026: from-scratch 2D generation); *Vision-MoR* (AAAI 2026: from-scratch 2D patch early-exit).
- **Exact difference**: First **unlabeled, prefix-nested post-hoc loopification** of a pretrained 3D medical VLM, rigorously isolating recurrence gain from unlabeled distillation (`S2` vs `S2a` vs `S1/S1c`), solving dense-transfer multimodal collapse via `1/r`-normalized VLM anchoring, and delivering real zero-recompute 3D sliding-window wall-clock speedup.

---

## Claim-Driven Validation Sketch

### Claim 1 (Core Depth Recovery & Recurrence Isolation): Recurrence closes the 3D Depth Gap beyond equal unlabeled distillation
- **Minimal experiment**: Complete Stage-2 E1 by rerunning fixed **`S1`** (Staged) and **`S1c`** (Cyclic) under the exact same 3,750-step / B=4 / seed-17 protocol as completed **`S0` (75.71/63.68)**, **`S2` (63.38/45.46)**, and **`S2a` (67.68/52.00)**.
- **Baselines / ablations**: `S0` (16L upper bound), `S2` (8L unaligned), `S2a` (8L + 1000-step aligned), `S1c` (Cyclic vs Staged deletion check).
- **Metric**: 98-case `fast_1view` Mean FG Dice, Tumor Dice, `≤4 cm` Tumor Dice, and `val16_cos_proj`.
- **Expected evidence / Decision Gate**:
  - **GO**: `S1` or `S1c` achieves `Mean FG ≥ 70.68%` (`S2a + 3.0 pp`) and `Tumor ≥ 54.00%` (`S2a + 2.0 pp`) with `cos_proj ≥ 0.85` (vs `S0` `0.483`).
  - **Simplicity check**: If `S1c ≥ S1`, adopt Cyclic recurrence and delete all staged/transition-bridge complexity.
  - **PIVOT**: If both `S1, S1c` fall within `S2a ± 1.5 pp`, immediately pivot to **Middle-Band 12-block Prefix Loop** (`L12/L16/L20`).

### Claim 2 (Real Volumetric Anytime Acceleration): Prefix-nested `L8 → L16` exit delivers real end-to-end 3D wall-clock speedup
- **Minimal experiment**: Stage-2 **E2** on the winning loop schedule from Claim 1 (joint `L8 + L16` training, `h_8` before `Coda`), benchmarked on all 98 cases (`9,949` windows) at `τ ∈ {0.05, 0.10, 0.20}` vs fixed `L16` and `S2a`.
- **Metric**: End-to-end 98-case wall-clock speedup (`≥ 1.4×`) and Mean FG drop (`≤ 0.5 pp` vs fixed `L16`).

### Claim 3 (Loop-Once, Transfer-Many): One loopified backbone transfers across 3D segmentation, clinical probing, and zero-shot VLM retrieval without catastrophic forgetting
- **Minimal experiment**: (a) Verify COLIPRI official BERT-family tokenizer to score the already-cached 702 E0 image embeddings (`< 10 s` compute) for zero-shot 4-class prompt classification & retrieval; (b) Compare `S0` vs `S1/S1c` on both zero-shot VLM retention and KiTS23 clinical probes; (c) Transfer the exact same Stage-I `Loop-Once` checkpoint to 1 external 3D dataset (`BTCV` `~1.5 GB` or `MSD Pancreas` `~4.2 GB`) without re-loopifying.

---

## Experiment Handoff Inputs
- **Must-prove claims**: (1) `Loop (S1/S1c) > S2a` on 3D segmentation; (2) Prefix-nested `L8 → L16` achieves `≥ 1.4×` real 98-case wall-clock speedup at `≤ 0.5 pp` drop; (3) `VLM-Anchored Loop` preserves multimodal space (`cos_proj` + zero-shot retrieval) while transferring to ≥2 3D tasks.
- **Must-run ablations**: `S1` vs `S1c` (Staged vs Cyclic); `S2` vs `S2a` vs `S1` (distillation vs recurrence); `λ=0` vs `λ=0.1` (VLM anchor necessity); `h_8` pre-Coda vs post-Coda prefix nesting.
- **Critical datasets / metrics**: KiTS23 fold 0 (98-case `fast_1view`, then 3-seed 150ep `batched_8view` for camera-ready); E0 clinical probes + zero-shot text retrieval; BTCV / MSD Pancreas cross-dataset transfer.
- **Highest-risk assumptions**: (1) Whether 8-block 4× recurrence can beat `S2a` by `≥ +3.0 pp` FG (mitigated by 12-block Middle-Band pivot); (2) Whether `λ=0.1` preserves `cos_proj ≥ 0.90` without hurting Tumor Dice.

## Compute & Timeline Estimate
- **Immediate next runs (when A6000s GPUs free up)**: Fix + rerun `S1 ‖ S1c` (~1.0 h wall-clock on 2 GPUs, 0 extra data download) → immediate GO/PIVOT decision → if GO, run E2 (~1.5 h).
- **Full paper matrix (after GO)**: E0 text scoring (`< 1 min`), BTCV/Pancreas transfer (`~1 h`), 3-seed 150ep KiTS23 final table (`~6–8 GPU·h`).
