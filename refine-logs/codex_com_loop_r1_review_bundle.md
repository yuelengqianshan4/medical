# ARIS `research-refine` + `auto-review-loop (Nightmare)` Cross-Model Review Bundle — `CoM-Loop` Round 1

You are an adversarial senior ML & Medical Vision reviewer for a top venue (ICLR / CVPR / MICCAI Area Chair).
You have **FULL READ ACCESS** to `/Users/moon/.gemini/antigravity/scratch/superaris-workspace`. Trust nothing at face value — inspect the code and raw JSON files directly.

## Problem Anchor (Immutable)
- **Bottom-line problem**: Post-hoc convert a pretrained non-looped 16-layer 3D medical vision-language foundation model (`COLIPRI-CRM / PrimusV1-M`, `16 × EvaBlock`, `D=864`, `145.29M` params, `arXiv:2510.15042`) into a genuinely parameter-compressed, weight-shared Looped Transformer (`CoM-Loop`: `6×2` at `97.88M / -32.6%` params, and `4×3` at `86.21M / -40.7%` params) under a *Loop-Once, Transfer-Many* paradigm without paired radiology reports or re-pretraining.
- **Must-solve bottleneck**: Naive layer dropping or uniform/collinear SVD loopification destroys multimodal VLM alignment (`CT-RATE` retrieval drops `>11 pp`, zero-train pooled cosine drops to `0.56–0.64`) and loses fine 3D anatomical boundary details across loops.
- **Non-goals**: Training a 3D foundation model from scratch; adding heavy unshared bridges/modules that bloat parameters or create a 7-part kitchen-sink Franken-model; modifying the baseline's official `arXiv:2510.15042` downstream `nnU-Net 150ep` setup.
- **Constraints**: Fair comparison against `145.29M 原版模型（同机原论文设置实测）` across 7 downstream endpoints (`CT-RATE` `ZS18`, `5×5 LP18`, `R@10`; `NoduleMNIST3D B2`; native `150ep` `MSD Lung`, `MSD HepaticVessel`, `KiTS23`) across our 3-server cluster (`A6000s`, `4090s`, `3090`), with `MAX_PRIMARY_CLAIMS = 2` and `MAX_NEW_TRAINABLE_COMPONENTS <= 2`.
- **Success condition**: A focused, non-kitchen-sink method thesis + rigorous empirical evidence that achieves near-lossless VLM retention on `CT-RATE` AND matches/surpasses the `145.29M` unlooped baseline on downstream 3D classification & 3D dense segmentation tasks, withstanding harsh ICLR/CVPR/MICCAI reviewer scrutiny.

## Files You MUST Inspect Directly
1. Current Top-Venue Story & Claim Framing:
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/.aris/workbench/outputs/writer/TOPVENUE_STORY_AND_ACCEPTANCE_EVAL.md`
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/notes/COMPRESSED_LOOP_SURPASS_PLAN.md`
2. Actual `CoM-Loop` Folding, Model, Alignment & Native `150ep` Segmentation Code:
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop/`
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop_stagec/native_train.py`
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/experiments/loop-v2/com_loop_portable/run_staged_moats.py`
3. Verbatim Empirical JSONs (Locked + Live Streaming):
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop/stage_a_folding_audit.json`
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop/CTRATE_COM_LOOP_BENCHMARK.json`
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop/NODULE_COM_LOOP_BENCHMARK.json`
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-staged/STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json`
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-stagec/Lung_S0_150ep.json`
   - `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/com-loop-stagec/Lung_H_6x2_150ep.json`

## Required Review Output (follow ARIS `research-refine` Phase 2 + `auto-review-loop` Nightmare contract)
1. **Score all 7 `research-refine` dimensions (1–10)** + weighted **OVERALL SCORE** (`Problem Fidelity 15%`, `Method Specificity 25%`, `Contribution Quality 25%`, `Frontier Leverage 15%`, `Feasibility 10%`, `Validation Focus 5%`, `Venue Readiness 5%`) and separate **MICCAI vs CVPR/ICLR Readiness Verdict** (`READY / REVISE / RETHINK`).
2. **Code-to-Math & Claim Forensic Audit**:
   - Check whether Theorem 1 & 2 (`CoM-Fold` Parallel-Sum Harmonic Covariance + Odd-Even Disjoint Spectrum Splitting) and the `0.086%` Signed Trajectory Readout Memory (`δ ∈ (-1, +0.35)`) in code match the mathematical claims in `TOPVENUE_STORY_AND_ACCEPTANCE_EVAL.md`.
   - Check the live `STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json` numbers: does `H_6x2` vs `H_6x2_MemoryOFF` vs `Official_S0` genuinely validate the Signed Readout Memory? What statistical power or caveats remain?
3. **Deep Diagnosis of `150ep` 3D Segmentation Dynamics (`Lung_S0_150ep.json` vs `Lung_H_6x2_150ep.json` at Epoch 130+)**:
   - Inspect why `Lung_H_6x2` (`97.69M`) closely tracks `Lung_S0` (`145.11M`) (`val_pseudo_dice ~82.4–83.3% vs ~83.4–84.8%`, `train_loss -0.853 vs -0.867`) and notice `proximal_delta_rel_l2 ≈ 0.1837` plateauing while `Core` blocks receive 2× forward/backward passes per step under `wd=0.05` and proximal L2 `0.05` to `(A_init, B_init)`.
   - If the user wants **downstream tasks to surpass or decisively win on as many tasks as possible** without violating fair baseline rules or creating a Franken-model, identify the **single sharpest, zero-bloat mechanism insight or minimal surgical refinement** (if needed after `LUNG_150EP_NATIVE_BENCHMARK.json` lands) AND what should be **explicitly rejected as kitchen-sink bloat**.
4. **Simplification Opportunities**, **Modernization/Generality Opportunities** (especially regarding `Moat D2` 2nd backbone validation), **Drift Warning**, and **Ranked Action Items (`CRITICAL / IMPORTANT / MINOR`)** for `writer` (`w1:p3`) and `engineer` (`w1:p2`) to debate in Round 2.
