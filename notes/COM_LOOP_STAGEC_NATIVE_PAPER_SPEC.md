# `CoM-Loop` Stage-C/D Decisive Spec: Full Native-Paper Baseline Reproduction (`S0`) + Head-to-Head `CoM-Loop` (`H_6x2` / `H_4x3`) on 3D Segmentation

> **User Mandates (2026-12-12 02:35 & 02:44 PST)**:
> 1. **“我觉得 baseline 就按照作者论文给出的设置复现一下就行，作者没说的就算了”**
> 2. **“好，把完整复现 baseline 也作为一个任务”**
> **Canonical Co-Design Reference**: `writer` [COM_LOOP_STAGEC_NATIVE_BASELINE_PLAN.md](../.aris/workbench/outputs/writer/COM_LOOP_STAGEC_NATIVE_BASELINE_PLAN.md) + Official repo `/home/root123/ddw/primus-baseline/{prepare.py, trainers/colipri_trainer.py}` (`COLIPRI / Primus-M`, Wald et al., `arXiv:2510.15042` Appendix C.6 & Table D.3).

---

## 1. Current Scoreboard Entering Stage C (`2 / 4` Blind Phase-1 Votes Already Won!)
Locked zero-snooping Stage-B2 checkpoints (`H_6x2.pt` `88994512…` [`97.88M`, `-32.63%`] & `H_4x3.pt` [`86.21M`, `-40.66%`]):
- **Vote 1 (`CT-RATE ZS18` 18-Class Short-Prompt Zero-Shot)**: **✅ WIN** — `H_6x2 = 80.312% > Official_CRM 80.273%` (`10/18` diseases won; `+1.78 pp` above paper `78.53%`).
- **Vote 2 (`CT-RATE 5×5 Nested-CV LP18`)**: `H_6x2 = 84.132%` vs `Official_CRM 84.444%` (`-0.31 pp`).
- **Vote 3 (`CT-RATE Bidirectional Findings_EN R@10`)**: `F_6x2 / H_6x2 = 52.43% / 52.16% (R→I)` & `49.81% (I→R)` vs `Official_CRM 53.69% / 51.60%` (`+8.0 / +11.1 pp` over old `StageI_v3`, passing `≤ 3.0 pp` non-inferiority gate and `+6.4 / +9.7 pp` above paper `46.01% / 40.10%`).
- **Vote 4 (`NoduleMNIST3D B2` Matched `300 × B32`)**: **✅ WIN** — `H_6x2 = 92.318% AUROC / 85.81% ACC / 85.28% BalACC / 78.92% AUPRC` vs same-stream `Official_S0 90.396% AUROC (+1.92 pp) / 84.19% ACC / 82.53% BalACC (+2.75 pp) / 76.63% AUPRC (+2.29 pp)` (also `+1.00 pp` over historical `91.32%`; `F_6x2 = 91.18%` and `H_4x3 = 90.79% / 87.42% ACC` also beat `Official_S0`!).

> **Zero-Snooping Lock**: Do **NOT** re-tune or re-run `CT-RATE` main table scores using validation feedback. Any `50% Lung + 10× Memory LR` experiment is strictly reserved for Stage-D sensitivity ablation.

---

## 2. Dedicated Task A + B: 100% Authors' Native Paper Setup (`COLIPRIPrimusTrainer` / `PretrainedTrainer_Primus_150ep`)

### 2.1 Explicit Retirement of Custom `organ-v4` Modifications
- **PROHIBITED**: Do NOT use `organ_train.py`, `1,000 × B8` abbreviated steps, `5×` decoder LR (`1.25e-3`), `100`-step frozen-encoder LP stage, `-1.5` bias injection, or custom `SampleSoftDice` / annealed `pos_weight`.
- **REQUIRED (`100%` Verbatim `arXiv:2510.15042` Short Schedule + `/home/root123/ddw/primus-baseline/prepare.py` & `trainers/colipri_trainer.py`)**:
  1. **isolated `/data2` `nnU-Net` Root**: All new raw/preprocessed/results data strictly under `/data2/primus-baseline/loop-v2/nnunet_stagec/` (`0` writes to `/`, `0` edits to existing repo files; put new trainer subclasses/scripts in `/home/root123/ddw/primus-baseline/experiments/loop-v2/com_loop_stagec/` and mirror immediately to local `outputs/engineer/com-loop-stagec/code/`).
  2. **Official `COLIPRIPlans` Preprocessing (`prepare.py` Verbatim Pattern)**:
     - Convert already-downloaded `/data2/primus-baseline/loop-v2/datasets/Task06_Lung` (`Dataset006_Lung`, `63` cases) and `Task08_HepaticVessel` (`Dataset008_HepaticVessel`, `303` cases; filter `._*` macOS resource forks!) to standard `nnUNet_raw`.
     - Lock 5-fold `splits_final.json` via `generate_crossval_split(case_ids, seed=12345, n_splits=5)` (Fold `0`: `Lung` `50` train / `13` val; `HepaticVessel` `242` train / `61` val; `KiTS23` existing Fold `0` `391` train / `98` val).
     - Run `nnUNetv2_extract_fingerprint` → `nnUNetv2_plan_experiment -overwrite_target_spacing 1 1 1 -overwrite_plans_name COLIPRIPlans` (fitting `CTNormalization` strictly on Fold-0 training cases, matching repo's leakage-free Fold-0 protocol!) → set `patch_size = [160, 160, 160]`, `batch_size = 2`, `Primus` `864-D` config → `nnUNetv2_preprocess`.
  3. **Official `COLIPRIPrimusTrainer` (`PretrainedTrainer_Primus_150ep`) Hyperparameters (Identical Across `S0`, `H_6x2`, `H_4x3`)**:
     - `PRIMUS_SEED = 17` deterministic `ordered_loader` (so `S0` and `CoM-Loop` see the exact same `150` epochs × `250` steps = **`37,500` `B=2` steps = `75,000` `160³` patches**);
     - `oversample_foreground_percent = 0.33` (nnU-Net default), `enable_deep_supervision = False` (single terminal `L16` decoder output);
     - Native `nnU-Net` loss (`MemoryEfficientSoftDiceLoss + RobustCrossEntropyLoss` for `Dataset006_Lung` & `Dataset008_HepaticVessel`; nested `Region Dice + BCE` for `Dataset220_KiTS2023`);
     - `AdamW(lr=1e-4, betas=(0.9, 0.98), fused=True)`, `15`-epoch (`3,750`-step) whole-network linear warmup to `1e-4`, then `PolyLRScheduler_offset` over epochs `15..150`, `clip_grad_norm = 1.0`, CUDA AMP, logical-depth `DropPath` `0.0 → 0.2`, `triton.mix_order_reduction(s) = False` if compiled;
     - **Equal-Strength `0.05` Weight Decay Rule (`writer` §2.2)**:
       - **`S0` (`145.29M` Baseline)**: `100%` verbatim `COLIPRIPrimusTrainer` (`weight_decay = 0.05` on all network params).
       - **`CoM-Loop H_6x2` (`97.88M`, `-32.63%`, loaded from `H_6x2.pt`) & `H_4x3` (`86.21M`, `-40.66%`, loaded from `H_4x3.pt`)**: `stem + prelude + shared core C + coda + PatchDecode + 1D` (`93.5%` of params) use `AdamW(..., weight_decay=0.05)`; the non-zero folded SVD factors `(A, B)` (and `Memory.D/U`) use `weight_decay=0.0` in `AdamW` plus **exact equal-strength `0.05` proximal L2 decay anchored to their Stage-I initial tensors** $\theta \leftarrow \theta - \text{lr}(t)\cdot 0.05 \cdot (\theta - \theta_{\text{init}})$ after each successful `optimizer.step()`!
  4. **Official `nnU-Net` Final Validation**:
     - Official `nnU-Net` full-volume sliding-window predictor (`160³`, step `0.5`, Gaussian blending, **8-view 3-axis mirroring**), scoring native-grid Dice & NSD per class + Mean FG Dice + per-case JSONs + paired `B=10,000` bootstrap 95% CIs (`H_6x2 − S0`) + missed-lesion counts (`TP == 0`) + `KiTS23 case_00417` `T→C` confusion audit!

---

## 3. High-Efficiency Paired Dual-Job Scheduling on `A6000s` (`GPU 1`, `96 GiB` VRAM)
- Each `B=2`, `160³` `COLIPRIPrimusTrainer` process uses **only `~13.5–16 GiB` peak VRAM** (`BASELINE_STATUS.md` L50: `13.22 GiB`), while `GPU 1` has **`~92 GiB` free VRAM**!
- Per repo precedent (`RESEARCH.md` `calibrate_gpu.py`) and user mandate (“充分利用显存多跑任务”):
  - When `GPU 1` has `≥ 50 GiB` free VRAM, **run each dataset's matched pair (`S0` ‖ `H_6x2`) CONCURRENTLY as 2 processes on `GPU 1`** (`2 × 15 GiB = 30 GiB`, leaving `> 58 GiB` free VRAM; cap each process at `memory_fraction = 0.40` = `~39 GiB`) after verifying clean 20-step concurrent throughput & `0` OOM!
  - **Execution Waves (Continuous Milestone Sync After Every Wave)**:
    - **Wave C1 (`~2.6–2.8 h` concurrent on `GPU 1`)**: **`Lung_S0_150ep` (Full Native Paper Baseline Reproduction) ‖ `Lung_H_6x2_150ep` (Matched Flagship `CoM-Loop`)** → run official 8-view validation on all 13 val cases, compute paired 95% CI, and sync `outputs/engineer/com-loop-stagec/LUNG_150EP_NATIVE_BENCHMARK.json` immediately!
    - **Wave C2 (`~2.7–2.9 h` concurrent on `GPU 1`)**: **`Hepatic_S0_150ep` (Full Native Paper Baseline Reproduction) ‖ `Hepatic_H_6x2_150ep` (Matched Flagship `CoM-Loop`)** → run official 8-view validation on all 61 val cases, compute paired 95% CI (Vessel, Tumor, Mean FG), and sync `HEPATIC_150EP_NATIVE_BENCHMARK.json` immediately!
    - **Wave C3 (`~3.3–3.5 h` concurrent on `GPU 1`)**: **`KiTS23_H_6x2_150ep` (vs already-reproduced `Frozen_S0_150ep` `seed=17` `87.414%` 8-view / `86.84%` 1-view!) ‖ `Lung_H_4x3_150ep` (or `KiTS23_H_4x3_150ep` compact `-40.7%` Pareto row)** → run official 98-case validation (`fast_1view` + official `8-view` to match `seed=17` `87.414%` verbatim!), audit `case_00417` `T→C`, and sync `KITS23_150EP_COM_LOOP_BENCHMARK.json`!
- **Live Per-Epoch Loss & Health Telemetry**:
  - Emit JSON progress every **5 epochs** (plus Epochs `1, 5, 10, 15`) recording `train_loss`, `val_pseudo_dice`, `lr`, `grad_norm`, `memory_gate_delta_p10_p50_p90`, and `proximal_delta_rel_l2`, and sync to `outputs/engineer/com-loop-stagec/` so `main` monitors losses continuously (`training-check/SKILL.md`). If NaN/Inf or Epoch-15 `Lung` collapse (`val_pseudo_dice == 0` on both arms) ever occurs, stop & notify `main + writer` immediately!
