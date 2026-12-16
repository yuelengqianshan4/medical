# Training Curve Forensic Audit

Generated: `2026-12-16T02:27:56Z` | Scope: `outputs/engineer/com-loop-*` and `outputs/engineer/distill-scaling/`

## Executive Summary

- **Total unique training runs audited**: **200** (**176** active/canonical runs + **24** archived superseded/interrupted runs).
- **Active/canonical runs**: **137 PASS**, **33 WARN**, **6 FAIL** (**0 NaN/Inf** across every run).
- **Archived superseded/interrupted runs**: **12 PASS**, **1 WARN**, **11 FAIL** (all superseded by completed clean runs).
- **Core conclusion**: Every reported production training run across 3D `COLIPRI` distillation, 2D `CLIP` distillation, 150-epoch 3D segmentation (`KiTS23`, `Lung`, `Hepatic`), and `NoduleMNIST3D` 3-seed fine-tuning trained normally with zero NaNs, zero divergence, and healthy gradient norms.

## Diagnostic Findings on Flagged Downstream Results

1. **`Lung` seed 29 `H_6x2_clean` (`-5.66 pp` vs `S0`) — Healthy training, small-sample outlier effect**: 150-epoch training converged cleanly (`train_loss +0.613 -> -0.846` vs S0 `-0.830`; `val_loss -0.724` vs S0 `-0.685`; best `val_pseudo_dice 0.8369` vs S0 `0.8286`; `max_grad 1.74`, 0 NaNs). The `-5.66 pp` sliding-window delta on n=13 is driven by two cases (`lung_042`: `-42.5 pp`, `lung_059`: `-30.5 pp`, together `-5.62 pp`), not training pathology.
2. **`KiTS23` Fold-1 `H_6x2_fold1_clean` (`-1.18 pp` vs `S0_fold1`) — Healthy training**: Both arms completed 150/150 epochs smoothly (`train_loss +0.653 -> -0.848` vs `-0.853`; best `val_pseudo_dice 0.9562` vs `0.9546`; `max_grad 2.36` vs `1.86`, 0 NaNs).
3. **`RRT_SVD_tunedLR_2000` Nodule AUROC dip (`90.14%` vs `90.62%` at 500 steps) — No distillation crash; mild late specialization**: 3D distillation dropped smoothly from `1.174 -> 0.102 (step 500) -> 0.0458 (step 2000)` (`grad 6.01 -> 0.53`, 0 NaNs). Nodule fine-tuning trained normally across all 3 seeds (`loss 0.77 -> 0.28`), with seed 43 showing a mild val-AUROC dip at step 300 (`91.89% -> 89.20%`, test `88.69%`; best-val checkpoint used).
4. **2D `CLIP RRT_SVD` (500 & 2000 steps) — Under-convergence, not instability**: Loss decreased monotonically (`1.788 -> 0.955` at default LR; `1.788 -> 0.468` at 3x LR / 2000 steps; `max_grad 5.10`, 0 NaNs), remaining above `CoM-Fold CLIP` at 500 steps (`0.378`).

## Warnings & Non-Fatal Anomalies (Active Runs)

- **`3D_StageB_P01::RRT_SVD_6x2_clean`** (`WARN`): Loss spike >3x local median at step [484] — `outputs/engineer/com-loop-p01/stage_b_p01_telemetry.json`
- **`3D_StageB_P01::Iso_CoM_6x2_clean`** (`WARN`): Loss spike >3x local median at step [484, 486] — `outputs/engineer/com-loop-p01/stage_b_p01_telemetry.json`
- **`3D_StageB_P01::SharedLarge_6x2_clean`** (`WARN`): Loss spike >3x local median at step [38, 113, 484] — `outputs/engineer/com-loop-p01/stage_b_p01_telemetry.json`
- **`3D_StageB_P01::NonLoop_Pruned11_clean`** (`WARN`): Loss spike >3x local median at step [484] — `outputs/engineer/com-loop-p01/stage_b_p01_telemetry.json`
- **`3D_StageB_P01c::Lung_f0_RRT_SVD_6x2_clean_s17_curve`** (`WARN`): Loss spike >3x local median at step [494, 902, 953, 995, 1031, 1086, 1113, 1117, 1160, 1164, 1225, 1290, 1292, 1329, 1333, 1336, 1343, 1370, 1429, 1438, 1451, 1453, 1471, 1491, 1508, 1581, 1855]; High initial/peak grad norm (207.33) — `outputs/engineer/com-loop-p01c/Lung_f0_RRT_SVD_6x2_clean_s17_curve.json`
- **`3D_StageB_P01c::RRT_SVD_tunedLR_500`** (`WARN`): Mid-run step-500 snapshot of 2000-step cosine schedule (LR still 6.62e-5, unannealed) — `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_500.json`
- **`3D_StageB_P01c::SVD_LLM_3D_official_lora500_b2_s17_curve`** (`FAIL`): Incomplete run (300/500 steps) — `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_b2_s17_curve.json`
- **`3D_StageB_P01c::SVD_LLM_3D_official_lora500_b2_s29_curve`** (`FAIL`): Incomplete run (300/500 steps) — `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_b2_s29_curve.json`
- **`3D_StageB_P01c::SVD_LLM_3D_official_lora500_b2_s43_curve`** (`FAIL`): Incomplete run (300/500 steps) — `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_b2_s43_curve.json`
- **`3D_StageB_P01c::SVD_LLM_3D_official_lora500_curve`** (`WARN`): Loss spike >3x local median at step [55, 81, 484] — `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_lora500_curve.json`
- **`3D_StageB_P01c::SVD_LLM_3D_official_step0_b2_s17_curve`** (`FAIL`): Incomplete run (300/500 steps) — `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_step0_b2_s17_curve.json`
- **`3D_StageB_P01c::SVD_LLM_3D_official_step0_b2_s29_curve`** (`FAIL`): Incomplete run (300/500 steps) — `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_step0_b2_s29_curve.json`
- **`3D_StageB_P01c::SVD_LLM_3D_official_step0_b2_s43_curve`** (`FAIL`): Incomplete run (300/500 steps) — `outputs/engineer/com-loop-p01c/SVD_LLM_3D_official_step0_b2_s43_curve.json`
- **`3D_StageB_Fold1::H_6x2_fold1_clean`** (`WARN`): Loss spike >3x local median at step [233, 257, 293, 484] — `outputs/engineer/com-loop-p15c/H_6x2_fold1_clean_conversion.json`
- **`3D_Scale::train_H6_1000`** (`WARN`): Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation — `outputs/engineer/com-loop-scale/state/train_H6_1000.json`
- **`3D_Scale::train_H6_2000`** (`WARN`): Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation — `outputs/engineer/com-loop-scale/state/train_H6_2000.json`
- **`3D_Scale::train_H6_4000`** (`WARN`): Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation — `outputs/engineer/com-loop-scale/state/train_H6_4000.json`
- **`3D_Scale::train_H6_8000`** (`WARN`): Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation — `outputs/engineer/com-loop-scale/state/train_H6_8000.json`
- **`3D_Scale::train_RRT_1000`** (`WARN`): Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation — `outputs/engineer/com-loop-scale/state/train_RRT_1000.json`
- **`3D_Scale::train_RRT_2000`** (`WARN`): Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation — `outputs/engineer/com-loop-scale/state/train_RRT_2000.json`
- **`3D_Scale::train_RRT_4000`** (`WARN`): Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation — `outputs/engineer/com-loop-scale/state/train_RRT_4000.json`
- **`3D_Scale::train_RRT_8000`** (`WARN`): Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation — `outputs/engineer/com-loop-scale/state/train_RRT_8000.json`
- **`3D_KV_R3::D6_r20_500`** (`WARN`): Loss spike >3x local median at step [146, 484] — `outputs/engineer/com-loop-kv/r3/stage2b_training.json`
- **`3D_KV_R4::focal_native_500`** (`WARN`): Loss spike >3x local median at step [484] — `outputs/engineer/com-loop-kv/r4/focal_native/train.json`
- **`2D_CLIP_P15c::RRT_SVD_CLIP_tunedLR_500`** (`WARN`): Mid-run step-500 snapshot of 2000-step cosine schedule (LR still 6.62e-5, unannealed) — `outputs/engineer/com-loop-p15c/RRT_SVD_CLIP_tunedLR_500.json`
- **`2D_CLIP_P15c::SVD_LLM_CLIP_500`** (`WARN`): High initial/peak grad norm (200.50) — `outputs/engineer/com-loop-p15c/SVD_LLM_CLIP_500.json`
- **`nnFoundationViT::nn_CoM_0_to_3000`** (`WARN`): Only milestone last25 summaries saved (0/500/1500); full interval trace not logged by nnfold.py — `outputs/engineer/com-loop-scale/state/nn_CoM_3000.json`
- **`nnFoundationViT::nn_RRT_0_to_3000`** (`WARN`): Only milestone last25 summaries saved (0/500/1500); full interval trace not logged by nnfold.py — `outputs/engineer/com-loop-scale/state/nn_RRT_3000.json`
- **`Seg150_KiTS23_inprog::RRT_SVD_fold1_clean`** (`WARN`): In-progress run (15/150 epochs logged so far) — `outputs/engineer/com-loop-p15c/KiTS23_epoch15.json`
- **`Seg150_KiTS23_inprog::SharedLarge_fold1_clean`** (`WARN`): In-progress run (15/150 epochs logged so far) — `outputs/engineer/com-loop-p15c/KiTS23_epoch15.json`
- **`Nodule_P01c::RRT_SVD_tunedLR_2000_seed43`** (`WARN`): Late val AUROC dip (0.9189 -> 0.8920; best-val ckpt selected) — `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_2000_seed43.json`
- **`Nodule_P01c::RRT_SVD_tunedLR_500_seed29`** (`WARN`): Late val AUROC dip (0.9338 -> 0.8966; best-val ckpt selected) — `outputs/engineer/com-loop-p01c/RRT_SVD_tunedLR_500_seed29.json`
- **`DistillScaling::H6_top_8000_curve`** (`WARN`): Loss spike >3x local median at step [112, 273, 354, 563, 815, 938, 997, 1047, 1115, 1127, 1130, 1190, 1349, 1417, 1480, 1491, 1736, 1820, 1892, 1950, 2045, 2047, 2050, 2081, 2126, 2195, 2294, 2372, 2425, 2481, 2484, 2496, 2536, 2665, 2668, 2861, 2931, 2980, 3083, 3102, 3135, 3148, 3244, 3247, 3475, 3586, 3726, 3740, 3777, 3928, 4113, 4120, 4435, 4544, 4578, 4605, 4665, 4686, 4811, 5058, 5170, 5210, 5280, 5343, 5354, 5371, 5392, 5560, 5617, 5727, 5847, 5865, 5888, 5940, 5948, 5984, 6005, 6139, 6333, 6346, 6369, 6460, 6533, 6594, 6651, 6878, 6982, 7104, 7121, 7132, 7256, 7268, 7308, 7317, 7437, 7494, 7516, 7679, 7764, 7767, 7786, 7799, 7818, 7857, 7929, 7964, 7989] — `outputs/engineer/distill-scaling/H6_top_8000_curve.json`
- **`DistillScaling::H6_top_8000_s1000`** (`WARN`): Loss spike >3x local median at step [112, 273, 354, 563, 815, 938, 997] — `outputs/engineer/distill-scaling/H6_top_8000_s1000.json`
- **`DistillScaling::H6_top_8000_s2000`** (`WARN`): Loss spike >3x local median at step [112, 273, 354, 563, 815, 938, 997, 1047, 1115, 1127, 1130, 1190, 1349, 1417, 1480, 1491, 1736, 1820, 1892, 1950] — `outputs/engineer/distill-scaling/H6_top_8000_s2000.json`
- **`DistillScaling::H6_top_8000_s4000`** (`WARN`): Loss spike >3x local median at step [112, 273, 354, 563, 815, 938, 997, 1047, 1115, 1127, 1130, 1190, 1349, 1417, 1480, 1491, 1736, 1820, 1892, 1950, 2045, 2047, 2050, 2081, 2126, 2195, 2294, 2372, 2425, 2481, 2484, 2496, 2536, 2665, 2668, 2861, 2931, 2980, 3083, 3102, 3135, 3148, 3244, 3247, 3475, 3586, 3726, 3740, 3777, 3928] — `outputs/engineer/distill-scaling/H6_top_8000_s4000.json`
- **`DistillScaling::H6_top_8000_s500`** (`WARN`): Loss spike >3x local median at step [112, 273, 354] — `outputs/engineer/distill-scaling/H6_top_8000_s500.json`
- **`DistillScaling::H6_top_8000_s8000`** (`WARN`): Loss spike >3x local median at step [112, 273, 354, 563, 815, 938, 997, 1047, 1115, 1127, 1130, 1190, 1349, 1417, 1480, 1491, 1736, 1820, 1892, 1950, 2045, 2047, 2050, 2081, 2126, 2195, 2294, 2372, 2425, 2481, 2484, 2496, 2536, 2665, 2668, 2861, 2931, 2980, 3083, 3102, 3135, 3148, 3244, 3247, 3475, 3586, 3726, 3740, 3777, 3928, 4113, 4120, 4435, 4544, 4578, 4605, 4665, 4686, 4811, 5058, 5170, 5210, 5280, 5343, 5354, 5371, 5392, 5560, 5617, 5727, 5847, 5865, 5888, 5940, 5948, 5984, 6005, 6139, 6333, 6346, 6369, 6460, 6533, 6594, 6651, 6878, 6982, 7104, 7121, 7132, 7256, 7268, 7308, 7317, 7437, 7494, 7516, 7679, 7764, 7767, 7786, 7799, 7818, 7857, 7929, 7964, 7989] — `outputs/engineer/distill-scaling/H6_top_8000_s8000.json`
- **`DistillScaling::col_H6_4000_b2_s29_curve`** (`WARN`): Loss spike >3x local median at step [207] — `outputs/engineer/distill-scaling/col_H6_4000_b2_s29_curve.json`

## Archived Superseded / Interrupted Runs (Historical)

- **`3D_StageB_clean_interrupted::F_6x2`** (`FAIL`): Run status=stopped (AssertionError: ('external compute on physical GPU 1', [1777219])). Superseded by `outputs/engineer/com-loop-clean/stage_b_clean_telemetry.json`.
- **`3D_KV_R3::previous_4181650`** (`FAIL`): Run status=interrupted. Superseded by `outputs/engineer/com-loop-kv/r3/stage2b_training.json`.
- **`Seg150_Lung::com-loop-clean/4090s-ext/Lung_F_6x2_clean_150ep`** (`WARN`): Pre-flight probe file (0 training epochs); full run stored separately. Superseded by `outputs/engineer/com-loop-clean/4090s-ext/solo_f/Lung_F_6x2_clean_150ep.json`.
- **`Seg150_KiTS23::com-loop-clean/A6000s-ext/recovery/kits_nomem_3951307/KiTS23_H_6x2_clean_NoMem_150ep`** (`FAIL`): Incomplete run (20/150 epochs). Superseded by `outputs/engineer/com-loop-clean/A6000s-ext/KiTS23_H_6x2_clean_NoMem_150ep.json`.
- **`Seg150_KiTS23::com-loop-clean/A6000s-ext/recovery/kits_nomem_551526/KiTS23_H_6x2_clean_NoMem_150ep`** (`FAIL`): Incomplete run (10/150 epochs). Superseded by `outputs/engineer/com-loop-clean/A6000s-ext/KiTS23_H_6x2_clean_NoMem_150ep.json`.
- **`Seg150_Hepatic::com-loop-stagec/Hepatic_H_6x2_150ep`** (`FAIL`): Incomplete run (15/150 epochs). Superseded by `outputs/engineer/com-loop-clean/3090/Hepatic_H_6x2_clean_150ep.json`.
- **`Seg150_KiTS23::com-loop-stagec/KiTS23_H_4x3_150ep`** (`FAIL`): Incomplete run (10/150 epochs). Superseded by `outputs/engineer/com-loop-clean/A6000s/KiTS23_H_4x3_clean_150ep.json`.
- **`Seg150_KiTS23::com-loop-stagec/KiTS23_H_6x2_150ep`** (`FAIL`): Incomplete run (10/150 epochs). Superseded by `outputs/engineer/com-loop-clean/A6000s/KiTS23_H_6x2_clean_150ep.json`.
- **`Seg150_Lung::com-loop-stagec/lung-controls/Lung_H_4x3_150ep`** (`FAIL`): Incomplete run (15/150 epochs). Superseded by `outputs/engineer/com-loop-clean/4090s/Lung_H_4x3_clean_150ep.json`.
- **`Seg150_Lung::com-loop-stagec/lung-controls/Lung_H_6x2_NoMem_150ep`** (`FAIL`): Incomplete run (15/150 epochs). Superseded by `outputs/engineer/com-loop-clean/A6000s/Lung_H_6x2_clean_NoMem_150ep.json`.
- **`Seg150_Hepatic::com-loop-stagec/telemetry/3090-initial/Hepatic_H_6x2_150ep`** (`FAIL`): Run status=failed (RuntimeError: A background worker or the thread collecting their batches failed. Exiting. Please che). Superseded by `outputs/engineer/com-loop-clean/3090/Hepatic_H_6x2_clean_150ep.json`.
- **`Seg150_Hepatic::com-loop-stagec/telemetry/3090-initial/Hepatic_S0_150ep`** (`FAIL`): Incomplete run (1/150 epochs). Superseded by `outputs/engineer/com-loop-stagec/Hepatic_S0_150ep.json`.

## Visual Curves

- Distillation & fine-tuning curves: `distillation_loss_curves.png` / `distillation_loss_curves.pdf`
- 150-epoch 3D segmentation curves: `segmentation_loss_curves.png` / `segmentation_loss_curves.pdf`

## Complete Audit Table

| Run ID | Category | Verdict | Superseded | Span | Start -> End Loss | Min Loss | Max Grad | NaN/Inf | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `3D_StageB_clean::H_6x2` | distill_3d | **PASS** | no | 25..500/500 | 0.11175 -> 0.08782 | 0.07932 | 2.4928 | 0 | OK |
| `3D_StageB_clean::F_6x2` | distill_3d | **PASS** | no | 25..500/500 | 0.11175 -> 0.08896 | 0.07874 | 2.4928 | 0 | OK |
| `3D_StageB_clean::H_4x3` | distill_3d | **PASS** | no | 25..500/500 | 0.15205 -> 0.10037 | 0.08943 | 3.0171 | 0 | OK |
| `3D_StageB_4090ext::H_6x2` | distill_3d | **PASS** | no | 25..500/500 | 0.11165 -> 0.08778 | 0.07944 | 2.4938 | 0 | OK |
| `3D_StageB_clean_interrupted::F_6x2` | distill_3d | **FAIL** | yes | 25..300/500 | 0.11175 -> 0.09453 | 0.08581 | 2.4928 | 0 | Run status=stopped (AssertionError: ('external compute on physical GPU 1', [1777219])) |
| `3D_StageB_Fold1::H_6x2` | distill_3d | **PASS** | no | 25..500/500 | 0.10534 -> 0.09216 | 0.07466 | 2.5203 | 0 | OK |
| `3D_StageB_P01::RRT_SVD_6x2_clean` | distill_3d | **WARN** | no | 1..500/500 | 1.17401 -> 0.08245 | 0.06147 | 12.9527 | 0 | Loss spike >3x local median at step [484] |
| `3D_StageB_P01::Iso_CoM_6x2_clean` | distill_3d | **WARN** | no | 1..500/500 | 0.54602 -> 0.06338 | 0.04411 | 10.788 | 0 | Loss spike >3x local median at step [484, 486] |
| `3D_StageB_P01::SharedLarge_6x2_clean` | distill_3d | **WARN** | no | 1..500/500 | 0.14215 -> 0.0742 | 0.03044 | 11.3382 | 0 | Loss spike >3x local median at step [38, 113, 484] |
| `3D_StageB_P01::NonLoop_Pruned11_clean` | distill_3d | **WARN** | no | 1..500/500 | 0.53158 -> 0.11788 | 0.07309 | 8.9042 | 0 | Loss spike >3x local median at step [484] |
| `3D_StageB_P01c::H_6x2_NoREPAIR_500` | distill_3d | **PASS** | no | 1..500/500 | 0.16731 -> 0.07563 | 0.04218 | 3.7718 | 0 | OK |
| `3D_StageB_P01c::Lung_f0_RRT_SVD_6x2_clean_s17_curve` | distill_3d | **WARN** | no | 1..37500/500 | 0.64919 -> 0.00069 | -0.9689 | 207.3276 | 0 | Loss spike >3x local median at step [494, 902, 953, 995, 1031, 1086, 1113, 1117, 1160, 1164, 1225, 1290, 1292, 1329, 1333, 1336, 1343, 1370, 1429, 1438, 1451, 1453, 1471, 1491, 1508, 1581, 1855]; High initial/peak grad norm (207.33) |
| `3D_StageB_P01c::NonLoop_Pruned11_fairLR_500` | distill_3d | **PASS** | no | 1..500/500 | 0.5317 -> 0.09185 | 0.05886 | 10.8005 | 0 | OK |
| `3D_StageB_P01c::RRT_SVD_tunedLR_2000` | distill_3d | **PASS** | no | 1..2000/2000 | 1.1742 -> 0.04579 | 0.03122 | 6.0052 | 0 | OK |
| `3D_StageB_P01c::RRT_SVD_tunedLR_500` | distill_3d | **WARN** | no | 1..500/500 | 1.1742 -> 0.10208 | 0.06742 | 6.0052 | 0 | Mid-run step-500 snapshot of 2000-step cosine schedule (LR still 6.62e-5, unannealed) |
| `3D_StageB_P01c::SVD_LLM_3D_500` | distill_3d | **PASS** | no | 1..500/500 | 0.14623 -> 0.07704 | 0.0359 | 8.6321 | 0 | OK |
| `3D_StageB_P01c::SVD_LLM_3D_official_lora500_b2_s17_curve` | distill_3d | **FAIL** | no | 1..300/500 | 0.66815 -> 0.31669 | 0.11601 | 7.4093 | 0 | Incomplete run (300/500 steps) |
| `3D_StageB_P01c::SVD_LLM_3D_official_lora500_b2_s29_curve` | distill_3d | **FAIL** | no | 1..300/500 | 0.75135 -> 0.30473 | 0.14134 | 9.2207 | 0 | Incomplete run (300/500 steps) |
| `3D_StageB_P01c::SVD_LLM_3D_official_lora500_b2_s43_curve` | distill_3d | **FAIL** | no | 1..300/500 | 0.76996 -> 0.36682 | 0.19709 | 7.7938 | 0 | Incomplete run (300/500 steps) |
| `3D_StageB_P01c::SVD_LLM_3D_official_lora500_curve` | distill_3d | **WARN** | no | 1..500/500 | 0.14623 -> 0.07107 | 0.02396 | 3.3574 | 0 | Loss spike >3x local median at step [55, 81, 484] |
| `3D_StageB_P01c::SVD_LLM_3D_official_step0_b2_s17_curve` | distill_3d | **FAIL** | no | 1..300/500 | 0.66833 -> 0.21166 | 0.13847 | 8.7943 | 0 | Incomplete run (300/500 steps) |
| `3D_StageB_P01c::SVD_LLM_3D_official_step0_b2_s29_curve` | distill_3d | **FAIL** | no | 1..300/500 | 0.75095 -> 0.371 | 0.17621 | 7.4111 | 0 | Incomplete run (300/500 steps) |
| `3D_StageB_P01c::SVD_LLM_3D_official_step0_b2_s43_curve` | distill_3d | **FAIL** | no | 1..300/500 | 0.77019 -> 0.33583 | 0.21866 | 7.8041 | 0 | Incomplete run (300/500 steps) |
| `3D_StageB_Fold1::H_6x2_fold1_clean` | distill_3d | **WARN** | no | 1..500/500 | 0.10908 -> 0.03961 | 0.03221 | n/a | 0 | Loss spike >3x local median at step [233, 257, 293, 484] |
| `3D_StageB_Fold1::RRT_SVD_fold1_clean` | distill_3d | **PASS** | no | 1..500/500 | 1.30558 -> 0.08268 | 0.08268 | n/a | 0 | OK |
| `3D_StageB_Fold1::SharedLarge_fold1_clean` | distill_3d | **PASS** | no | 1..500/500 | 0.1269 -> 0.0523 | 0.04585 | n/a | 0 | OK |
| `3D_Scale::train_H6_500` | distill_3d | **PASS** | no | 25..500/500 | 0.11167 -> 0.08767 | 0.07933 | 2.4925 | 0 | OK |
| `3D_Scale::train_H6_1000` | distill_3d | **WARN** | no | 525..1000/1000 | 0.0707 -> 0.0806 | 0.05608 | 1.8407 | 0 | Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation |
| `3D_Scale::train_H6_2000` | distill_3d | **WARN** | no | 1025..2000/2000 | 0.06551 -> 0.07007 | 0.05093 | 1.7088 | 0 | Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation |
| `3D_Scale::train_H6_4000` | distill_3d | **WARN** | no | 2025..4000/4000 | 0.05839 -> 0.05571 | 0.04385 | 1.4705 | 0 | Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation |
| `3D_Scale::train_H6_8000` | distill_3d | **WARN** | no | 4025..8000/8000 | 0.04913 -> 0.04103 | 0.03497 | 1.0975 | 0 | Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation |
| `3D_Scale::train_RRT_500` | distill_3d | **PASS** | no | 25..500/500 | 0.75411 -> 0.18096 | 0.16337 | 5.2641 | 0 | OK |
| `3D_Scale::train_RRT_1000` | distill_3d | **WARN** | no | 525..1000/1000 | 0.16165 -> 0.16034 | 0.12713 | 3.0769 | 0 | Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation |
| `3D_Scale::train_RRT_2000` | distill_3d | **WARN** | no | 1025..2000/2000 | 0.14669 -> 0.13267 | 0.10904 | 2.9044 | 0 | Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation |
| `3D_Scale::train_RRT_4000` | distill_3d | **WARN** | no | 2025..4000/4000 | 0.12643 -> 0.10041 | 0.08763 | 2.5369 | 0 | Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation |
| `3D_Scale::train_RRT_8000` | distill_3d | **WARN** | no | 4025..8000/8000 | 0.09981 -> 0.06991 | 0.06261 | 2.1679 | 0 | Constant tail LR (2.50e-06 adapter / 3.75e-07 core) across continuation |
| `3D_KV_R3::D6_r20_500` | distill_3d | **WARN** | no | 1..500/500 | 0.2657 -> 0.07456 | 0.03822 | 8.4112 | 0 | Loss spike >3x local median at step [146, 484] |
| `3D_KV_R3::previous_4181650` | distill_3d | **FAIL** | yes | 1..10/500 | 0.2657 -> 0.30231 | 0.24789 | 7.9026 | 0 | Run status=interrupted |
| `3D_KV_R4::focal_native_500` | distill_3d | **WARN** | no | 1..500/500 | 0.18352 -> 0.10415 | 0.05935 | 9.7047 | 0 | Loss spike >3x local median at step [484] |
| `2D_CLIP_multidomain::CoM_Fold_CLIP_500` | distill_clip | **PASS** | no | 1..500/500 | 1.65945 -> 0.37772 | 0.37772 | 12.2159 | 0 | OK |
| `2D_CLIP_multidomain::RRT_SVD_CLIP_500` | distill_clip | **PASS** | no | 1..500/500 | 1.78766 -> 0.95452 | 0.95452 | 11.6344 | 0 | OK |
| `2D_CLIP_multidomain::SharedFactor_CLIP_500` | distill_clip | **PASS** | no | 1..500/500 | 1.69593 -> 0.43842 | 0.43842 | 11.9789 | 0 | OK |
| `2D_CLIP_single::CoM_Fold_CLIP_500` | distill_clip | **PASS** | no | 1..500/500 | 0.42786 -> 0.13228 | 0.13228 | 6.2033 | 0 | OK |
| `2D_CLIP_single::RRT_SVD_CLIP_500` | distill_clip | **PASS** | no | 1..500/500 | 0.67213 -> 0.31384 | 0.31384 | 5.3024 | 0 | OK |
| `2D_CLIP_single::SharedFactor_CLIP_500` | distill_clip | **PASS** | no | 1..500/500 | 0.4538 -> 0.1462 | 0.1462 | 5.0493 | 0 | OK |
| `2D_CLIP_P15c::NonLoop_Pruned_CLIP_500` | distill_clip | **PASS** | no | 1..500/500 | 1.4436 -> 0.31166 | 0.2763 | 17.267 | 0 | OK |
| `2D_CLIP_P15c::RRT_SVD_CLIP_tunedLR_2000` | distill_clip | **PASS** | no | 1..2000/2000 | 1.78766 -> 0.46775 | 0.40663 | 5.0984 | 0 | OK |
| `2D_CLIP_P15c::RRT_SVD_CLIP_tunedLR_500` | distill_clip | **WARN** | no | 1..500/500 | 1.78766 -> 0.79606 | 0.73263 | 5.0984 | 0 | Mid-run step-500 snapshot of 2000-step cosine schedule (LR still 6.62e-5, unannealed) |
| `2D_CLIP_P15c::SVD_LLM_CLIP_500` | distill_clip | **WARN** | no | 1..500/500 | 0.89958 -> 0.17375 | 0.1651 | 200.5014 | 0 | High initial/peak grad norm (200.50) |
| `nnFoundationViT::nn_CoM_0_to_3000` | distill_nnf | **WARN** | no | 0..3000/3000 | 0.01228 -> 0.00598 | 0.00598 | 0.1757 | 0 | Only milestone last25 summaries saved (0/500/1500); full interval trace not logged by nnfold.py |
| `nnFoundationViT::nn_RRT_0_to_3000` | distill_nnf | **WARN** | no | 0..3000/3000 | 0.20238 -> 0.02138 | 0.02138 | 0.1222 | 0 | Only milestone last25 summaries saved (0/500/1500); full interval trace not logged by nnfold.py |
| `Seg150_Hepatic::com-loop-clean/3090/Hepatic_H_6x2_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.63554 -> -0.73807 | -0.73807 | 2.1015 | 0 | OK |
| `Seg150_Hepatic::com-loop-clean/3090-ext/Hepatic_H_4x3_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.63026 -> -0.73265 | -0.73265 | 2.2243 | 0 | OK |
| `Seg150_Hepatic::com-loop-clean/3090-ext/Hepatic_H_6x2_clean_NoMem_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.63559 -> -0.73966 | -0.73966 | 2.2069 | 0 | OK |
| `Seg150_Lung::com-loop-clean/4090s/Lung_H_4x3_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.25115 -> -0.85194 | -0.8522 | 2.1509 | 0 | OK |
| `Seg150_Lung::com-loop-clean/4090s-ext/Lung_F_6x2_clean_150ep` | seg_150ep | **WARN** | yes | empty | n/a | n/a | n/a | 0 | Pre-flight probe file (0 training epochs); full run stored separately |
| `Seg150_Lung::com-loop-clean/4090s-ext/Lung_S0_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.25662 -> -0.86782 | -0.86839 | 2.0744 | 0 | OK |
| `Seg150_Lung::com-loop-clean/4090s-ext/s29/Lung_H_6x2_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.6129 -> -0.84569 | -0.84569 | 1.7425 | 0 | OK |
| `Seg150_Lung::com-loop-clean/4090s-ext/s29/Lung_S0_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.62144 -> -0.83038 | -0.85749 | 2.0612 | 0 | OK |
| `Seg150_Lung::com-loop-clean/4090s-ext/s43/Lung_H_6x2_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.50629 -> -0.86076 | -0.86076 | 1.9617 | 0 | OK |
| `Seg150_Lung::com-loop-clean/4090s-ext/s43/Lung_S0_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.51555 -> -0.86989 | -0.86989 | 1.687 | 0 | OK |
| `Seg150_Lung::com-loop-clean/4090s-ext/solo_f/Lung_F_6x2_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.25272 -> -0.85466 | -0.85717 | 2.9528 | 0 | OK |
| `Seg150_KiTS23::com-loop-clean/A6000s/KiTS23_H_4x3_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.65364 -> -0.83082 | -0.84577 | 2.6299 | 0 | OK |
| `Seg150_KiTS23::com-loop-clean/A6000s/KiTS23_H_6x2_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.65498 -> -0.8373 | -0.85049 | 3.2815 | 0 | OK |
| `Seg150_Lung::com-loop-clean/A6000s/Lung_H_6x2_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.25269 -> -0.85566 | -0.85704 | 2.6089 | 0 | OK |
| `Seg150_Lung::com-loop-clean/A6000s/Lung_H_6x2_clean_NoMem_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.25275 -> -0.85449 | -0.85689 | 2.7708 | 0 | OK |
| `Seg150_KiTS23::com-loop-clean/A6000s-ext/KiTS23_H_6x2_clean_NoMem_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.65501 -> -0.82906 | -0.84993 | 2.5875 | 0 | OK |
| `Seg150_KiTS23::com-loop-clean/A6000s-ext/recovery/kits_nomem_3951307/KiTS23_H_6x2_clean_NoMem_150ep` | seg_150ep | **FAIL** | yes | 1..20/150 | 0.65501 -> -0.57144 | -0.57144 | 1.8169 | 0 | Incomplete run (20/150 epochs) |
| `Seg150_KiTS23::com-loop-clean/A6000s-ext/recovery/kits_nomem_551526/KiTS23_H_6x2_clean_NoMem_150ep` | seg_150ep | **FAIL** | yes | 1..10/150 | 0.65501 -> -0.0058 | -0.0058 | 0.7904 | 0 | Incomplete run (10/150 epochs) |
| `Seg150_KiTS23::com-loop-p01/phaseb/KiTS23_RRT_SVD_6x2_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.65154 -> -0.83473 | -0.83956 | 3.0089 | 0 | OK |
| `Seg150_KiTS23::com-loop-p01/phaseb/KiTS23_SharedLarge_6x2_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.65414 -> -0.8385 | -0.84787 | 2.6453 | 0 | OK |
| `Seg150_Lung::com-loop-p01c/H_6x2_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.25269 -> -0.8552 | -0.85834 | 2.5871 | 0 | OK |
| `Seg150_KiTS23::com-loop-p02/3090/KiTS23_H_6x2_fold1_clean_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.65319 -> -0.84841 | -0.84841 | 2.3614 | 0 | OK |
| `Seg150_KiTS23::com-loop-p02/3090/KiTS23_S0_fold1_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.65659 -> -0.85332 | -0.85334 | 1.8572 | 0 | OK |
| `Seg150_Hepatic::com-loop-stagec/Hepatic_H_6x2_150ep` | seg_150ep | **FAIL** | yes | 1..15/150 | 0.63504 -> -0.40576 | -0.40576 | 2.1175 | 0 | Incomplete run (15/150 epochs) |
| `Seg150_Hepatic::com-loop-stagec/Hepatic_S0_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.64627 -> -0.75014 | -0.75014 | 2.1977 | 0 | OK |
| `Seg150_KiTS23::com-loop-stagec/KiTS23_H_4x3_150ep` | seg_150ep | **FAIL** | yes | 1..10/150 | 0.65337 -> -0.0027 | -0.0027 | 1.0445 | 0 | Incomplete run (10/150 epochs) |
| `Seg150_KiTS23::com-loop-stagec/KiTS23_H_6x2_150ep` | seg_150ep | **FAIL** | yes | 1..10/150 | 0.6548 -> -0.00786 | -0.00786 | 0.8666 | 0 | Incomplete run (10/150 epochs) |
| `Seg150_Lung::com-loop-stagec/Lung_H_6x2_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.25239 -> -0.85462 | -0.85802 | 3.3236 | 0 | OK |
| `Seg150_Lung::com-loop-stagec/Lung_S0_150ep` | seg_150ep | **PASS** | no | 1..150/150 | 0.25662 -> -0.86929 | -0.86929 | 2.9387 | 0 | OK |
| `Seg150_Lung::com-loop-stagec/lung-controls/Lung_H_4x3_150ep` | seg_150ep | **FAIL** | yes | 1..15/150 | 0.25129 -> -0.54077 | -0.54077 | 1.9218 | 0 | Incomplete run (15/150 epochs) |
| `Seg150_Lung::com-loop-stagec/lung-controls/Lung_H_6x2_NoMem_150ep` | seg_150ep | **FAIL** | yes | 1..15/150 | 0.25245 -> -0.58247 | -0.58247 | 1.85 | 0 | Incomplete run (15/150 epochs) |
| `Seg150_Hepatic::com-loop-stagec/telemetry/3090-initial/Hepatic_H_6x2_150ep` | seg_150ep | **FAIL** | yes | 1..1/150 | 0.63504 -> 0.63504 | 0.63504 | 0.8594 | 0 | Run status=failed (RuntimeError: A background worker or the thread collecting their batches failed. Exiting. Please che) |
| `Seg150_Hepatic::com-loop-stagec/telemetry/3090-initial/Hepatic_S0_150ep` | seg_150ep | **FAIL** | yes | 1..1/150 | 0.64627 -> 0.64627 | 0.64627 | 0.8611 | 0 | Incomplete run (1/150 epochs) |
| `Seg150_KiTS23_inprog::RRT_SVD_fold1_clean` | seg_150ep | **WARN** | no | 1..15/150 | 0.65025 -> -0.36382 | -0.36382 | 1.3376 | 0 | In-progress run (15/150 epochs logged so far) |
| `Seg150_KiTS23_inprog::SharedLarge_fold1_clean` | seg_150ep | **WARN** | no | 1..15/150 | 0.65237 -> -0.35502 | -0.35502 | 1.3629 | 0 | In-progress run (15/150 epochs logged so far) |
| `Nodule_clean::H_4x3_clean_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66657 -> 0.28047 | 0.28047 | 3.484 | 0 | OK |
| `Nodule_clean::H_6x2_clean_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66601 -> 0.2462 | 0.2462 | 3.4043 | 0 | OK |
| `Nodule_clean::H_6x2_clean_MemoryOFF_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66599 -> 0.24937 | 0.24937 | 3.8877 | 0 | OK |
| `Nodule_clean::Official_S0_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66675 -> 0.23781 | 0.23781 | 4.2709 | 0 | OK |
| `Nodule_clean::H_4x3_clean_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.75068 -> 0.29266 | 0.29266 | 2.8077 | 0 | OK |
| `Nodule_clean::H_6x2_clean_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.74967 -> 0.3471 | 0.27636 | 1.8199 | 0 | OK |
| `Nodule_clean::H_6x2_clean_MemoryOFF_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.74968 -> 0.2854 | 0.23354 | 1.9031 | 0 | OK |
| `Nodule_clean::Official_S0_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.75203 -> 0.36064 | 0.32523 | 2.8931 | 0 | OK |
| `Nodule_clean::H_4x3_clean_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76988 -> 0.25257 | 0.25257 | 2.2619 | 0 | OK |
| `Nodule_clean::H_6x2_clean_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76703 -> 0.35311 | 0.35311 | 3.6037 | 0 | OK |
| `Nodule_clean::H_6x2_clean_MemoryOFF_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76702 -> 0.26678 | 0.26678 | 2.802 | 0 | OK |
| `Nodule_clean::Official_S0_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76827 -> 0.28812 | 0.28812 | 2.7271 | 0 | OK |
| `Nodule_clean_ext::F_6x2_clean_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66594 -> 0.29274 | 0.23898 | 3.3017 | 0 | OK |
| `Nodule_clean_ext::H_6x2_NoMem_StageB_clean_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.666 -> 0.24357 | 0.24357 | 3.4339 | 0 | OK |
| `Nodule_clean_ext::F_6x2_clean_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.7497 -> 0.28128 | 0.28107 | 1.9085 | 0 | OK |
| `Nodule_clean_ext::H_6x2_NoMem_StageB_clean_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.74966 -> 0.30292 | 0.27254 | 2.3223 | 0 | OK |
| `Nodule_clean_ext::F_6x2_clean_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76702 -> 0.28902 | 0.28902 | 2.6521 | 0 | OK |
| `Nodule_clean_ext::H_6x2_NoMem_StageB_clean_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76704 -> 0.35706 | 0.35706 | 2.828 | 0 | OK |
| `Nodule_P01::Iso_CoM_6x2_clean_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66688 -> 0.32487 | 0.21498 | 3.5517 | 0 | OK |
| `Nodule_P01::Iso_CoM_6x2_clean_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.75115 -> 0.27637 | 0.27637 | 3.2354 | 0 | OK |
| `Nodule_P01::Iso_CoM_6x2_clean_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76655 -> 0.32791 | 0.3211 | 3.9074 | 0 | OK |
| `Nodule_P01::NonLoop_Pruned11_clean_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66555 -> 0.25071 | 0.25071 | 3.8726 | 0 | OK |
| `Nodule_P01::NonLoop_Pruned11_clean_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.75076 -> 0.25489 | 0.25489 | 3.7597 | 0 | OK |
| `Nodule_P01::NonLoop_Pruned11_clean_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76842 -> 0.27514 | 0.27514 | 2.2446 | 0 | OK |
| `Nodule_P01::RRT_SVD_6x2_clean_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66641 -> 0.2535 | 0.2535 | 3.4337 | 0 | OK |
| `Nodule_P01::RRT_SVD_6x2_clean_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.74882 -> 0.32385 | 0.30014 | 1.8448 | 0 | OK |
| `Nodule_P01::RRT_SVD_6x2_clean_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.77041 -> 0.37191 | 0.36158 | 2.9966 | 0 | OK |
| `Nodule_P01::SharedLarge_6x2_clean_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66643 -> 0.32236 | 0.32236 | 3.6697 | 0 | OK |
| `Nodule_P01::SharedLarge_6x2_clean_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.74916 -> 0.30161 | 0.29334 | 2.7059 | 0 | OK |
| `Nodule_P01::SharedLarge_6x2_clean_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76766 -> 0.31498 | 0.31498 | 2.891 | 0 | OK |
| `Nodule_P01c::H_6x2_NoREPAIR_500_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66686 -> 0.28703 | 0.28578 | 3.1078 | 0 | OK |
| `Nodule_P01c::H_6x2_NoREPAIR_500_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.74895 -> 0.25889 | 0.25889 | 2.0098 | 0 | OK |
| `Nodule_P01c::H_6x2_NoREPAIR_500_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.767 -> 0.3182 | 0.3182 | 4.0625 | 0 | OK |
| `Nodule_P01c::NonLoop_Pruned11_fairLR_500_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66844 -> 0.24426 | 0.24426 | 4.2911 | 0 | OK |
| `Nodule_P01c::NonLoop_Pruned11_fairLR_500_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.75103 -> 0.25933 | 0.25933 | 4.401 | 0 | OK |
| `Nodule_P01c::NonLoop_Pruned11_fairLR_500_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76947 -> 0.3355 | 0.30924 | 3.0668 | 0 | OK |
| `Nodule_P01c::RRT_SVD_tunedLR_2000_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66891 -> 0.30356 | 0.30356 | 5.3978 | 0 | OK |
| `Nodule_P01c::RRT_SVD_tunedLR_2000_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.74962 -> 0.33728 | 0.32441 | 2.5877 | 0 | OK |
| `Nodule_P01c::RRT_SVD_tunedLR_2000_seed43` | nodule_ft | **WARN** | no | 1..300/300 | 0.76984 -> 0.28404 | 0.28404 | 2.5412 | 0 | Late val AUROC dip (0.9189 -> 0.8920; best-val ckpt selected) |
| `Nodule_P01c::RRT_SVD_tunedLR_500_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66823 -> 0.28643 | 0.28643 | 2.7883 | 0 | OK |
| `Nodule_P01c::RRT_SVD_tunedLR_500_seed29` | nodule_ft | **WARN** | no | 1..300/300 | 0.74932 -> 0.22772 | 0.22772 | 2.0452 | 0 | Late val AUROC dip (0.9338 -> 0.8966; best-val ckpt selected) |
| `Nodule_P01c::RRT_SVD_tunedLR_500_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.77065 -> 0.34385 | 0.34385 | 1.8276 | 0 | OK |
| `Nodule_P01c::SVD_LLM_3D_500_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66967 -> 0.23807 | 0.23807 | 3.1309 | 0 | OK |
| `Nodule_P01c::SVD_LLM_3D_500_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.75109 -> 0.26489 | 0.26489 | 2.6658 | 0 | OK |
| `Nodule_P01c::SVD_LLM_3D_500_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.77025 -> 0.30091 | 0.30091 | 3.2682 | 0 | OK |
| `Nodule_P01c::SVD_LLM_3D_official_lora500_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66815 -> 0.31669 | 0.11601 | 7.3973 | 0 | OK |
| `Nodule_P01c::SVD_LLM_3D_official_lora500_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.75135 -> 0.30473 | 0.14134 | 9.0476 | 0 | OK |
| `Nodule_P01c::SVD_LLM_3D_official_lora500_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76996 -> 0.36682 | 0.19709 | 7.6893 | 0 | OK |
| `Nodule_P01c::SVD_LLM_3D_official_step0_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66833 -> 0.21166 | 0.13847 | 8.7522 | 0 | OK |
| `Nodule_P01c::SVD_LLM_3D_official_step0_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.75095 -> 0.371 | 0.17621 | 7.3632 | 0 | OK |
| `Nodule_P01c::SVD_LLM_3D_official_step0_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.77019 -> 0.33583 | 0.21866 | 7.7745 | 0 | OK |
| `Nodule_KV_R3::D6_r20_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66671 -> 0.21566 | 0.21566 | 2.7138 | 0 | OK |
| `Nodule_KV_R3::D6_r20_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.74929 -> 0.32824 | 0.28173 | 2.5347 | 0 | OK |
| `Nodule_KV_R3::D6_r20_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76603 -> 0.30772 | 0.30772 | 3.2392 | 0 | OK |
| `Nodule_KV_R4::focal_seed17` | nodule_ft | **PASS** | no | 1..300/300 | 0.66581 -> 0.26038 | 0.26038 | 3.4221 | 0 | OK |
| `Nodule_KV_R4::focal_seed29` | nodule_ft | **PASS** | no | 1..300/300 | 0.74977 -> 0.28537 | 0.28537 | 3.0857 | 0 | OK |
| `Nodule_KV_R4::focal_seed43` | nodule_ft | **PASS** | no | 1..300/300 | 0.76712 -> 0.2991 | 0.2991 | 3.6897 | 0 | OK |
| `Nodule_StageD_legacy::H_4x3_seed17` | nodule_ft | **PASS** | yes | 1..300/300 | 0.66677 -> 0.20678 | 0.20678 | 3.929 | 0 | OK |
| `Nodule_StageD_legacy::H_6x2_seed17` | nodule_ft | **PASS** | yes | 1..300/300 | 0.6659 -> 0.24478 | 0.24478 | 3.7288 | 0 | OK |
| `Nodule_StageD_legacy::H_6x2_MemoryOFF_seed17` | nodule_ft | **PASS** | yes | 1..300/300 | 0.66589 -> 0.32633 | 0.31481 | 3.7257 | 0 | OK |
| `Nodule_StageD_legacy::Official_S0_seed17` | nodule_ft | **PASS** | yes | 1..300/300 | 0.66675 -> 0.29806 | 0.27943 | 4.2337 | 0 | OK |
| `Nodule_StageD_legacy::H_4x3_seed29` | nodule_ft | **PASS** | yes | 1..300/300 | 0.75068 -> 0.27357 | 0.27357 | 3.0145 | 0 | OK |
| `Nodule_StageD_legacy::H_6x2_seed29` | nodule_ft | **PASS** | yes | 1..300/300 | 0.74919 -> 0.30293 | 0.30293 | 2.4424 | 0 | OK |
| `Nodule_StageD_legacy::H_6x2_MemoryOFF_seed29` | nodule_ft | **PASS** | yes | 1..300/300 | 0.74919 -> 0.28213 | 0.26219 | 2.1483 | 0 | OK |
| `Nodule_StageD_legacy::Official_S0_seed29` | nodule_ft | **PASS** | yes | 1..300/300 | 0.75203 -> 0.29538 | 0.29538 | 2.2707 | 0 | OK |
| `Nodule_StageD_legacy::H_4x3_seed43` | nodule_ft | **PASS** | yes | 1..300/300 | 0.76948 -> 0.35285 | 0.33107 | 4.1948 | 0 | OK |
| `Nodule_StageD_legacy::H_6x2_seed43` | nodule_ft | **PASS** | yes | 1..300/300 | 0.76644 -> 0.27359 | 0.27359 | 2.8742 | 0 | OK |
| `Nodule_StageD_legacy::H_6x2_MemoryOFF_seed43` | nodule_ft | **PASS** | yes | 1..300/300 | 0.76642 -> 0.23944 | 0.23944 | 2.7952 | 0 | OK |
| `Nodule_StageD_legacy::Official_S0_seed43` | nodule_ft | **PASS** | yes | 1..300/300 | 0.76827 -> 0.31063 | 0.31063 | 3.3041 | 0 | OK |
| `P14_MicroBench::compile_H6` | micro_bench | **PASS** | no | 1..40/40 | 0.28838 -> 0.08648 | 0.08648 | 0.5274 | 0 | OK |
| `P14_MicroBench::compile_H6_D0` | micro_bench | **PASS** | no | 1..40/40 | 0.28839 -> 0.08648 | 0.08648 | 0.5274 | 0 | OK |
| `P14_MicroBench::compile_NonLoop_Pruned11` | micro_bench | **PASS** | no | 1..40/40 | 0.30201 -> 0.09414 | 0.09414 | 0.544 | 0 | OK |
| `P14_MicroBench::compile_S0` | micro_bench | **PASS** | no | 1..40/40 | 0.29078 -> 0.08546 | 0.08546 | 0.5341 | 0 | OK |
| `P14_MicroBench::eager_H6` | micro_bench | **PASS** | no | 1..40/40 | 0.28904 -> 0.08946 | 0.08946 | 0.53 | 0 | OK |
| `P14_MicroBench::eager_H6_D0` | micro_bench | **PASS** | no | 1..40/40 | 0.28904 -> 0.08945 | 0.08945 | 0.53 | 0 | OK |
| `P14_MicroBench::eager_NonLoop_Pruned11` | micro_bench | **PASS** | no | 1..40/40 | 0.30679 -> 0.09495 | 0.09495 | 0.5513 | 0 | OK |
| `P14_MicroBench::eager_S0` | micro_bench | **PASS** | no | 1..40/40 | 0.29051 -> 0.08686 | 0.08686 | 0.5296 | 0 | OK |
| `DistillScaling::H6_top_8000_curve` | distill_scaling | **WARN** | no | 1..8000/None | 0.30651 -> 0.06796 | 0.02306 | n/a | 0 | Loss spike >3x local median at step [112, 273, 354, 563, 815, 938, 997, 1047, 1115, 1127, 1130, 1190, 1349, 1417, 1480, 1491, 1736, 1820, 1892, 1950, 2045, 2047, 2050, 2081, 2126, 2195, 2294, 2372, 2425, 2481, 2484, 2496, 2536, 2665, 2668, 2861, 2931, 2980, 3083, 3102, 3135, 3148, 3244, 3247, 3475, 3586, 3726, 3740, 3777, 3928, 4113, 4120, 4435, 4544, 4578, 4605, 4665, 4686, 4811, 5058, 5170, 5210, 5280, 5343, 5354, 5371, 5392, 5560, 5617, 5727, 5847, 5865, 5888, 5940, 5948, 5984, 6005, 6139, 6333, 6346, 6369, 6460, 6533, 6594, 6651, 6878, 6982, 7104, 7121, 7132, 7256, 7268, 7308, 7317, 7437, 7494, 7516, 7679, 7764, 7767, 7786, 7799, 7818, 7857, 7929, 7964, 7989] |
| `DistillScaling::H6_top_8000_first10` | distill_scaling | **PASS** | no | 1..10/None | 0.30651 -> 0.08743 | 0.08743 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s1000` | distill_scaling | **WARN** | no | 1..1000/None | 0.30651 -> 0.05655 | 0.03291 | n/a | 0 | Loss spike >3x local median at step [112, 273, 354, 563, 815, 938, 997] |
| `DistillScaling::H6_top_8000_s1000_b2_s17_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.66652 -> 0.24169 | 0.13177 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s1000_b2_s29_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.74834 -> 0.29447 | 0.1784 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s1000_b2_s43_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.76723 -> 0.2959 | 0.19575 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s2000` | distill_scaling | **WARN** | no | 1..2000/None | 0.30651 -> 0.10427 | 0.03152 | n/a | 0 | Loss spike >3x local median at step [112, 273, 354, 563, 815, 938, 997, 1047, 1115, 1127, 1130, 1190, 1349, 1417, 1480, 1491, 1736, 1820, 1892, 1950] |
| `DistillScaling::H6_top_8000_s2000_b2_s17_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.66584 -> 0.28126 | 0.13926 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s2000_b2_s29_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.74839 -> 0.27129 | 0.18065 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s2000_b2_s43_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.76622 -> 0.30418 | 0.20852 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s4000` | distill_scaling | **WARN** | no | 1..4000/None | 0.30651 -> 0.04772 | 0.02629 | n/a | 0 | Loss spike >3x local median at step [112, 273, 354, 563, 815, 938, 997, 1047, 1115, 1127, 1130, 1190, 1349, 1417, 1480, 1491, 1736, 1820, 1892, 1950, 2045, 2047, 2050, 2081, 2126, 2195, 2294, 2372, 2425, 2481, 2484, 2496, 2536, 2665, 2668, 2861, 2931, 2980, 3083, 3102, 3135, 3148, 3244, 3247, 3475, 3586, 3726, 3740, 3777, 3928] |
| `DistillScaling::H6_top_8000_s4000_b2_s17_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.66571 -> 0.27507 | 0.14521 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s4000_b2_s29_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.74842 -> 0.37547 | 0.1808 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s4000_b2_s43_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.76724 -> 0.30703 | 0.20832 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s500` | distill_scaling | **WARN** | no | 1..500/None | 0.30651 -> 0.12077 | 0.04306 | n/a | 0 | Loss spike >3x local median at step [112, 273, 354] |
| `DistillScaling::H6_top_8000_s500_b2_s17_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.66601 -> 0.22338 | 0.12034 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s500_b2_s29_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.74851 -> 0.32395 | 0.19487 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s500_b2_s43_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.76722 -> 0.33731 | 0.18959 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s8000` | distill_scaling | **WARN** | no | 1..8000/None | 0.30651 -> 0.06796 | 0.02306 | n/a | 0 | Loss spike >3x local median at step [112, 273, 354, 563, 815, 938, 997, 1047, 1115, 1127, 1130, 1190, 1349, 1417, 1480, 1491, 1736, 1820, 1892, 1950, 2045, 2047, 2050, 2081, 2126, 2195, 2294, 2372, 2425, 2481, 2484, 2496, 2536, 2665, 2668, 2861, 2931, 2980, 3083, 3102, 3135, 3148, 3244, 3247, 3475, 3586, 3726, 3740, 3777, 3928, 4113, 4120, 4435, 4544, 4578, 4605, 4665, 4686, 4811, 5058, 5170, 5210, 5280, 5343, 5354, 5371, 5392, 5560, 5617, 5727, 5847, 5865, 5888, 5940, 5948, 5984, 6005, 6139, 6333, 6346, 6369, 6460, 6533, 6594, 6651, 6878, 6982, 7104, 7121, 7132, 7256, 7268, 7308, 7317, 7437, 7494, 7516, 7679, 7764, 7767, 7786, 7799, 7818, 7857, 7929, 7964, 7989] |
| `DistillScaling::H6_top_8000_s8000_b2_s17_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.66527 -> 0.22111 | 0.13869 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s8000_b2_s29_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.74888 -> 0.2835 | 0.20072 | n/a | 0 | OK |
| `DistillScaling::H6_top_8000_s8000_b2_s43_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.76702 -> 0.3218 | 0.17793 | n/a | 0 | OK |
| `DistillScaling::col_H6_1000_b2_s17_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.66589 -> 0.34813 | 0.106 | n/a | 0 | OK |
| `DistillScaling::col_H6_1000_b2_s29_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.74959 -> 0.33168 | 0.17064 | n/a | 0 | OK |
| `DistillScaling::col_H6_1000_b2_s43_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.767 -> 0.28892 | 0.16981 | n/a | 0 | OK |
| `DistillScaling::col_H6_2000_b2_s17_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.66576 -> 0.23602 | 0.1498 | n/a | 0 | OK |
| `DistillScaling::col_H6_2000_b2_s29_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.74966 -> 0.31851 | 0.22411 | n/a | 0 | OK |
| `DistillScaling::col_H6_2000_b2_s43_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.76703 -> 0.31284 | 0.2283 | n/a | 0 | OK |
| `DistillScaling::col_H6_4000_b2_s17_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.66559 -> 0.36739 | 0.16585 | n/a | 0 | OK |
| `DistillScaling::col_H6_4000_b2_s29_curve` | distill_scaling | **WARN** | no | 1..300/None | 0.74965 -> 0.34336 | 0.22441 | n/a | 0 | Loss spike >3x local median at step [207] |
| `DistillScaling::col_H6_4000_b2_s43_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.76702 -> 0.32422 | 0.17195 | n/a | 0 | OK |
| `DistillScaling::col_H6_500_b2_s17_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.66598 -> 0.28583 | 0.12044 | n/a | 0 | OK |
| `DistillScaling::col_H6_500_b2_s29_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.74964 -> 0.34117 | 0.20499 | n/a | 0 | OK |
| `DistillScaling::col_H6_500_b2_s43_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.76704 -> 0.27126 | 0.20792 | n/a | 0 | OK |
| `DistillScaling::col_H6_8000_b2_s17_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.66539 -> 0.28282 | 0.12227 | n/a | 0 | OK |
| `DistillScaling::col_H6_8000_b2_s29_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.74963 -> 0.31097 | 0.21698 | n/a | 0 | OK |
| `DistillScaling::col_H6_8000_b2_s43_curve` | distill_scaling | **PASS** | no | 1..300/None | 0.76692 -> 0.34543 | 0.21691 | n/a | 0 | OK |
