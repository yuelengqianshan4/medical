# Stage-3 Iteration-2 & Wave-3 Autonomous Execution Spec (`stage3_iter2`)

> **Mode**: `AUTO_PROCEED = true` (`Verify → Diagnose → Iterate`)  
> **Code Dir**: `/home/root123/ddw/primus-baseline/experiments/loop-v2/stage3_iter2/` (NEW isolated directory; **DO NOT modify** `stage2/` or `stage3_clean/`)  
> **Output & Cache Dir**: `/data2/primus-baseline/loop-v2/stage3-iter2/` (**ZERO big writes to `/`**; redirect `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `HF_HOME` under `/data2/primus-baseline/loop-v2/stage3-iter2/cache/`)  
> **Environment**: `/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python` (strictly reuse, zero package installs)  
> **GPU Policy**: `A6000s` ONLY. Use idle **GPU 1** immediately; poll **GPU 0** before every queued job and auto-co-schedule independent jobs onto GPU 0 **ONLY** when `used_mib < 2000` and `utilization.gpu == 0%`. Never stack two heavy training/timing jobs on the same physical GPU (`B=4/8` already runs at `100%` SM util / `537–561 W`; exclusive single-process GPU is mandatory during `bench_iter2`). **DO** overlap CPU preprocessing (`Task06` `1.25mm` + `Task08` `[1.5,1.5,2.5]mm`) in background threads during `e2_v2_train` (pausing automatically via `PAUSE_IO` during `e2_v2_bench`).

---

## 1. Track 2A — `E2-V2` Backbone + Decoupled Normalized Sliding-Window `PreCodaGate-V2` + Idle-GPU 98-Case Benchmark (`~55 min`)

### 1.1 `E2-V2` Backbone Training (`e2_v2_train`, `3,750` `B=4` steps, cap `3,600 s`)
- **Init**: Reuse `Stage-I v2 Clean` checkpoint `/data2/primus-baseline/loop-v2/stage3-clean/E2_Clean/aligned.safetensors` (`sha256: 30cfe777ea1b...`, `bridges=False`), loading encoder + `norms` + `down_projection` + `up_projection` (`strict=False` only for the upgraded `gate` module).
- **Stream & Teacher Cache**: Exact locked `E1` stream `845c706be74ca9420651bae51a7909abb72af60830bb70b8dcef2cdf5471df0f` (`oversample_foreground_percent = 0.33`, `4,950 / 15,000` forced fg) and read-only teacher cache `27f4533e6b94bd1586d85c7a440a074296459c80435b831d0e0e600673a3fd15` (`3,750/3,750` hits).
- **Three Fixes from Wave-1 Forensics**:
  1. **`shared_core_grad_divisor = 1`** (NO `1/3` division on `student.core` gradients — matches `Arm B`'s `77.86% / 66.03%` winning optimizer dynamics).
  2. **Decouple gate from backbone**: Freeze `student.gate.requires_grad_(False)` during backbone training so gate gradients NEVER enter `clip_grad_norm_(backbone_params, 1.0)`.
  3. **3-Exit True-Prefix Supervision**: From `cycle_states(ct) -> (h6, h10, h14), rope, grid`, decode `y8`, `y12`, `y16` through shared `exit_tokens` + `decode`, and optimize:
     `loss = 1.0 * seg(y16, truth) + 0.25 * seg(y12, truth) + 0.20 * seg(y8, truth) + 0.10 * (1 - cos(attn16, teacher_ref))`
- Save `E2_V2/backbone_final.pt` + `E2_V2/train.json`.

### 1.2 `PreCodaGate-V2` Architecture & Real Sliding-Window Fit (`e2_v2_gate_fit`, `~7 min`, cap `1,200 s`)
- **Architecture (`PreCodaGateV2`, `~58.4K` params, `< 0.15 ms` per 8-window batch)**:
  - Token-wise detector on detached `h_6` (`(B, N=8000, D=864)`):
    `u = Linear(64, 16)(GELU(Linear(864, 64)(LayerNorm(864)(h6.detach()))))` → `(B, N, 16)`
  - Multi-scale spatial token pooling preserving 1-token small peripheral tumors:
    `feat = cat([u.amax(1), topk_mean(u, 8), topk_mean(u, 32), topk_mean(u, 128), u.mean(1)], dim=-1)` → `(B, 80)`
  - Output head: `Linear(80, 3)` returning `(logit_fg, logit_masses, logit_hard)`.
- **Leakage-Free Sliding-Window Training Split**:
  - From the `391` fold-0 training patients (`seed=17`), deterministically select `64` **gate-train** patients and `32` disjoint **gate-calibration** patients (`0` overlap with each other and **`0` overlap with the `98` fold-0 validation patients**!).
  - On the `64` gate-train patients (`~6,400` real 3D sliding windows, naturally containing `~51%` pure-background windows):
    - Precompute per-window ground-truth targets once (`~90 s` under `inference_mode` BF16): `has_fg` (`max_label > 0`), `has_masses` (`max_label >= 2`), `gap8 = loss_window(y8, y) - loss_window(y16, y)`, `gap12 = loss_window(y12, y) - loss_window(y16, y)`. Define `is_hard8 = (gap8 > median(gap8[has_fg]))` (or `has_masses | (gap8 > quantile 0.55)`).
    - Train ONLY `student.gate` (`backbone` frozen in `eval()` mode) for `6` epochs over those `6,400` real sliding windows (`batch=16` windows, `AdamW(lr=2e-3, weight_decay=1e-2)`, cosine LR):
      - `loss_fg = BCEWithLogits(logit_fg, has_fg, weight = 1.0 + 3.0 * has_masses)`
      - `loss_mass = BCEWithLogits(logit_masses, has_masses)`
      - `loss_hard = BCEWithLogits(logit_hard[has_fg], is_hard8[has_fg])`
      - Verify and log gate-cal AUROC for `p_non_bg = torch.maximum(sigmoid(logit_fg), sigmoid(logit_masses))` vs `has_fg` (expect **`AUROC >= 0.96`** and background skip fraction **`>= 38%`** at `>= 99.5%` fg window recall & `>= 99.8%` masses window recall!).
  - **Calibration Fix (`select_thresholds`)**:
    - Use `p_non_bg = max(sigmoid(logit_fg), sigmoid(logit_masses))` for Tier-0 background gating and `p_deep = 0.5 * sigmoid(logit_masses) + 0.5 * sigmoid(logit_hard)` for Tier-1 vs Tier-2 gating.
    - Set `tau_bg = float(min(0.50, bound(fg, 995), bound(mass, 998)))` (removing the old `0.15` ceiling that artificially blocked confident background skips!).
- Save combined `E2_V2/checkpoint_final.pt` + `E2_V2/gate_fit.json`.

### 1.3 Exclusive Idle-GPU 98-Case Interleaved Timing & Accuracy Benchmark (`e2_v2_bench`, `~20 min`, cap `3,000 s`)
- Enforce `ExclusiveGPU` (`PAUSE_IO` active, `0` other compute PIDs on GPU 1, `new_compiled_graphs_during_timing == 0`, pre-warm all batch shapes `1..8`).
- Interleave per-case rotated policies in one session:
  1. `S0_L16` (`145.29M` reference)
  2. `fixed_L16`, `fixed_L12`, `fixed_L8`
  3. `two_tier` (`Tier 0 h6-skip [-8,-8,-8]` vs `Tier 2 L16`)
  4. `three_tier_L8_balanced` (`Tier 0 h6-skip` / `Tier 1 L8` / `Tier 2 L16`, `q=0.50`) & `three_tier_L8_fast` (`q=0.65`)
  5. `three_tier_L12_balanced` (`Tier 0 h6-skip` / `Tier 1 L12` / `Tier 2 L16`, `q=0.55`)
- Save `E2_V2/{eval,calibration,oracle}.json` + `eval_cases/case_*.json`, and immediately sync JSONs to `/Users/moon/.gemini/antigravity/scratch/superaris-workspace/outputs/engineer/stage3-iter2/E2_V2/`.

---

## 2. Track 2B — Cross-Organ 3D Segmentation (`MSD Task06_Lung v2` + `MSD Task08_HepaticVessel`, `B=8`, `~55 min`)

- **Shared `Loop-Once` Initialization Protocol**:
  - `S0`: Official `COLIPRI-CRM` (`145.29M`, `/data2/primus-baseline/weights/model.safetensors`)
  - `S2a`: Stage-I aligned 8-block shallow (`73.47M`, `/data2/primus-baseline/loop-v2/stage2/S2a/aligned.safetensors`)
  - `E2`: Bridge-free `Stage-I v2 Clean` (`73.50M`, `/data2/primus-baseline/loop-v2/stage3-clean/E2_Clean/aligned.safetensors` + fresh `PreCodaGateV2`, **`shared_core_grad_divisor = 1`**, `loss = seg(L16) + 0.25*seg(L12) + 0.20*seg(L8)`)
  - All 3 arms share the exact same seeded `up_projection` init (`decoder_init_sha256` verified identical), **final decoder conv bias initialized to `-2.2`**, **`BATCH = 8` (`~45 GiB` VRAM)**, **`UPDATES = 1,000` (`8,000` patches)**, `lr_peak = 2.0e-4` (`1e-4 * sqrt(8/2)`), `100`-step linear warmup + `poly(0.9)` decay, `mix_order_reduction=False`.
- **Non-Collapsing Region Segmentation Loss + Step-200 Fail-Fast Gate**:
  - For each foreground channel $c$: compute per-sample `SoftDice` strictly over batch samples that contain positive ground truth for channel $c$ (`dice_pos`), plus balanced `0.25 * BCEWithLogits(pos_weight=12.0)` over all voxels in the batch:
    `loss_c = (1.0 - dice_pos_mean) + 0.25 * bce_pos_weighted`
  - **Step-200 Hard Gate**: Track running thresholded `(logits > 0)` foreground Dice on positive training patches across Steps `151..200`; **assert `running_pos_dice > 0.15` at Step 200** (abort immediately if violated so zero GPU minutes are wasted on collapse!).
- **Dataset 1 — `MSD Task06_Lung v2` (`Lung_v2_{S0,S2a,E2}.json`)**:
  - `N=63` (`50` train / `13` held-out val, seed 17), resampled to **`[1.25, 1.25, 1.25] mm` RAS+**, `HU clip [-1000, 1000] / 1000`, `160³` patches, **`50%` forced-foreground crops** (`4,000 / 8,000` positive tumor crops). Native-grid full-volume evaluation (`Dice`, `2mm NSD`, wall-clock latency; for `E2`, evaluate `fixed_L16`, `fixed_L12`, and `routed` after lightweight 2-epoch train-split sliding-window gate fit!).
- **Dataset 2 — `MSD Task08_HepaticVessel` (`Hepatic_{S0,S2a,E2}.json`)**:
  - `N=303` (`242` train / `61` held-out val, seed 17), resampled to **`[1.5, 1.5, 2.5] mm` RAS+** (matching native `[0.70, 0.70, 5.0] mm` anisotropic liver CT geometry → `~4` windows/case!), `HU clip [-200, 300] -> [-1, 1]` (abdominal soft-tissue CT window or `[-1000, 1000]/1000` consistent with COLIPRI: use **`clip [-1000, 1000] / 1000`** so input distribution matches `COLIPRI-CRM` pretraining 100%!), **2 nested channels `[Vessel+Tumor (label>=1), Tumor (label==2)]`**, **`50%` forced-foreground crops** (25% forced on `Tumor == 2`, 25% forced on `Vessel == 1`). Native-grid `61`-case full-volume evaluation (`Vessel+Tumor`, `Tumor`, `Mean FG Dice` & `NSD`).

---

## 3. Track 3 (`Wave 3`) — Seed-17 `150-Epoch` (`75,000`-Crop = `18,750` `B=4` Steps) Cyst-Awakening Convergence Check

1. **`wave3_eval_frozen150` (`~8 min`)**: Evaluate existing frozen `150ep` official `baseline-s17` (`/home/root123/ddw/primus-baseline/experiments/train-stats/baseline-s17/nnUNet_results/Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres/fold_0/checkpoint_final.safetensors`) and historical `150ep H1 Tail-Loop` (`/data2/primus-baseline/loop/baseline-s17/nnUNet_results/Dataset220_KiTS2023/COLIPRILoopTrainer__COLIPRIPlans__3d_fullres/fold_0/checkpoint_final.safetensors`) under our exact `fast_1view` 98-case evaluator (`Wave3/Frozen_S0_150ep_eval.json`, `Wave3/Frozen_H1_150ep_eval.json`).
2. **`wave3_e2_v2_150ep` (`18,750` `B=4` steps = `75,000` crops, `warmup=1,875`, `lr_peak=1.4142e-4`, `poly(0.9)`, `33%` forced fg, online BF16 frozen CRM teacher `0.1·A` [reusing read-only cache for steps `1..3,750`!])**:
   - Save & run fast 98-case `fast_1view` evaluation at **mid-run `Step 9,375` (`75ep`, `Wave3/E2_V2_75ep_eval.json`)** AND **final `Step 18,750` (`150ep`, `Wave3/E2_V2_150ep_eval.json`)** (tracking `Mean FG`, `Tumor`, `≤4cm Small Tumor`, `Cyst+ Dice`, and `case_00417 tumor_to_cyst_fraction`!).
3. **`wave3_s2a_150ep` (`18,750` `B=4` steps = `75,000` crops, `S2a + 0.1·A`)**:
   - Run automatically in parallel on **GPU 0** if `GPU 0` becomes idle (`used_mib < 2000`, `util == 0%`), or sequentially on **GPU 1** right after `wave3_e2_v2_150ep` (`Wave3/S2a_0.1A_150ep_eval.json`).

---

## 4. Mandatory Pre-GPU Unit Tests (`unit_tests_iter2.py`, CPU / Tiny Tensor, `< 2 min`)
Before launching the detached queue (`screen -dmS stage3_iter2`), run and pass:
1. `PreCodaGateV2` forward/backward shape, `LayerNorm` presence, 1-token synthetic spike sensitivity (`amax`/`topk(8)` responds while `backbone` grads remain `None`!).
2. Non-collapsing `Task06/Task08` loss gradient check at $\pi = 1.6\times 10^{-4}$ sparse positive ratio (verify Step-1..20 toy synthetic optimization increases positive-voxel logit $> +1.0$ and background logit $< -2.0$, and verify Step-200 fail-fast gate raises on all-zero dummy logits!).
3. `select_thresholds` check verifying `tau_bg` is NOT artificially capped at `0.15` when `bound(fg, 995) = 0.38`.
4. `mix_order_reduction=False` active across all `torch.compile` paths + zero `/` root-disk writes check.
