# P0-1 Spec: Equal-Budget Competitor Showdown (Decisive Publishability Gate)

## 1. Objective (Addressing Independent GPT-6.3-Max Audit Blocker #1)
Determine decisively — in **~2–4 GPU hours** on `A6000s` — whether **`CoM-Fold` (`H_6x2_clean`)** genuinely outperforms equal-budget post-hoc compression competitors **after identical 96-scan calibration and identical 500-step Stage-B2 report-free distillation**, or whether 500-step distillation erases the initialization advantage.

## 2. Strict Shared Protocol (100% Matched to `H_6x2_clean`)
Every competitor arm MUST use the exact same zero-overlap artifacts already staged on `A6000s`:
- **Base Teacher**: `Official_CRM` (`144,085,536` encoder params, `sha256` identical to `stage_b_protocol.json`).
- **Calibration Set**: Exact same `96` unlabeled scans (`stage_a_clean_folding_audit.json`).
- **Stage-B1 Teacher Cache**: Exact same `2,000` unlabeled teacher-cached views (`target_sha: c6f5aebc9845db4fe5a13eef7fe3636d62e94d4bf00bcf78fbecf50a17f8f456`), exact same `24` holdout volumes (`stage_b_protocol.json`).
- **Stage-B2 Alignment**: Exact same `500` steps (`aligncom.py`, seed `17`, same batch size, optimizer, LR, 40-step warmup, 10%-floor cosine, Step-101 40-step core ramp, dual-teacher-view tangent loss, health check every 25 steps on fixed `192` pool mean, primary endpoint = `step500`).
- **Zero Reports & Zero Overlap**: Zero text reports used during Stage-A or Stage-B2; zero overlap with `CT-RATE` (`1,564` vols), `NoduleMNIST3D`, `Lung`, `Hepatic`, `KiTS23` test splits.

## 3. Competitor Arms (4 New Arms + 2 Existing Clean Anchors)

| Arm ID | Architecture | Target Encoder Params | Stage-A Initialization | What It Isolates |
|---|---|---:|---|---|
| **`Official_CRM`** (ref) | `16` blocks (non-looped) | `144,085,536` | Official pretrained weights | Full-parameter upper bound |
| **`H_6x2_clean`** (ref) | `2 + 6×2 + 2` looped | `96,670,080` (`-32.91%`) | Existing clean `CoM-Fold` (heteroscedastic $H_1, H_2$ Anderson–Duffin + odd/even rank-$2r$ split) | Our proposed method |
| **`RRT_SVD_6x2_clean`** (NEW #1) | `2 + 6×2 + 2` looped | **`96,670,080`** (bit-exact!) | **ICLR 2025 RRT-style**: unweighted block mean $C = \frac{1}{2}(W_1 + W_2)$; per-visit residual $\Delta_k = W_k - C$ initialized by standard unweighted truncated rank-$r$ SVD (`ranks=[16,16,32,32,32,32,48]`, both visits use top-$r$ of $\Delta_k$, i.e. shared top-$r$ subspace, NO odd/even rank-$2r$ split, NO $H_1,H_2$ weighting) + same `Memory` + same 96-scan `REPAIR` | Core head-to-head vs. standard Relaxed Recursive Transformer |
| **`Iso_CoM_6x2_clean`** (NEW #2) | `2 + 6×2 + 2` looped | **`96,670,080`** (bit-exact!) | **Covariance-free CoM-Fold**: exact same `fold.py` decoupled odd/even rank-$2r$ spectral split, **EXCEPT $H_1 = H_2 = I$** (no empirical activation covariance / no Anderson–Duffin harmonic weighting) + same `Memory` + same 96-scan `REPAIR` | Isolates heteroscedastic covariance weighting (`H_6x2 − Iso_CoM`) vs. decoupled rank-$2r$ splitting (`Iso_CoM − RRT_SVD`) |
| **`SharedLarge_6x2_clean`** (NEW #3) | `2 + 6×2 + 2` looped | **`96,663,168`** (matched!) | Existing `SharedLarge` shared-factor Stage-A init (from `stage_a_clean_folding_audit.json`, where Step-0 dual-scale cos = `0.965719` vs `0.971576`) + same `Memory` + same 96-scan `REPAIR` | Tests whether Step-0 `SharedLarge` gap survives 500-step Stage-B2 |
| **`NonLoop_Pruned11_clean`** (NEW #4) | **`11` blocks (non-looped!)** | **`~100.1M`** (`≥ 96.67M`, conservative!) | Non-looped layer-pruned PrimusV1-M keeping `11` of `16` blocks (compare standard uniform `[0,1,2,3,5,7,9,11,13,14,15]` vs greedy/importance 11-block selection on the 96 calibration scans at Step 0, and take the **stronger** 11-block subset for Stage-B2 so the non-looped baseline gets the strongest fair chance!). Also log Step-0 cosine of `10`-block (`~91.3M`) for reference. All retained blocks trainable under the identical 500-step Stage-B2 optimizer/schedule (log exact schedule & param count). | Answers: "Why loop at all instead of simply pruning 5 blocks and distilling?" |

### Unit-Test & Pre-Flight Gates (Run on CPU BEFORE GPU Launch)
1. Verify `RRT_SVD_6x2_clean` and `Iso_CoM_6x2_clean` have **exact** `encoder == 96,670,080`, `adapter == 6,248,448`, `unique_storages == 501`, and `RRT_SVD` truly satisfies $C = \frac{1}{2}(W_1+W_2)$ and $B_1 A_1 = -\mathrm{SVD}_r(\frac{1}{2}(W_2-W_1))$, $B_2 A_2 = +\mathrm{SVD}_r(\frac{1}{2}(W_2-W_1))$ (max abs error `< 1e-5`).
2. Verify `Iso_CoM_6x2_clean` calls `fold.py` with exact $H_1 = H_2 = I$ and differs strictly from `RRT_SVD` (rank-$2r$ odd/even split) and from `H_6x2_clean` (no covariance weighting).
3. Verify `NonLoop_Pruned11_clean` has zero looped sharing, exact physical block count `11`, and exact parameter count `> 96,670,080`.
4. Verify Stage-A Step-0 dual-scale (`160³` & `192³`) teacher cosine on the 24 holdout scans BEFORE and AFTER 96-scan `REPAIR`, saved to `outputs/engineer/com-loop-p01/stage_a_p01_audit.json`.

## 4. Phase-A Evaluation (Fast Decisive Screening — STOP & Report Before Phase-B KiTS23)
Run ALL 4 new arms (plus verify exact match on cached `Official_CRM` and `H_6x2_clean`) on:
1. **`CT-RATE` (`1,564` RadGenome acquisitions / `1,304` patients / `1,505` unique findings)**:
   - Metrics: `ZS18`, `ZS16`, `Lung Nodule ZS AUROC`, `CT→Report R@10` (exact hits + %), `Report→CT R@10` (exact hits + %).
   - **`LP18` Convergence Fix (fixes audit blocker P0-3 simultaneously!)**: Compute BOTH:
     - `LP18_converged`: `L-BFGS-B` with `max_iter=2000` (verify converged count out of `105` folds×labels, targeting `105/105`!), run across **all 4 new arms + `Official_CRM` + `H_6x2_clean` + `H_4x3_clean` + `NoMem_StageB`** using cached/fresh features;
     - `LP18_legacy350`: exact original `max_iter=350` setting for backward comparison.
   - Paired `B=10,000` patient bootstrap 95% CIs for **every new arm vs `Official_CRM`** AND **`H_6x2_clean − each_competitor`**!
2. **`NoduleMNIST3D` 3-Seed (`{17, 29, 43}`, `n=310` test: `64` pos / `246` neg)**:
   - Run exact same `STAGE_D1_CLEAN_NODULE_BENCHMARK` recipe on all 4 new arms, saving per-seed test logits AND validation logits.
   - **Clinical Threshold Audit (fixes audit blocker P0-2 Nodule simultaneously!)**: Report for **all 4 new arms + recomputed from saved logits of `Official_S0`, `H_6x2_clean`, `H_4x3_clean`, `F_6x2_clean`, `NoMem_StageB`**:
     - `AUROC`, `AUPRC`,
     - Legacy `logit >= 0`: `ACC`, `BalACC`, `Sensitivity`, `Specificity`,
     - Validation-selected Youden-J threshold (if val logits available; otherwise clearly note & fit on val set for new runs): `ACC`, `Sensitivity`, `Specificity`,
     - Threshold-free clinical operating points: `Sensitivity @ 80% Specificity` and `Sensitivity @ 85% Specificity` (with paired `B=10,000` test-image bootstrap CIs).

## 5. Hardware Admission & Non-Interference Rules
- **NEVER touch `4090s`** (`GPU 3` is running `P0-2` `Lung` multi-seed Queue 3; `GPUs 0/1/2` are strictly forbidden).
- **NEVER interrupt `A6000s GPU 1`** (`KiTS23_H_6x2_clean_NoMem_150ep`, currently ~Ep 110/150, finishing in ~60 min) or **`3090 GPUs 0 & 1`** (`Hepatic` Ep 150 validating).
- **GPU Selection on `A6000s`**:
  1. Immediately inspect `nvidia-smi` on `A6000s`!
  2. If **`A6000s GPU 0`** is completely idle (`other_compute_pids == []`, `util < 5%`, `mem_used < 500 MiB`), launch `P0-1` on **exclusive `A6000s GPU 0`** right away (after CPU unit tests pass).
  3. Otherwise (if `GPU 0` is busy), pre-stage the launcher and auto-start on **`A6000s GPU 1`** the exact second `KiTS23_H_6x2_clean_NoMem_150ep` (`queue2.json`) finishes (exclusive admission gate: `other_compute_pids == []`).
- **Disk Safety**: Write all outputs/checkpoints under `/data2/primus-baseline/...` (`764 GiB` free), NEVER under `/` (`45 GiB`). Sync lightweight JSONs/logs to local `outputs/engineer/com-loop-p01/` (never sync weights!).

## 6. Deliverables & Stop Gate
- Local synced outputs under `outputs/engineer/com-loop-p01/`:
  - `unit_tests.json`
  - `stage_a_p01_audit.json`
  - `stage_b_p01_telemetry.json`
  - `P0_1_EQUAL_BUDGET_BENCHMARK.json` (complete `CT-RATE` + `LP18_converged` + `3-seed Nodule` + paired bootstrap CIs for `H_6x2_clean − competitor` and `arm − Official_CRM`)
- **STOP GATE after Phase A**: Report `P0_1_EQUAL_BUDGET_BENCHMARK.json` cleanly BEFORE launching `Phase B` (150ep `KiTS23` for the strongest competitor), so `main` + user can inspect the exact win/loss margins first.
