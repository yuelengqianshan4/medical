# Stage-3 Post-Reaudit Decisive Execution Spec (`stage3_reaudit`)

> **Authority & Contract**: Grounded in the 3-round cross-model adversarial re-audit ([notes/IDEA_REAUDIT.md](IDEA_REAUDIT.md), [outputs/debate/R3_OPPONENT_FINAL_VERDICT.md](../outputs/debate/R3_OPPONENT_FINAL_VERDICT.md)) and full overnight autonomous execution mode (`AUTO_PROCEED = true`).
> **Hard Safety Red Lines**:
> 1. **Server**: `A6000s` ONLY. Never modify original baseline files or `.conda/envs/primus`. Put all new scripts in `/home/root123/ddw/primus-baseline/experiments/loop-v2/stage3_reaudit/` and sync code mirror + lightweight `.json` outputs back to local `outputs/engineer/stage3-reaudit/`. Write engineer status report ONLY to `.aris/workbench/outputs/engineer/STAGE3_REAUDIT_EXECUTION.md`.
> 2. **Zero Big Writes to `/`** (`~48 GB` free): Redirect `HF_HOME`, `TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, checkpoints, and streamed caches strictly to `/data2/primus-baseline/loop-v2/stage3-reaudit/` (`/data2` has `1.3 TB` free).
> 3. **GPU Admission & Timing Exclusivity Rule**:
>    - Never touch GPU 0 while `used_mib > 25000`. Run compute jobs on GPU 1 (`used_mib <= 25000`, currently `~9,952 MiB` used, `~88 GiB` free; `1` worker per GPU).
>    - **Non-negotiable Timing Honesty (`R3_OPPONENT_FINAL_VERDICT.md` §1.3)**: During any 98-case benchmark, continuously sample `nvidia-smi --query-compute-apps` before, during, and after the run. If ANY external compute PID (`other_compute_pids != []`) exists on that physical GPU, set `"exclusive_hardware": false` and `"speed_gate_status": "NOT_CERTIFIED_NON_EXCLUSIVE"` (certify ONLY Dice accuracy, routing counts, and 0-uncovered-voxel safety on shared hardware!). Add a lightweight watcher at the end of the queue to run a **pure timing-only pass** (`PAUSE_IO` set, `0` new compiled graphs, `other_compute_pids == []` throughout) as soon as EITHER GPU 0 or GPU 1 becomes 100% empty (`used_mib < 2000` and `other_compute_pids == []`).
> 4. **Pre-GPU Verification**: All unit tests (`unit_tests_reaudit.py`, CPU-only with `CUDA_VISIBLE_DEVICES=""`) and 64-volume `Official_CRM` `CT-RATE` sanity gate MUST pass before launching full runs. Always wrap compiled looped stages with `mix_order_reduction(s)=False`.

---

## Step 1 Update: `Wave3/S2a_0.1A_150ep_eval.json` Already Landed & Verified!
- `S2a_0.1A_150ep` (`18,750` steps, stream `0da8c29a…`) completed at `19:12 UTC`:
  - `Mean FG = 84.9066%`, `Mean NSD = 76.1381%`, `Kidney+Mass = 96.5710%`, `Masses = 80.5304%`, `Tumor = 77.6186%`, `≤4cm Small Tumor (n=60) = 73.6555%`, `Cyst+ Cyst (n=50) = 39.9084%`, `Cyst+ Tumor = 71.8996%`, zero-overlap `5/98`, `<10%` Tumor `6/98`, `case_00417` `T→C = 63,568 / 69,056 = 92.05%` (`Tumor Dice = 3.70%`).
  - Paired 98-case bootstrap (`E2_V2_150ep − S2a_0.1A_150ep`, `B=10,000`): **`ΔMean FG = +3.0439 pp` (`[+1.0611, +5.2947]`, `78W/20L`, $p=5.85\times 10^{-8}$)**, **`ΔTumor = +4.0175 pp` (`[+0.6911, +7.6736]`, `70W/1T/27L`, $p=9.06\times 10^{-6}$)**, **`ΔSmallTumor = +6.2766 pp` ($p=9.83\times 10^{-5}$)**.
- Proceed immediately to **Parallel CPU Track + GPU 1 Step 2 → Step 3 → Step 4A → Step 4B** (`≤ 430 min` target, `480 min` hard cap).

---

## Parallel CPU Track (`0 GPU` During Step 2 & Step 3): `CT-RATE` Official Validation Streaming & Preprocessing (`ctrate_prepare.py`)

1. **Verified Public Non-Gated `hf-mirror.com` Sources (`ibrahimhamamci/CT-RATE` is `GatedRepo` 403 without token; use these verified `gated=False` public mirrors)**:
   - **Already Staged Metadata on `A6000s`** (`/data2/primus-baseline/loop-v2/ct_rate_val/radgenome_meta/`):
     - `ct_rate_test_data.csv` (`1,564` unique validation acquisitions across `1,304` patients: `VolumeName`, `Findings_EN`, `Impressions_EN`, and all **18** official binary abnormality columns).
     - `preprocess_ctrate_valid.py` (exact script used by `RadGenome/RadGenome-ChestCT` to produce `dataset/valid_preprocessed/`).
     - `valid_1_a_1.nii.gz` (already downloaded & verified: shape `(350, 350, 62)`, true physical HU `[-1024, +3071]`).
   - **Public Volume URL Pattern (`User-Agent: Mozilla/5.0` required!)**:
     - For `VolumeName = valid_<p>_<s>_<r>.nii.gz` (e.g. `valid_1_a_1.nii.gz`):
       `https://hf-mirror.com/datasets/RadGenome/RadGenome-ChestCT/resolve/main/dataset/valid_preprocessed/valid_<p>/valid_<p><s>/<VolumeName>`
2. **CRITICAL GEOMETRY CORRECTION FROM `preprocess_ctrate_valid.py` (DO NOT USE NAIVE `np.eye(4)`!)**:
   - `RadGenome`'s `preprocess_ctrate_valid.py` oriented raw CT-RATE to MONAI `"LPS"`, scaled to true physical HU (`slope * img + intercept`), cropped foreground, resampled to **`(1.0 mm, 1.0 mm, 3.0 mm)`** along `(L, P, S)`, and saved with `affine = np.eye(4)`!
   - Therefore, loading `arr = nib.load(path).get_fdata(dtype=np.float32)` gives `(L, P, S)` at physical spacing `(1.0, 1.0, 3.0) mm`. Converting to `COLIPRI`'s official `config.yaml` (`orientation: RAS, spacing: 2, input_size: 192, padding_mode: minimum`, verified in `/data2/primus-baseline/loop-v2/colipri_official_assets/wheel_src/colipri/`):
     1) Convert `LPS → RAS+` by constructing a true `RAS+` NIfTI with `ras_arr = np.ascontiguousarray(arr[::-1, ::-1, :])` and `ras_affine = np.diag([1.0, 1.0, 3.0, 1.0])` (OR equivalently attach `lps_affine = np.diag([-1.0, -1.0, 3.0, 1.0])` and call `nib.as_closest_canonical()` — verify both yield identical arrays!).
     2) Linearly resample from `(1.0, 1.0, 3.0) mm` to `(2.0, 2.0, 2.0) mm` (`antialias=False, order=1, cval=-1000.0`, matching TorchIO `Resample` in `transfer_data.py:61-68`).
     3) `np.clip(image, -1000.0, 1000.0, out=image); image /= 1000.0`.
     4) Center `CropOrPad` to `(192, 192, 192)` using **`pad_val = float(image.min())`** (`padding_mode: minimum` in `colipri/configs/config.yaml`!).
     5) Save compact `float16` `[192, 192, 192]` (`14.16 MB/vol`, `1,564` vols = `22.1 GB` total) under `/data2/primus-baseline/loop-v2/stage3-reaudit/ctrate_192_fp16/` and **immediately `unlink()` the raw `.nii.gz`** so `/data2` peak usage stays `< 24 GB`! Respect `/data2/primus-baseline/loop-v2/locks/PAUSE_IO` whenever an exclusive GPU wall-clock timing pass runs.
3. **MANDATORY 64-VOLUME `Official_CRM` SANITY GATE BEFORE FULL 1,564-VOLUME STREAM**:
   - Before streaming all `1,564` files, convert a stratified `64`-volume subset and score `Official COLIPRI-CRM` (`145.29M`) on GPU 1 (`< 30 s`) checking `(R, A, S)` vs `(S, A, R)` transpose & official prompts:
     - **Official `COLIPRI` Short Prompts (`arXiv:2510.15042` §0.A.4 & §0.C.3 verbatim!)**:
       - Negative (`idx 0`): `f"no {abnormality.lower()} present"`
       - Positive (`idx 1`): `f"{abnormality.lower()} present"`
       - Probability (`colipri.Model.classify` verbatim): `logits = img_emb @ txt_pair_emb.T; probs = (logits / softmax_temperature).softmax(dim=-1)[:, 1]` (also record secondary `"{Abnormality}."` / `"No {abnormality}."` column for prompt-invariance transparency).
     - **Unicode-Safe BERT WordPiece (`transfer_text.py` fix)**: Replace `assert sentence.isascii()` with standard BERT `do_lower_case=True` Unicode normalization (`unicodedata.normalize("NFKD", text.lower())`, stripping category `"Mn"` accents, splitting on punctuation/symbols/whitespace) so real `CT-RATE` `Findings_EN` reports never crash on Unicode characters! Keep `max_length=512, padding="max_length"` and `AttentionPool1D` (`query = x.mean(1, keepdim=True)` without padding mask, matching `colipri/pooling.py` bit-for-bit!).
     - Assert 64-volume `Official_CRM` 16-class Macro AUROC **`≥ 0.73`** before streaming the remaining `1,500` volumes!
4. **Non-Chest / Head-CT Exclusion & 3 Locked `CT-RATE` Manifests**:
   - Record per-volume physical FOV (`shape_mm = (nx*1.0, ny*1.0, nz*3.0)`) and lung-air fraction (`frac(HU ∈ [-980, -650])`). Check if any public repo hosts `no_chest_valid.txt`; also flag clear non-chest head/neck scans (`lung_air_fraction < 0.03` and `in_plane_mm < 260`), saving both the **unfiltered `1,564` / `1,503`-dedup** cohort AND the **chest-filtered (`~1,551` I2T / `~1,493` T2I `Findings_EN`-deduplicated)** cohort manifests with SHA256 hashes!
   - Note from `arXiv:2510.15042` §0.C.4: Retrieval uses **`Findings_EN` ONLY** (omitting `Impressions_EN`). Table 2 (**16-class**) excludes `"Medical material"` and `"Lymphadenopathy"`; Table 0.D.1 evaluates all **18 classes**.

---

## GPU 1 Step 2 (`≤ 110 min` nominal / `≤ 120 min` R3-authorized under shared-GPU contention): Frozen `150ep` (`9f520858…`) Dynamic-Voronoi Gate, Order-Stat Forensics, & Non-Looped `S0@L6` Ablation (`0` Backbone Retraining)

1. **Padded-Coordinate Dynamic-Midpoint Voronoi Partition + $M(x)=1$ Outer-Shell Protection (`voronoi_150ep.py` + `unit_tests_reaudit.py`)**:
   - Use `revert[d].indices(P_d)` in the **padded CT tensor coordinate system** (`gate_fit_iter2.py:79` / `bench_clean.py:245`) as `(valid_lo, valid_hi)` for `voronoi_axis_partition(starts, valid_lo, valid_hi, width=160)` (do NOT silently drop/reorder window indices — map each 3D window `(sx, sy, sz)` deterministically to its 3D Voronoi box `[lox:hix, loy:hiy, loz:hiz]`).
   - **$M(x)=1$ Outer-Shell Protection**: Compute the exact 3D physical coverage multiplicity map $M(x, y, z) = \sum_{w} \mathbb{I}[(x,y,z) \in \text{Win}_w]$ over the valid `revert` region. Any window $w$ whose footprint intersects `{valid} \cap \{M == 1\}$ (`has_unique_valid_footprint == True`) MUST NOT be skipped by `Tier-0` (force `tier >= 1`, conservative zero-leakage rule per `R3_OPPONENT_FINAL_VERDICT.md` §1.1!).
   - **Mandatory Pre-GPU Unit Tests (`unit_tests_reaudit.py`)**:
     - Test `N=240, starts=[0,80], x=16` (`[(0,120),(120,240)]`, `owner(16)=0`, `M(16)=1` protected!);
     - Test `case_00435` `N=245, starts=[0,42,85]` (`[(0,101),(101,144),(144,245)]`);
     - Test `N < 160` padded axis (`P=160, valid=[24,136), start=[0]`, checking `x=120` has owner `0`);
     - Test integer midpoint tie (`starts=[0,81], N=241`);
     - Test ALL `64 + 32 + 98 = 194` real KiTS23 patient padded grids: assert `zero_owner == 0`, `multi_owner == 0`, `out_of_window_owner == 0`, and corner/edge/face single-voxel tumor oracle `uncovered_voxels == 0`!
2. **Cold-Start `150ep` Gate Fit & Order-Statistic Export (`gate_fit_150ep.py`)**:
   - Build cold-start `64`-train / `32`-cal window caches strictly keyed by `Wave3/E2_V2_150ep.pt` (`sha256: 9f520858…`) AND `Frozen_S0_150ep` (`sha256: e0afe297…`, extracting `blocks[5]` output `h6` for non-looped `S0@L6` background skip!).
   - Fit `PreCodaGateV2` (`58,371` params) for `E2_V2_150ep` using **`hard12 = (gap12 > median(gap12[voronoi_fg]))`** where `gap12 = loss_L12 - loss_L16` (also fit a `gap8` control head on the same cached `h6` features to isolate `gap8 vs gap12`), and fit the identical `PreCodaGateV2` (`fg/mass` heads) on `Frozen_S0_150ep@L6`.
   - Export **`calibration_order_statistics.json`**: on the **exact same `E2_V2_150ep` gate scores** over the 32 calibration cases (`2,868` windows), report `Whole-Window`, `Old-Core`, and `Dynamic-Voronoi (+ M=1 Outer-Shell Protection)` thresholds, empty-window skip recall, and the raw lowest-15 `fg` & lowest-10 `masses` windows (`case_id`, `coord_start`, `p_non_bg`, ties, whole-window vs Voronoi positive voxel counts).
   - Assert **all 186 non-gate tensors match `9f520858…` SHA256 bit-for-bit**, and all-`L16` routed prediction equals `Fixed_L16` (`max_abs_diff == 0`).
3. **Locked 98-Case (`9,949`-Window) Same-Checkpoint Evaluation (`bench_150ep.py`)**:
   - Evaluate in one locked interleaved pass (zero threshold peeking on the 98 val cases!):
     1. `Frozen_S0_150ep Fixed_L16` (`145.29M`)
     2. **`Frozen_S0_150ep@L6 + Gate Skip-Only`** *(non-looped background skip ablation)*
     3. `E2_V2_150ep Fixed_L16` / `Fixed_L12` / `Fixed_L8`
     4. `E2_V2_150ep Skip-Only (Dynamic-Voronoi + M=1 Protect → L16)`
     5. `E2_V2_150ep Depth-Only (No Skip → L12 / L16)`
     6. **`E2_V2_150ep Three-Tier Dynamic-Voronoi [Skip@h6, L12, L16]`** *(primary)*
     7. **`E2_V2_150ep Equal-Budget Random [Skip@h6, L12, L16]`** *(reusing exact per-case skipped windows & `(n_L12, n_L16)` counts with `np.random.default_rng([17, case_idx])`)*
     8. `E2_V2_150ep Whole-Window-Calibrated Three-Tier [Skip@h6, L12, L16]` *(same gate scores, isolating calibration change)*
   - Also dump `case_00417_per_exit_forensics.json` (`L8`, `L12`, `L16` per-channel mean/quantile logits inside GT Tumor vs GT Cyst on `9f520858…`).
   - Output `Wave3_150ep_SameCkpt_Bench.json` with all 4 safety audits (**both preprocessed-grid and native-grid `gt_tumor_voxels_uncovered`**, Gaussian weight retention ratio overall & worst tumor CC, zero-overlap `≤3/98`, `<10%` `≤4/98`), `B=10,000` paired bootstrap CIs vs `E2 Fixed_L16` (`ΔFG ≤ 0.50 pp`, `ΔTumor ≤ 0.75 pp`), vs `Equal-Budget Random` (`ΔTumor ≥ +0.40 pp`, CI `> 0`), and hardware exclusivity status (`other_compute_pids`).

---

## GPU 1 Step 3 (`≤ 90 min` nominal / `≤ 120 min` R3-authorized under shared-GPU contention): Matched Zero-Leakage Physical-HU `S2a_v3_aligned` vs `Stage-I v3` (`stage1_v3_pair.py`)

1. **Raw Physical-HU Verification & Zero-Leakage 3-Organ Training Stream**:
   - Use ONLY training-fold NIfTIs: `KiTS23` Fold-0 train (`391`) + `Task08_Hepatic` train (`242`) + `Task06_Lung` train (`50`) = `683` training patients.
   - **Hard Assertions Before Step 0**:
     - Patient ID and NIfTI SHA256 intersection with `KiTS23 val (98)`, `Hepatic val (61)`, `Task06 val (13)`, and `CT-RATE valid (1,304)` MUST equal **`0`**.
     - **ZERO mask / `fg.npy` / lesion coordinate reads** anywhere in `stage1_v3_pair.py`.
     - Read raw `.nii.gz` via `nib.as_closest_canonical(nib.load(p)).get_fdata(dtype=np.float32)` (NEVER use Z-score caches!), log air/soft-tissue HU percentiles per source dataset (`air/min ≤ -950 HU` on uncropped scans, soft-tissue median reasonable), resample to `2.0 mm` `RAS+`, apply `clip(HU, -1000, 1000) / 1000.0`, and pre-lock a deterministic `16,000`-crop stream (`1,000` updates × `B=16`, `160³` patches sampled uniformly from candidate centers with `val > -0.9` [`HU > -900`] + 3D random flips).
   - Export `patient_manifest_sha256`, `input_crop_stream_sha256`, `teacher_targets_sha256`, and full `named_parameters()` JSON tables for both arms!
2. **Matched Architecture & Loss Pair (`1,000` steps, `global_batch=16` [`micro=4, accum=4`], `AdamW(lr=1e-4, betas=(0.9,0.98), wd=0.05, clip=1.0)`)**:
   - Let $\ell(z, a, p) = (1 - \cos(z, z_T)) + (1 - \cos(a, a_T)) + (1 - \cos(p, p_T))$, where $(a, p) = \text{SemanticHead}(z)$ (`a` = `pooler(projector(z))`, `p` = `projector(z).mean(1)`).
   - **Arm 3A: `S2a_v3_aligned`** (`8` native `EvaBlock`s `[0,1,3,6,9,11,14,15]`, encoder `72,265,248` / total w/ decoder `73,470,843`):
     $$\mathcal{L}_{\text{S2a-v3}} = \ell(z_8, a_8, p_8) + 0.2\,\text{MSE}\big(\text{LN}(h_6), \text{LN}(h_{14,T})\big)$$
   - **Arm 3B: `Stage-I v3`** (`Prelude[0,1]` + `Core[3,6,9,11]^3` w/ 12 `LogicalNorms` + `Coda[14,15]` converted to `GeneratorBlock`s w/ **3-exit `Coda+Final LogicalNorms` = `25,920` params [`+17,280` net]**, total w/ decoder `73,515,771` / w/ gate `73,574,142`):
     $$\mathcal{L}_{\text{StageI-v3}} = \frac{0.20\,\ell_8 + 0.30\,\ell_{12} + 1.00\,\ell_{16}}{1.50} + 0.2\,\text{MSE}\big(\text{LN}(h_{14}), \text{LN}(h_{14,T})\big)$$
   - Log per-25-step loss (`l8, l12, l16`), `cos_attn`, `cos_proj`, wall-clock seconds, and actual training FLOPs. Run 1-min held-out `Task06 val26` internal degradation warning check (`all112` 86 train crops strictly excluded!).

---

## GPU 1 Step 4A (`≤ 50 min`, MANDATORY CORE): `CT-RATE` Official Flagship Zero-Shot Abnormality Classification & Bidirectional Report↔3D CT Retrieval (`ctrate_eval.py`)

- Evaluate ALL **10 primary model-exit rows** (+ 1 segmentation-finetuned forgetting sentinel `E2_V2_150ep_L16` = 11 rows total) on the pre-cached `2mm RAS+ [-1,1] 192³` (`24³` dynamic 3D RoPE) `CT-RATE` validation tensors:
  1. `Official_CRM (L16, 145.29M)` — **Baseline Reproduction Gate**: check against `arXiv:2510.15042` Table 2 **16-class** short-prompt Macro AUROC (`79.81% ± 1.50 pp`), Table 0.D.1 **18-class** (`78.53% ± 1.50 pp`), and Table 0.D.5 **Report→CT `R@10` (`46.01% ± 2.00 pp`) / CT→Report `R@10` (`40.10% ± 2.00 pp`)**!
  2. `Pruned_S2 (L8)`
  3. `StageI_S2a_v2 (L8)` *(historical KiTS Z-score)*
  4. `StageI_v2_Clean (L8, L12, L16)` *(historical KiTS Z-score)*
  5. **`S2a_v3_aligned (L8)`** *(matched physical-HU shallow control)*
  6. **`StageI_v3 (L8, L12, L16)`** *(our `Loop-Once` foundation)*
  7. `SegTuned_E2_V2_150ep (L16)` *(forgetting audit sentinel)*
- Save **`CTRATE_OFFICIAL_BENCHMARK.json`** containing:
  - **Zero-Shot Classification**: 16-class (Table 2) & 18-class (Table 0.D.1) Macro AUROC, Macro AUPRC, per-abnormality AUROC/AUPRC, primary official short prompts (`"{abnormality} present"` / `"no {abnormality} present"`) + secondary period prompts, and `B=1,000` patient-cluster paired bootstrap 95% CIs (`StageI_v3_L16 − S2a_v3_aligned` [pass gate: `≥ -1.00 pp`] and `StageI_v3_L16 − Official_CRM` [pass gate: `≥ -2.50 pp`], plus exit monotonicity `L16 ≥ L12 > L8`).
  - **Bidirectional Report↔3D CT Retrieval (`Findings_EN`)**: Report→CT (`Findings_EN`-deduplicated cohort) and CT→Report `R@1, R@5, R@10, Median Rank, Mean Rank` + paired bootstrap 95% CIs (pass gate: `ΔR@10 ≥ -3.00 pp`).
  - **Linear Probing**: Record official `train_fixed → valid_fixed` 18-class LP explicitly as `"status": "UNMEASURED_TRAIN_SPLIT_NOT_STAGED"`; separately compute and clearly label `"exploratory_valid_patient_stratified_5fold_cv_lp"` (`16-class` & `18-class` Macro AUROC/AUPRC, strict patient-disjoint 5-fold nested `C ∈ {0.01, 0.1, 1.0, 10.0}` CV).

---

## GPU 1 Step 4B (`≤ 85 min`, If Cumulative Clock `< 360 min` Start): `case_00417` Single-Variable Split-Head Continuation (`split_head_150ep_diag.py`)

- Starting from the **exact same `Wave3/E2_V2_150ep.pt` (`9f520858…`)**, run two matched `1,000`-step continuations (`B=4`, identical KiTS23 crop stream, `lr=2e-5` cosine → `2e-6`, fresh AdamW state on both arms):
  - **Arm 4B-1 (`Shared-Head Continuation`, `73,556,862` params)**: unchanged shared `up_projection.decode.2`.
  - **Arm 4B-2 (`Cloned Split-Head Continuation`, `73,558,404` params = `+1,542`)**: clone `up_projection.decode.2.{weight,bias}` (`771` params) into 3 exit-specific `ConvTranspose3d(32, 3, 2, 2)` heads for `L8, L12, L16`; **hard-assert at Step 0 `max_abs_diff == 0.0` across all 3 exits**, then train on the identical `1,000`-step stream + `1.0·L16 + 0.25·L12 + 0.20·L8 + 0.1·anchor16` loss.
- Evaluate both arms on all 98 KiTS23 cases (`fast_1view`) and report `Mean FG`, `Tumor`, `case_00417` `Tumor→Cyst` fraction, pooled 98-case `Tumor→Cyst`, and all sentinel cases (`00180, 00417, 00424, 00463, 00484, 00563`) into `SplitHead_150ep_Diagnostic.json`.

---

## Round-2 Finalization Addendum (`GPU 1` Now 100% Empty `14 MiB / 0% util`, `≤ 55 min` Total)

> **Context & Preservation Rule**: Preserve ALL Round-1 artifacts (`Wave3_150ep_SameCkpt_Bench.json`, `exclusive_timing.json`, `CTRATE_PARTIAL_MISSING_ALIGNED_PAIR.json`, `SplitHead_150ep_Diagnostic.json`, `incomplete_result_audit.json`) intact for full audit transparency. GPU 1 is currently 100% idle (`14 MiB`, `0%` util, `other_compute_pids == []`). Execute the two remaining items sequentially on GPU 1 (`One-Shot`, `≤ 55 min` combined hard cap):

### Part R2-A (`≤ 25 min` on idle GPU 1): Resume Step 3 (`Steps 801..1,000`) from Verified `restart.pt` & Complete All 11 Rows of `CTRATE_OFFICIAL_BENCHMARK.json`
1. **Finish Step 3 (`Steps 801..1,000`)**:
   - Resume paired training directly from `/data2/primus-baseline/loop-v2/stage3-reaudit/stage1_v3/restart.pt` (`sha256: dd4ad56d4340...`, verified at `Step 800/1,000`, `12,800/16,000` crops) with active training budget authorized to **`7,200 s` (`120 min`)** per `R3_OPPONENT_FINAL_VERDICT.md` §C.3 (use a thin wrapper setting `stage1_v3_pair.BUDGET_SECONDS = 7200` without editing `stage1_v3_pair.py` so `protocol_cpu.json` source hashes remain bit-exact; record the wall-clock resumption pause transparently in a separate `stage1_v3/resumption_receipt.json` and ensure `stage1_v3_verify.py` verifies `training_wall_seconds <= 7200`, all `40` 25-step intervals `25..1000`, matched `input_payload_sha256` & `teacher_targets_sha256`, and `S2a_v3_aligned.safetensors` / `StageI_v3.safetensors`).
2. **Run Full 11-Row `ctrate_eval.py` (`CTRATE_OFFICIAL_BENCHMARK.json`)**:
   - Reuse the already-complete `1,564`-volume `ctrate_192_fp16/` cache (`ctrate_manifest.json`) and the 7 existing `ctrate_features/*.npz` archives; extract features for `S2a_v3_aligned (L8)` and `StageI_v3 (L8, L12, L16)` and write the complete 11-row **`CTRATE_OFFICIAL_BENCHMARK.json`** (all classification metrics, all retrieval galleries, 5-fold patient-CV LP, and `B=1,000` paired patient-cluster bootstrap CIs).

### Part R2-B (`≤ 30 min` on 100% Exclusive GPU 1, `other_compute_pids == []`): Self-Contained Post-Saturation `L8/L12` Diagnostic Benchmark (`Wave3_150ep_L8L12_Exclusive_Bench.json`)
- **Motivation from Step 2 Diagnosis**: In `Wave3_150ep_SameCkpt_Bench.json`, pre-registered `[Skip@h6, L12, L16]` passed accuracy (`-0.07 / -0.01 pp`) and dual-grid safety (`0/0` uncovered), but landed at `1.424×` GPU / `1.395×` E2E and `difficulty_ranking = false` *because `E2_Fixed_L12` (`87.92% FG / 81.77% Tumor`, `1.325×` GPU) already 100% saturates `E2_Fixed_L16` (`87.95% / 81.63%`) at `150ep` (`gap12` AUROC `0.544`), whereas `E2_Fixed_L8` (`86.86% / 80.39%`) runs at `1.952×` GPU / `1.863×` E2E and `gap8` has a real difficulty signal (`AUROC = 0.6784`)!* Moreover, running accuracy and speed in **one single exclusive-GPU pass** eliminates cross-run `S0` 66-voxel non-deterministic tie drift.
- **Strict Zero-Val-Peeking Protocol (`bench_150ep_l8l12.py`)**:
  - Keep `Wave3_150ep_SameCkpt_Bench.json` and `exclusive_timing.json` untouched!
  - Use the **exact same frozen `E2_V2_150ep.pt` (`9f520858…`)**, **`Frozen_S0_150ep` (`e0afe297…`)**, and **already-saved pre-val `gates_150ep_E2.pt` (`gap8` & `gap12`) + `calibration_order_statistics.json`** (**ZERO gate retraining and ZERO threshold retuning!**).
  - Assert **`other_compute_pids == []`** continuously on GPU 1 (`PAUSE_IO` set, full warmup so `new_compiled_graphs_during_timing == 0`) and evaluate 7 interleaved policies in **one self-contained pass** (scoring both native-grid clinical metrics/dual-grid safety AND exclusive GPU/E2E timing on the exact same predictions):
    1. `S0_Fixed_L16`
    2. `E2_Fixed_L16`
    3. `E2_Fixed_L12`
    4. `E2_Fixed_L8`
    5. **`E2_Two_Tier_Voronoi_L12`** (`[Skip@h6, L12]`: `gap12` Voronoi `tau_bg` + $M=1$ shell protection → all kept windows run `depth=12`)
    6. **`E2_Three_Tier_Voronoi_L8_L12`** (`[Skip@h6, L8, L12]`: `gap8` Voronoi `tau_bg` + $M=1$ shell protection + `gap8` `tau_deep` → tier-1 windows run `depth=8`, tier-2 windows run `depth=12`)
    7. **`E2_Equal_Budget_Random_L8_L12`** (reusing exact per-case skip mask & `(n_L8, n_L12)` counts of `E2_Three_Tier_Voronoi_L8_L12` with `default_rng([17, case_idx])`)
  - Save **`Wave3_150ep_L8L12_Exclusive_Bench.json`** (clearly labeled `"study_tier": "diagnosed_post_saturation_followup_zero_retrain"`, with `B=10,000` paired bootstrap CIs vs `E2_Fixed_L16`, `E2_Fixed_L12`, `E2_Equal_Budget_Random_L8_L12`, and `S0_Fixed_L16`, dual-grid uncovered tumor voxels, and exclusive speed ratios).

---

## Reporting & Completion
- Continuously sync all `.json` outputs and `.py` code mirrors to local `outputs/engineer/stage3-reaudit/`.
- Update `.aris/workbench/outputs/engineer/STAGE3_REAUDIT_EXECUTION.md` with the final Round-2 results and run:
  `/Users/moon/.local/share/uv/tools/superaris/bin/python -m superaris report /Users/moon/.gemini/antigravity/scratch/superaris-workspace --id stage3-reaudit-decisive --outcome completed --message "Completed Stage-3 post-reaudit decisive experiments including full 11-row CT-RATE and exclusive L8/L12 benchmark"`
