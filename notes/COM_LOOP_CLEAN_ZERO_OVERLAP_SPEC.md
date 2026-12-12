# Urgent Zero-Overlap Conversion & 3-Server Clean Execution Spec (`com_loop_clean`)

> **Triggered by ARIS Round-3 Nightmare Cross-Model Audit (`refine-logs/com_loop_round_3_codex_review.md`, `09:48 PST`)**:
> Direct manifest intersection caught a cross-stage split mismatch between `experiments/loop-v2/com_loop/folddata.py` (which read `stage1_v3/training_patient_manifest.json` from an older `seed=17` 80/20 split) and `experiments/loop-v2/com_loop_stagec/native_prepare.py` (which generated canonical `nnU-Net` `generate_crossval_split(..., seed=12345)` Fold-0 splits):
> - `Lung` Fold-0 val (`13` cases): `10/13` appeared in unlabeled `Stage-A/B` conversion (`8` in Stage-B train, `2` in Stage-A/B selection holdout).
> - `HepaticVessel` Fold-0 val (`61` cases): `45/61` appeared in unlabeled `Stage-A/B` conversion (`43` in Stage-B train, `2` in selection holdout).
> - `KiTS23` Fold-0 val (`98` cases): **`0/98`** overlap (`100%` disjoint).
> - `CT-RATE` (`1,564` vols / `1,304` patients) & `NoduleMNIST3D` (`310` test): **`0`** overlap (`100%` external cohorts).
> - **All `S0` runs (`Lung_S0_150ep = 73.890%`, `KiTS23_S0_150ep = 87.414%`, and in-flight `3090 GPU 0` `Hepatic_S0_150ep` at Ep 15+) load `model.safetensors` directly and have `0` conversion exposure — 100% VALID & REUSED WITHOUT RERUNNING!**

---

## 1. Phase 1 (`~28–32 min` on Exclusive `A6000s GPU 1`): Regenerate Universal Zero-Overlap `com_loop_clean` Checkpoints

1. **Archive & Free `A6000s GPU 1`**:
   - Gracefully stop the 30-min-old `KiTS23` run (`PID 1393963`) on `A6000s GPU 1` and archive its partial folder so `ALL 7` final paper endpoints share **one single universal zero-overlap checkpoint family (`H_6x2_clean.pt`, `F_6x2_clean.pt`, `H_4x3_clean.pt`)**!
   - Keep existing `/data2/primus-baseline/loop-v2/com_loop/` and `LUNG_150EP_NATIVE_BENCHMARK.json` archived/untouched as disclosed exploratory records; write all new artifacts to `/data2/primus-baseline/loop-v2/com_loop_clean/` and sync lightweight JSONs to `outputs/engineer/com-loop-clean/`.

2. **Canonical Zero-Overlap Split Contract (`split_disjointness_audit.json`)**:
   - Load the **exact** canonical Fold-0 `train` and `val` IDs from:
     - `prepare_KiTS23.json` (`391` train / `98` val)
     - `prepare_Hepatic.json` (`242` train / `61` val; deduplicate exact-SHA duplicate `hepaticvessel_287` if both copies are in train, or exclude any case whose raw SHA matches ANY `val` case!)
     - `prepare_Lung.json` (`50` train / `13` val)
   - Either:
     - **(Fastest, `0 s` preprocessing)**: Filter `stage1_v3` cached `.npy` volumes strictly to cases in `prepare_{KiTS23,Hepatic,Lung}.json['train']` AND whose raw/file SHA256 has `0` match against ANY `val` volume (`391` KiTS + `196` Hepatic + `40` Lung = `627` strictly Fold-0-train-only volumes; `24` train-internal selection holdout [`8` per organ], `96` Stage-A calibration [`32` per organ], `603` Stage-B active train patients, `2,000` views), **OR**
     - **(Full `682` Fold-0 train pool, `<60 s` CPU preprocessing)**: Add the remaining `45` Hepatic + `10` Lung Fold-0 train NIfTIs in the exact same `2mm / physical-HU [-1,1]` format so all `391 + 241 + 50 = 682` Fold-0 train patients participate.
   - **Mandatory Hard Assertions (`split_disjointness_audit.json`)**:
     - Assert `0` ID intersection AND `0` raw-file SHA256 intersection between `{Stage-A moments, Stage-A REPAIR, Stage-A/B selection holdout, Stage-B teacher bank, Stage-B train views}` and `prepare_Lung.json['val']` (`13`), `prepare_Hepatic.json['val']` (`61`), `prepare_KiTS23.json['val']` (`98`), `CT-RATE`, and `NoduleMNIST3D`!

3. **Run `Stage A` (`~80s`) → `Stage B1` (`~240s`) → `Stage B2` (`500` steps for `H_6x2_clean`, `F_6x2_clean`, `H_4x3_clean`, `~18 min`) → `Stage B3 CT-RATE` (`~4 min`)** on `A6000s GPU 1`:
   - Sync `split_disjointness_audit.json`, `stage_a_clean_folding_audit.json`, `stage_b_clean_telemetry.json`, and `CTRATE_COM_LOOP_CLEAN_BENCHMARK.json` to `outputs/engineer/com-loop-clean/`!

---

## 2. Phase 2 (`~10:30 PST` Fan-Out Across All 3 Servers — Every Existing Valid `S0` Run Preserved!)

Broadcast `H_6x2_clean.pt` & `H_4x3_clean.pt` across LAN (`<15s`) to `4090s` (`/data/ddw/medical_data/loop-v2/com_loop_clean/`) and `3090` (`/mnt/data4T-2/ddw/medical_data/loop-v2/com_loop_clean/`), with all code committed & pushed to GitHub `origin/main`:

1. **Server 3 (`3090 GPUs 0 & 1`) — Protect In-Flight `Hepatic_S0` on `GPU 0`, Launch Clean `Hepatic_H_6x2_clean` on `GPU 1`**:
   - **CRITICAL**: `Hepatic_S0` (`PID 923416` on `3090 GPU 0`) ALREADY passed `Hepatic_epoch15.json` (`0` barriers left!) and uses `model.safetensors` (`100%` clean!). **DO NOT STOP `PID 923416`!**
     - First pause/update the post-eval relocation watcher `PID 928171` so it will NOT move `/mnt/data4T/ddw/medical_data` while `PID 923416` is still training/validating!
     - Terminate ONLY `coordinator` `PID 923410` with `kill -9 923410` (avoiding `SIGTERM` handler `stop_jobs`!) and then stop ONLY contaminated `Hepatic_H_6x2` (`kill -TERM -923417`) on `GPU 1`, verifying `PID 923416` (`Hepatic_S0`) continues smoothly on `GPU 0`!
   - Once `H_6x2_clean.pt` arrives on `3090` (`/mnt/data4T-2/ddw/medical_data/loop-v2/com_loop_clean/H_6x2_clean.pt`), launch single-worker **`Hepatic_H_6x2_clean_150ep`** on **`3090 GPU 1`** writing outputs/checkpoints/tmp to roomy **`/mnt/data4T-2/ddw/medical_data/loop-v2/nnunet_stagec_clean/`** (symlinking `Dataset008_HepaticVessel`), verifying `step1` & `step20` `stream_sha256` (`31897708…` / `0a5dcc02…`) and `decoder_sha256` (`1bfd807b…`) match `Hepatic_S0`! When both `GPU 0` (`S0`) and `GPU 1` (`H_6x2_clean`) finish 8-view validation, compute paired 61-case `HEPATIC_150EP_CLEAN_NATIVE_BENCHMARK.json`!

2. **Server 1 (`A6000s GPU 1`, `96 GB` Blackwell) — Same-Platform Clean `Lung` (`H_6x2_clean` ‖ `H_6x2_clean_NoMem`) → Clean `KiTS23` (`H_6x2_clean` ‖ `H_4x3_clean`)**:
   - **Wave C1-Clean (`~4.7h`, `~10:30 → ~15:15 PST`)**: Run **`Lung_H_6x2_clean_150ep` ‖ `Lung_H_6x2_clean_NoMem_150ep`** concurrently on `A6000s GPU 1` (`seed=17`, matching `Lung_S0_150ep` stream `b8ea83da…` & decoder `d6b8e504…`), then score 3-way same-platform 8-view **`LUNG_150EP_CLEAN_NATIVE_BENCHMARK.json`** (`Lung_S0` [reused, `73.890%`] vs `Lung_H_6x2_clean` vs `Lung_H_6x2_clean_NoMem` — eliminating **both** split overlap AND cross-platform `Memory` confounding on the same `A6000s GPU 1`!).
   - **Wave C3-Clean (`~5.1h`, `~15:15 → ~20:20 PST`)**: Automatically chain into **`KiTS23_H_6x2_clean_150ep` ‖ `KiTS23_H_4x3_clean_150ep`** on `A6000s GPU 1` → 8-view **`KITS23_150EP_CLEAN_COM_LOOP_BENCHMARK.json`** vs `KiTS23_S0_150ep` (`87.414%`).

3. **Server 2 (`4090s GPU 3`, `48 GB` RTX 4090) — Clean 3-Seed `Nodule` (`~15 min`) → Single-Worker Fast `Lung_H_4x3_clean_150ep` (`~5.1h`)**:
   - Stop contaminated `lung-controls` (`PID 1722240`) on `4090s GPU 3` and archive cleanly.
   - Run 3-Seed `{17, 29, 43}` **`STAGE_D1_CLEAN_NODULE_BENCHMARK.json`** (`Official_S0`, `H_6x2_clean`, `H_6x2_clean_MemoryOFF`, `H_4x3_clean`, `~15 min`) → sync immediately to `outputs/engineer/com-loop-clean/`.
   - Immediately launch **single-worker (`1` job on full `4090s GPU 3` = `~2×` faster, finishing `~15:50 PST`!) `Lung_H_4x3_clean_150ep`** (`seed=17`, matching `b8ea83da…` & `d6b8e504…`)!
