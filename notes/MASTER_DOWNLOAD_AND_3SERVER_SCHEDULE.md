# Master Plan: A6000s HF Downloads + 3-Server Publishability Compute Schedule

## 1. Verified HF Auth on `A6000s`
- User confirmed `hf auth login` succeeded on `A6000s`:
  - `user: Carpenter-ws`
  - `endpoint: https://hf-mirror.com`
- **STRICT DISK & ENVIRONMENT RULES on `A6000s`**:
  - **NEVER write caches or datasets to `/` (`45.1 GiB` free)!**
  - Always export:
    - `HF_ENDPOINT=https://hf-mirror.com`
    - `HF_HOME=/data2/primus-baseline/.cache/huggingface`
    - `HF_HUB_CACHE=/data2/primus-baseline/.cache/huggingface/hub`
    - `XDG_CACHE_HOME=/data2/primus-baseline/.cache`
    - *(Note: first locate where `Carpenter-ws` token file was saved — e.g. `/home/root123/.cache/huggingface/token` or `constants.HF_TOKEN_PATH` — and pass `HF_TOKEN_PATH` or copy/symlink ONLY the tiny token file into `/data2/primus-baseline/.cache/huggingface/token` with `chmod 600` while keeping ALL hub blobs/downloads strictly on `/data2`! NEVER log or print token contents.)*
  - **Disk stop-guards**: Abort/pause downloads automatically if `/data2` free `< 80 GiB` OR `/` free `< 20 GiB`.
  - **Zero GPU / low-priority I/O**: Run downloads under `nice -n 19 ionice -c 3`, `0` GPU usage, throttled (`4` workers, `≤ 4 MiB/s` per worker or smooth resumable mirror download) so `KiTS23` / `P0-1` I/O is never starved.

## 2. A6000s `/data2` Download Queue (Ordered Fast-First → Bulk)
Total `/data2` free space: `~764 GiB`.
1. **Batch 1 — Lightweight High-ROI Model & Dataset Assets (`~13 GB`, ~5 min, download FIRST so they are immediately ready!)**:
   - `MIC-DKFZ/nnFoundationViT` (`40`-layer `674M` 3D `Primus` SSL backbone, `~2.7 GB`) → `/data2/primus-baseline/weights/nnFoundationViT`
   - `MIC-DKFZ/nnFoundationViT-ReportGen-CT-RATE` (`~46M` adapter + LoRA, `< 200 MB`) → `/data2/primus-baseline/weights/nnFoundationViT-ReportGen-CT-RATE`
   - `Qwen/Qwen3-VL-2B-Instruct` (`~4.5 GB`, paired LLM for zero-retrain RRG eval) → `/data2/primus-baseline/weights/Qwen3-VL-2B-Instruct`
   - 2D Second-Backbone Eval Datasets for `P1-5` (`CIFAR-100` `~170 MB`, plus `Flickr30k` test/val `~4.5 GB` if accessible on mirror, e.g. `nlphuji/flickr30k` or `lmms-lab/flickr30k`) → `/data2/primus-baseline/datasets/vision2d/` (also stage/rsync tiny `CIFAR-100` + `Flickr30k` to `3090 /mnt/data4T-2/ddw/datasets/vision2d/` when `3090` starts `P1-5`!).
2. **Batch 2 — Full Official `CT-RATE valid_fixed` (`3,039` volumes + 3 CSVs, `504.5 GB`, resumable background)**:
   - Exact manifest match against `outputs/engineer/com-loop-clean/ctrate_full3039_valid_fixed_manifest.json` (`3,039` `.nii.gz` + `valid_predicted_labels.csv` + `valid_reports.csv` + `valid_metadata.csv`, `504,549,706,429` bytes) → `/data2/primus-baseline/datasets/ctrate_valid_fixed_3039`.
   - Sync live progress JSON every 60s to local `outputs/engineer/com-loop-clean/ctrate_full3039_download_status.json` (`downloaded_files`, `total_files: 3039`, `downloaded_bytes`, `data2_free_gib`, `root_free_gib`, `status`).
   - Leaves **`~280 GiB` free safety margin on `/data2`** after BOTH Batch 1 + Batch 2 complete!

## 3. Master 3-Server GPU Schedule (Zero Idle GPUs, Zero Interference)

### Server 1 — `A6000s` (`RTX PRO 6000 96 GB` GPU 1)
- **Active**: `KiTS23_H_6x2_clean_NoMem_150ep` (Ep 125/150, finishing in ~45 min).
- **Important Admission Adjustment for Accuracy-Only `P0-1`**:
  - `P0-1 Phase A` (`RRT_SVD_6x2`, `Iso_CoM_6x2`, `SharedLarge_6x2`, `NonLoop_Pruned11` 500-step Stage-B2 + `CT-RATE 1,564` + converged `LP18` + 3-seed `Nodule`) makes **ZERO wall-clock latency claims** (`timing_not_claimed: true`).
  - Therefore, do NOT stall `P0-1 Phase A` indefinitely waiting for unrelated small external PIDs on `GPU 1`! Once `KiTS23_NoMem` (`queue2.json`) exits AND `GPU 1` has **`free_mib >= 48,000 MiB`** (`≥ 48 GiB` free), **immediately launch `P0-1 Phase A` on `GPU 1`** (log `other_compute_pids` transparently in JSON and mark `timing_not_claimed: true`).
  - *(Strict `other_compute_pids == []` exclusivity remains MANDATORY ONLY for latency/VRAM benchmarks like `P1-4 D0`!)*
- **After `P0-1 Phase A` (`P0_1_EQUAL_BUDGET_BENCHMARK.json`) lands**:
  - Stop gate for quick audit → immediately chain:
    1. **`P0-1 Phase B`**: Strongest competitor arm on `KiTS23 150ep` (`~7.5h`);
    2. **`CT-RATE valid_fixed 3,039`** zero-training eval (~20 min once Batch 2 finishes);
    3. **`P1-4 D0` formal 4-arm end-to-end efficiency benchmark** (when GPU exclusive) & **`nnFoundationViT 674M 40-layer` `CoM-Fold` + zero-retrain `ReportGen-CT-RATE`** (Batch 1 already downloaded!).

### Server 2 — `3090` (`2 × RTX 3090 24 GB`, 100% Exclusive, `/mnt/data4T-2` `397 GB` free)
- **Active**: `Hepatic_H_4x3_clean_150ep` (`GPU 0`) ‖ `Hepatic_H_6x2_clean_NoMem_150ep` (`GPU 1`) — both at Ep 150 8-view validating (~15–30 min left!).
- **Immediately Next (Zero Idle Gap on Both Exclusive 3090 GPUs)**:
  - **`P1-5` 2D Second Backbone Complete Stage-B + Downstream Recovery (`OpenAI CLIP ViT-B/16`)**:
    - Fix Independent Audit Hard Blocker #2 (`CLIP 68.33% → 5.33%` zero-train collapse) by running **full image-teacher Stage-B distillation (zero text reports, zero test leakage)** across **4 matched arms**: `Official CLIP ViT-B/16`, `RRT_SVD_CLIP`, `SharedFactor_CLIP`, and `CoM_Fold_CLIP` (`GPU 0` + `GPU 1` in parallel!).
    - Evaluate on **full `10,000`-image `CIFAR-100` zero-shot** + **`Flickr30k` bidirectional retrieval** (reporting Step-0 → post-REPAIR → post-Stage-B recovery curve with paired bootstrap CIs) → sync to `outputs/engineer/com-loop-p15/P1_5_CLIP_STAGEB_BENCHMARK.json`.
  - **After `P1-5` finishes (~3–5h on 2×3090)** → immediately pick up `P0-2` `KiTS23` Fold-1 (fresh zero-overlap Fold-1 conversion set) or `P0-1 Phase B` segmentation runs so `3090` never sits idle!

### Server 3 — `4090s` (`GPU 3 ONLY` — STRICTLY NEVER TOUCH `GPUs 0, 1, 2`!)
- **Active & Auto-Chained**: `queue3.json` (`P0-2` `MSD Task06_Lung 150ep` multi-seed `{29, 43}` `S0` & `H_6x2_clean`, currently `29_S0` Ep 20/150, exclusive `GPU 3`). Leave completely undisturbed until all 4 runs complete!
