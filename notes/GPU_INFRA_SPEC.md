# Blackwell High-Throughput GPU Infra Specification (`A6000s` GPU 0)

> **Mandate (User Directive, 2026-12-08)**: GPUs on `A6000s` are now IDLE (`GPU 1`: `0%` util, **`95,965 MiB` (~93.7 GiB) completely free**; `GPU 0`: `0%` util, **`76,537 MiB` (~74.7 GiB) free**). Move all compute off CPU onto GPU immediately, saturate VRAM & Tensor Core throughput (targeting up to `10×` faster end-to-end iteration / validation), and build rock-solid reusable infra under `experiments/loop-v2/infra/` before Stage-1 Pilots.
> **Hard Safety Rules**:
> 1. **`A6000s` ONLY**. Never touch `4090s`, and never kill existing resident process `PID 2842768` (`~20.2 GiB` idle on GPU 0). Prefer **GPU 1 (`CUDA_VISIBLE_DEVICES=1`, `93.7 GiB` free)** for single-GPU max-VRAM benchmarks/runs, and use **both GPU 0 + GPU 1 (`0,1`)** for 2-GPU DDP or parallel 2-arm Pilot sweeps whenever both stay free!
> 2. **Dynamic VRAM Safety Cap**: Dynamically query free VRAM at launch (`torch.cuda.mem_get_info()`); target `85%–92%` of currently free VRAM (`~82–88 GiB` on empty GPU 1; `~62–68 GiB` on GPU 0 while `PID 2842768` is resident).
> 3. **Storage Safety**: NEVER write caches, checkpoints, or temp files to `/` (only `~53 GiB` free!). Put all persistent caches & checkpoints under `/data2/primus-baseline/loop-v2/`; put ephemeral RAM-staged dataset reads in `/dev/shm/loop_v2_kits23/` (`252 GiB` tmpfs, `99%` free).
> 4. **Baseline Integrity**: Do NOT modify existing repo baseline files (`trainers/colipri_trainer.py`, `experiments/train-stats/*`). Reuse `.conda/envs/primus` (`PyTorch 2.10.0+cu128`, `cuDNN 9.10.02`, `Triton 3.6.0`).

---

## 1. Verified Hardware & Baseline Bottlenecks (`A6000s`)

- **GPU 1**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`SM 12.0`, `96 GiB GDDR7`, `600W` TDP; **`0%` util, `95,965 MiB` (~93.7 GiB) FREE**).
- **GPU 0**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`SM 12.0`, `96 GiB GDDR7`, `600W` TDP; **`0%` util, `76,537 MiB` (~74.7 GiB) FREE**).
- **Host**: `503 GiB` RAM (`225 GiB` available), **`252 GiB` `/dev/shm` tmpfs (`99%` free)**, `/data2` `15T` HDD (`1.6T` free, `~200 MB/s`).
- **Why Current Baseline Wastes GPU & Iterates Slowly**:
  - **Training**: `batch_size = 2` uses only **`13.22 GiB / 96 GiB` (`13.8%` VRAM)** at `8.13–8.44 patch/s` (`~60 s/epoch` including 50 online val iters + HDD I/O).
  - **Validation**: `batch_size = 1` serial 8-view sliding-window over `9,949 × 8 = 79,592` windows uses only **`7.47 GiB / 96 GiB` (`7.8%` VRAM)** and takes **`47.5 minutes` (`2,892 s`)**!
  - **Stage-0 Probes**: Running `SymBasis` 12-crop variants on CPU takes minutes instead of `< 1 second` batched on GPU 0.

---

## 2. Target Infra Architecture (`/home/root123/ddw/primus-baseline/experiments/loop-v2/infra/`)

### Module A: `/dev/shm` RAM Dataset Stager (`data_stage.py`)
- Stage the `21.4 GiB` preprocessed KiTS23 fold-0 dataset (`experiments/fold0-data/Dataset220_KiTS23/COLIPRIPlans_3d_fullres`) into `/dev/shm/loop_v2_kits23/` (read-only mirror with manifest/lockfile & automatic fallback if `/dev/shm` free `< 50 GiB`, plus cleanup command).
- Eliminate `/data2` spinning-HDD stalls during high-throughput training & 98-case validation.
- Tune DataLoader workers (`nnUNet_n_proc_DA` sweep `8 / 12 / 16`), `pin_memory=True`, `non_blocking=True`, and pre-fetched queues so CPU data wait `< 2%` of step time.

### Module B: Blackwell SM 120 Compute & VRAM Saturation Engine (`blackwell_opt.py`)
- **Precision & Backend**:
  - `BF16` native autocast (no `GradScaler` overhead/step-skips), `TF32` matmul/cuDNN enabled, `cudnn.benchmark = True`, `fused=True` `AdamW`, `optimizer.zero_grad(set_to_none=True)`, activation checkpointing OFF.
  - Benchmark PyTorch `2.10.0+cu128` SDPA backends (`CUDNN_ATTENTION` vs `FLASH_ATTENTION` vs `EFFICIENT_ATTENTION`) on both dense `[B, 12, 8000, 72]` and sparse FocusLoop `[B, 12, 1024, 2024, 72]` shapes; lock in the fastest exact kernel.
  - Persistent `torch.compile` cache (`TORCHINDUCTOR_CACHE_DIR=/data2/primus-baseline/loop-v2/cache/inductor`, `TRITON_CACHE_DIR=/data2/primus-baseline/loop-v2/cache/triton`) benchmarking `default` vs `reduce-overhead` vs `max-autotune-no-cudagraphs`.
  - **FP8 Probe (Optional)**: Microbenchmark native Blackwell `torch._scaled_mm` (`float8_e4m3fn`) on `864×2304` linear projections vs `BF16`; adopt ONLY if end-to-end block speedup `≥ 1.15×` with numerical drift `< 1e-2`.
- **VRAM-Saturated Batch Sweep (`B = 2, 4, 6, 8, 10, 12, 16, 20`)**:
  - Measure real `patches/s`, peak VRAM (`GiB`), GPU SM util, power (`W`), and `fwd / bwd / opt / data` breakdown on empty **GPU 1 (`93.7 GiB` free)** up to `~85 GiB` peak (and verify safe cap on GPU 0 `~65 GiB`), plus **2-GPU parallel / DDP (`CUDA_VISIBLE_DEVICES=0,1`)** aggregate throughput!
  - Record both **Throughput-Optimal Batch** (with matched total patches & linear/sqrt LR scaling for fast Pilot screening) AND **Gradient-Accum / Exact-Effective-Batch** options so every Pilot comparison has an exact apples-to-apples baseline control!
  - Note: Also test trimming online-val overhead during fast Pilot training (e.g., running online val every 5 epochs instead of 50 iters every epoch, while keeping full end-of-run validation!).

### Module C: 10×+ Batched Sliding-Window Validation & Metric Engine (`fast_val.py`)
- Replace nnUNet's `B=1` serial sliding-window loop with a GPU-saturated multi-window batched inference engine:
  - Extract all window coordinates for a case, stack windows in **`B_val = 8, 16, 24, 32, 48`** batches filling `~75–88 GiB` VRAM on empty GPU 1 (or sharding the 98 val cases across **both GPU 0 + GPU 1** for a **2× multi-GPU multiplier** → **`~1.5–2.5 min`** total 98-case `fast_1view` val, or **`~6–9 min`** full `batched_8view` val!!).
  - Run `torch.inference_mode()` + `BF16` + compiled model + **GPU-resident Gaussian importance accumulation** (zero per-window CPU syncs!).
  - Overlap async CPU case prefetching and post-inference metric computation (`Mean FG Dice`, `Kidney+Masses`, `Masses`, `Tumor`, `Mean NSD`, `1.15–5mm boundary recall`, `≤4 cm tumor`, `Cyst+`, `case_00417 tumor→cyst`, `zero-overlap count`) on background threads.
- **Two-Tier Evaluation Protocol**:
  1. **`fast_1view` (Fast Pilot Screening Mode)**: `1-view` (no 8× mirror TTA) + batched `B_val` → target **`≥ 10×` speedup (`47.5 min → ≤ 4.5 min` for ALL 98 KiTS23 validation cases!)**. Calibrate exact offset vs official 8-view on frozen `baseline-s17`!
  2. **`batched_8view` (Official-Grade Fast Mode)**: All 8 mirror views batched at `B_val` → calibrate exact Dice parity against frozen `baseline-s17` (`87.414%`, target `|Δ| < 0.02 pp`) while cutting `47.5 min` down to **`~10–15 min`** (`3×–4.5×` speedup).
  3. **`exact_official`**: Keep existing repo evaluation path untouched for final camera-ready verification.

### Module D: Unified Experiment Runner & Telemetry (`pilot_runner.py`)
- Enforces `/data2/primus-baseline/loop-v2/` env vars (`TMPDIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `PRIMUS_CHECKPOINT_SPOOL`), GPU-0 VRAM check, wall-clock profiling, JSON telemetry, and lightweight local sync to `outputs/engineer/`.

---

## 3. Infra Acceptance Benchmark (`outputs/engineer/INFRA_BENCHMARK.md`)

Before launching Stage-1 training Pilots, verify & report on frozen `baseline-s17` / `COLIPRI-PrimusV1-M` (preferring empty `GPU 1`, plus optional 2-GPU `0,1` sharded val / DDP measurement):
1. **Stage-0 GPU Speedup**: Stage-0A (`SymBasis` 12-crop eval) and Stage-0B (`FocusLoop` 40-crop saliency + kernel bench) wall time on GPU 0.
2. **Validation Speedup & Parity (ALL 98 KiTS23 fold-0 val cases)**:
   - Official serial 8-view anchor: `2,892 s` (`48.2 min`), `7.47 GiB`, `Mean FG Dice = 87.414%`.
   - `fast_1view` batched: wall time (`≤ 270 s` = **`≥ 10.7×` speedup**), peak VRAM (`GiB`), `Mean FG Dice` & per-subgroup parity vs anchor.
   - `batched_8view`: wall time, speedup, peak VRAM, exact `|Δ Mean FG Dice|` vs `87.414%` (target `< 0.02 pp`).
3. **Training Throughput Sweep (`B = 2..16`)**:
   - Baseline `B=2` (`~8.3 patch/s`, `13.2 GiB`) vs optimized Blackwell (`BF16 + cuDNN SDPA + compile + /dev/shm + saturated B`): report `patches/s`, peak VRAM (`GiB`), GPU util (`%`), power (`W`), speedup factor, and projected `30-epoch Pilot` wall time (training + `fast_1view` val; target **`≤ 15–20 min` total per Pilot arm** vs old `~105 min`!).
