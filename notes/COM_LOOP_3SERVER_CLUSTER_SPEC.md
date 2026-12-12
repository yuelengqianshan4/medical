# 3-Server Multi-Agent Cluster Offload Spec (`A6000s` + `4090s` + `3090`)

> **User Mandate (`2026-12-12 07:58 & 08:07 PST`)**:
> 1. **“进行分流实验吧，记得 conda 配好虚拟环境，以 git 管理好代码”**
> 2. **“4090 现在空出了一张卡，也跑上；派给 engineer，让它排多个 agent 干”**
> **Git Canonical Repo**: `https://github.com/yuelengqianshan4/medical.git` (`main` branch; local workspace `/Users/moon/.gemini/antigravity/scratch/superaris-workspace` is already bound to `origin/main`).

---

## 1. Verified 3-Server Cluster Inventory & Prepared Assets

| Server | SSH Host | Authorized Code Dir (Git Checkout) | Authorized Data Dir | Available Idle GPUs Right Now | Already Staged Assets |
|---|---|---|---|---|---|
| **Server 1: `A6000s`** | `A6000s` (`192.168.166.133`, `root123`) | `/home/root123/ddw/primus-baseline` | `/data2/primus-baseline` (`928 GB` free; **`0` writes to `/`**) | **`GPU 1` (`96 GB` Blackwell)**: finishing Wave C1 `Lung` (`~Ep 115/150`, `~55 min` left) | Conda `.conda/envs/primus` ready; `KiTS23` + `Lung` + `Hepatic` + `Frozen_S0_150ep` ready |
| **Server 2: `4090s`** | `4090s` (`192.168.167.96`, `root123`, ProxyJump `A6000s`) | `/data/ddw/medical` (**already `git clone`d!**) | `/data/ddw/medical_data` (`6.2 TB` free) | **`GPU 3` (`48 GB` RTX 4090, `0%` util, `48,496 MiB` free!)** | `weights/model.safetensors`, `loop-v2/com_loop/{H_6x2.pt, H_4x3.pt}`, `loop-v2/datasets/nodulemnist3d.npz` already transferred; Conda `/data/root123/anaconda3/bin/conda` (`primus` base created at `/data/ddw/medical/.conda/envs/primus`) |
| **Server 3: `3090`** | `192.168.164.199` (`sse3090`, direct LAN from Mac & `A6000s`) | `/home/sse3090/ddw/medical` (**already `git clone`d!**) | **Primary roomy disk: `/mnt/data4T-2/ddw` (`397 GB` free, `89%`)** + **Secondary: `/mnt/data4T-Path/ddw` (`182 GB` free, `96%`)** *(Note: `/mnt/data4T` behind `/home/sse3090/ddw` is `98%` full with only `82 GB` free — place all new datasets, unpacked caches, `TMPDIR`, and large outputs on `/mnt/data4T-2/ddw`!)* | **`GPU 0` (`24 GB` RTX 3090) + `GPU 1` (`24 GB` RTX 3090)** | `weights/model.safetensors`, `loop-v2/com_loop/H_6x2.pt`, `Dataset008_HepaticVessel` staged; Conda `/home/sse3090/ddw/medical/.conda/envs/primus` ready |

---

## 2. Mandatory Multi-Agent Architecture for `engineer` (`w1:p2`)

`engineer` **MUST spawn 3 parallel sub-agents** (one per server) and coordinate them concurrently without blocking foreground turns on infinite sync loops:

### Sub-Agent A — `3090` (`192.168.164.199`) Wave-C2 `HepaticVessel 150ep` Dual-GPU Specialist
1. **Git & Conda Env**:
   - Verify `git -C /home/sse3090/ddw/medical pull --ff-only origin main`.
   - Finish Conda environment `/home/sse3090/ddw/medical/.conda/envs/primus` (`Python 3.11`, `torch==2.10.0+cu128`, `dynamic-network-architectures==0.4.4`, `timm==1.0.22`, `nnunetv2 @ 9920db74331c3a8a6813357c9ba4fde5e5104998`, `safetensors`, `SimpleITK`, `scikit-learn`).
     - *Fast-Install Tip*: External `download.pytorch.org` is throttled on campus network; either pack/sync `site-packages` or cached wheels across 10G LAN from `A6000s:/home/root123/ddw/primus-baseline/.conda/envs/primus` (both x86_64 Linux Python 3.11.16!) OR use domestic PyPI/NJU mirror (`https://mirrors.nju.edu.cn/pytorch/whl/cu128` + `https://pypi.tuna.tsinghua.edu.cn/simple`), then verify `python -c "import torch, nnunetv2, dynamic_network_architectures, timm; assert torch.cuda.is_available()"`!
2. **Launch Paired Wave C2 (`Hepatic_S0_150ep` on `GPU 0` ‖ `Hepatic_H_6x2_150ep` on `GPU 1`)**:
   - First check `nvidia-smi` on `192.168.164.199` to confirm `GPU 0` and `GPU 1` still have `≥ 18,000 MiB` free.
   - Launch `experiments/loop-v2/com_loop_portable/run_portable_pair.py` under detached `nohup`:
     ```bash
     nohup /home/sse3090/ddw/medical/.conda/envs/primus/bin/python -B -u \
       /home/sse3090/ddw/medical/experiments/loop-v2/com_loop_portable/run_portable_pair.py \
       --root /home/sse3090/ddw/medical \
       --out /home/sse3090/ddw/medical_data/loop-v2/nnunet_stagec \
       --s0-weights /home/sse3090/ddw/medical_data/weights/model.safetensors \
       --dataset Hepatic --arms S0 H_6x2 --gpus 0,1 --mem-fraction 0.88 --budget 54000 \
       > /home/sse3090/ddw/medical_data/loop-v2/nnunet_stagec/coordinator_Hepatic.log 2>&1 &
     ```
   - Wait until `Hepatic_step1.json` and `Hepatic_step20.json` are emitted (`~2–3 min`), verify `left['stream_sha256'] == right['stream_sha256']` and `left['decoder_sha256'] == right['decoder_sha256']`, and sync lightweight `.json` telemetry back to local `outputs/engineer/com-loop-stagec/`!

### Sub-Agent B — `4090s` (`192.168.167.96`) Newly Freed **`GPU 3` (`48 GB`)** Specialist
1. **Git & Conda Env**:
   - Verify `git -C /data/ddw/medical pull --ff-only origin main`.
   - Finish Conda environment `/data/ddw/medical/.conda/envs/primus` using the same fast LAN/mirror method (`Python 3.11.16`, `torch==2.10.0+cu128`, `nnunetv2`, `dynamic-network-architectures==0.4.4`, `timm==1.0.22`, `safetensors`, `SimpleITK`, `scikit-learn`), verifying `torch.cuda.is_available()`.
2. **Immediately Put Newly Freed `4090s GPU 3` (`48,496 MiB` free, `0%` util!) to Work**:
   - First check `nvidia-smi` on `4090s` to verify `GPU 3` (or whichever GPU is idle with `≥ 38,000 MiB` free and `util < 10%`) is free, and bind strictly to its `GPU-...` UUID via `CUDA_VISIBLE_DEVICES`.
   - **Job B1 (`~20–25 min` on `4090s GPU 3`) — Stage-D Top-Venue Moats (`run_staged_moats.py`)**:
     - Run `Moat D1` (`NoduleMNIST3D B2` 3-Seed `{17, 29, 43}` across `Official_S0`, `H_6x2`, `H_6x2_MemoryOFF (δ ≡ 0)`, `H_4x3` → `STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json`) + `Moat D2` (3D `COLIPRI-CRM` + 2D independent pretrained ViT Singular-Spectrum Inversion & Zero-Training `CoM-Fold` vs `Collinear-Shared` vs `Naive-Mean` vs `LLM-AttentionHeavy-Rank` → `STAGE_D_SECOND_BACKBONE_SPECTRUM_AND_FOLDING.json`; note: if `4090s` has restricted HuggingFace hub access for downloading a 2D `timm` weight, either cache/transfer the `<350 MB` 2D ViT/CLIP checkpoint via local/LAN or use `HF_ENDPOINT=https://hf-mirror.com`)!
     - Sync both JSONs immediately to local `outputs/engineer/com-loop-staged/`!
   - **Job B2 (Queued Automatically Right After Job B1 on `4090s GPU 3`, `48 GB` VRAM) — Compact `-40.7%` `H_4x3` & Single-Variable `Memory-OFF (δ ≡ 0)` `150ep` 3D Segmentation Controls**:
     - Transfer `Dataset006_Lung` (`8.0 GB`) & `Dataset008_HepaticVessel` (`5.2 GB`) preprocessed folders to `/data/ddw/medical_data/loop-v2/nnunet_stagec/nnUNet_preprocessed/`.
     - Run concurrent dual-worker (`2 × 11.9 GiB = 23.8 GiB / 48.5 GiB` on `GPU 3`!) **`Lung_H_4x3_150ep` (`-40.7%` compact Pareto point) ‖ `Lung_H_6x2_NoMem_150ep` (single-variable `δ ≡ 0` 3D segmentation ablation on the exact `seed=17` stream!)** (commit any small clean helper extension via Git first and `git pull` on `4090s`!).

### Sub-Agent C — `A6000s` (`192.168.166.133`) Wave-C1 Completion → Direct Wave-C3 (`KiTS23`) Cutover Specialist
1. **Do NOT interrupt Wave C1 (`Lung_S0` ‖ `Lung_H_6x2`)**: It is already at Epoch `~115–120 / 150` (`PID 570319`, workers `570328` & `570329`), finishing `LUNG_150EP_NATIVE_BENCHMARK.json` in `~45–55 min`.
   - **CRITICAL**: Do NOT edit any `.py`/`.sh` inside `A6000s:/home/root123/ddw/primus-baseline/experiments/loop-v2/com_loop_stagec/` while `PID 570319` is finishing `Lung`, because `PID 570319` verifies `sources()`!
2. **Clean Cutover Right After `LUNG_150EP_NATIVE_BENCHMARK.json` Lands**:
   - The moment `LUNG_150EP_NATIVE_BENCHMARK.json` is written on `A6000s` (`/data2/primus-baseline/loop-v2/nnunet_stagec/LUNG_150EP_NATIVE_BENCHMARK.json`), sync it to local `outputs/engineer/com-loop-stagec/LUNG_150EP_NATIVE_BENCHMARK.json`.
   - Since Wave C2 (`Hepatic`) is already running on `3090` AND `PID 570319` only had `36,000s` total alarm budget: gracefully `SIGTERM` `PID 570319` right after `LUNG_150EP_NATIVE_BENCHMARK.json` completes (before or at `Hepatic` admission/step1), archive `campaign.json` → `campaign_wave1_lung.json`, and immediately launch **Wave C3 (`KiTS23_H_6x2_150ep` ‖ `KiTS23_H_4x3_150ep`)** on `A6000s GPU 1` (`96 GB`) with a fresh `36,000s` (`10h`) budget!

---

## 3. Code & Reporting Discipline
- **Git-First Rule**: Any code enhancement made locally MUST be committed & pushed to `origin main` (or written cleanly and synced via `git pull --ff-only` on `3090` / `4090s`), keeping `git status` clean across servers.
- **Non-Blocking Sync**: Never leave `engineer`'s main Codex session hung on a multi-hour foreground `sync_stagec.py` wait; run periodic syncs via detached background tasks while keeping `engineer` responsive!
- **Milestone Delivery**:
  1. Write initial 3-server launch confirmation + `step20` verification + Stage-D Moat results (`STAGE_D_NODULE_MULTISEED_AND_MEMORY_ABLATION.json`, `STAGE_D_SECOND_BACKBONE_SPECTRUM_AND_FOLDING.json`) and `LUNG_150EP_NATIVE_BENCHMARK.json` summary into `.aris/workbench/outputs/engineer/CLUSTER_3SERVER_LAUNCH_AND_STAGED.md`, and run:
     `/Users/moon/.local/share/uv/tools/superaris/bin/python -m superaris report /Users/moon/.gemini/antigravity/scratch/superaris-workspace --id cluster-3server-offload-engineer --outcome completed --message '3-server cluster active (3090 Hepatic 150ep + 4090s GPU3 Stage-D/Lung-ablations + A6000s Lung->KiTS23 cutover); Stage-D & Lung benchmarks synced.'`
