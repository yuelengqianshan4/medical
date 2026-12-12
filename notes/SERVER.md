# Remote Compute Environments

You have **three** authorized passwordless SSH GPU servers configured in local `~/.ssh/config`. Check `nvidia-smi` before launching jobs and pick free GPUs accordingly. Code across servers is managed strictly via Git (`https://github.com/yuelengqianshan4/medical.git`), and Python environments are managed via Conda (`scripts/bootstrap_conda_env.sh`).

---

## Server 1: `A6000s` (Primary `primus-baseline` Host)
- `gpu: remote`
- **SSH Host Alias**: `A6000s` (`192.168.166.133`, user `root123`)
- **Hardware**: 2 × NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GiB VRAM each)
- **Authorized Remote Project Dir**: `/home/root123/ddw/primus-baseline`
- **Remote Data & Checkpoints Root**: `PRIMUS_DATA_ROOT=/data2/primus-baseline`
- **Python Environment (Reuse Existing)**:
  - Python binary: `/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python`
  - PATH prefix: `PATH="/home/root123/ddw/primus-baseline/.conda/envs/primus/bin:$PATH"`
  - Note: System `conda` is not on default PATH; invoke `.conda/envs/primus/bin/python` directly. Do **not** rebuild or reinstall PyTorch unless explicitly authorized.
- **Project Context & Confirmed Commands**:
  - Baseline: KiTS23 fold 0, COLIPRI–PrimusV1-M segmentation baseline (see remote `/home/root123/ddw/primus-baseline/AGENTS.md` and `README.md`).
  - Initial Research Direction: 非循环预训练 Transformer → 继承权重 → 改成共享参数的循环结构（Loop Transformer）→ 再训练或蒸馏。
  - Smoke test: `cd /home/root123/ddw/primus-baseline && bash run.sh smoke && bash run.sh predict --smoke && bash run.sh evaluate --smoke`
  - Full fold-0 reproduction: `cd /home/root123/ddw/primus-baseline && CUDA_VISIBLE_DEVICES=0,1 PRIMUS_NUM_GPUS=2 bash run.sh reproduce`
  - Throughput benchmark: `cd /home/root123/ddw/primus-baseline && bash run.sh bench`

---

## Server 2: `4090-4` / `4090s` (Secondary 4×4090 48G Compute Host)
- `gpu: remote`
- **SSH Host Alias**: `4090-4` (also `4090s` / `server-192.168.167.96`, IP `192.168.167.96`, user `root123`, via `ProxyJump root123@192.168.166.133`)
- **Hardware**: 4 × NVIDIA GeForce RTX 4090 (48 GiB VRAM each)
- **Authorized Remote Dir**: `/data/ddw/medical` (Git checkout) & `/data/ddw/medical_data` (`/data` has ~6.2 TB free)
- **Conda Environment**: `/data/root123/anaconda3/bin/conda` → `/data/ddw/medical/.conda/envs/primus/bin/python`

---

## Server 3: `3090` (Tertiary 2×3090 24G Compute Host)
- `gpu: remote`
- **SSH Host**: `192.168.164.199` (user `sse3090`)
- **Hardware**: 2 × NVIDIA GeForce RTX 3090 (24 GiB VRAM each)
- **Authorized Remote Dir**: `/home/sse3090/ddw/medical` (`-> /mnt/data4T/ddw/medical`, Git checkout) & `/home/sse3090/ddw/medical_data`
- **Conda Environment**: `/home/sse3090/anaconda3/bin/conda` → `/home/sse3090/ddw/medical/.conda/envs/primus/bin/python`

---

## Sync & Safety Rules (All Three Servers)
- `code_sync: git` (`https://github.com/yuelengqianshan4/medical.git` via `./scripts/sync_cluster.sh git-sync all`)
- Always check GPU availability first (`./scripts/sync_cluster.sh status`).
- Only operate inside authorized `ddw` directories (`/home/root123/ddw/primus-baseline` on `A6000s`, `/data/ddw` on `4090s`, `/home/sse3090/ddw` on `3090`).
- Keep all datasets, pretrained weights, and training checkpoints on the remote servers. Sync only lightweight artifacts (logs, metrics JSON, reports, figures) back to local `outputs/engineer/`.
