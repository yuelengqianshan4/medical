# Remote Compute Environments

You have **two** authorized passwordless SSH GPU servers configured in local `~/.ssh/config`. Check `nvidia-smi` before launching jobs and pick free GPUs accordingly.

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

## Server 2: `4090s` (Secondary 4×4090 48G Compute Host)
- `gpu: remote`
- **SSH Host Alias**: `4090s` (also `server-192.168.167.96`, IP `192.168.167.96`, user `root123`)
- **Hardware**: 4 × NVIDIA GeForce RTX 4090 (48 GiB VRAM each)
- **Authorized Remote Dir**: `/data/ddw` (`/data` has ~6.4 TB free; currently empty, ready for synced experiments / new workspaces)
- **Python Tools**: `python3` (3.12.3), `/home/root123/.local/bin/uv` (no system `conda`; use `uv` to create isolated venvs under `/data/ddw/` when needed)

---

## Sync & Safety Rules (Both Servers)
- `code_sync: rsync`
- Always check GPU availability first:
  - `ssh A6000s "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader"`
  - `ssh 4090s "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader"`
- Only operate inside authorized directories (`/home/root123/ddw/primus-baseline` on `A6000s`, `/data/ddw` on `4090s`).
- Keep all datasets, pretrained weights, and training checkpoints on the remote servers. Sync only lightweight artifacts (logs, metrics JSON, reports, figures) back to local `outputs/engineer/`.
- Read remote `/home/root123/ddw/primus-baseline/AGENTS.md` and `RESEARCH.md` before modifying experiment code.
