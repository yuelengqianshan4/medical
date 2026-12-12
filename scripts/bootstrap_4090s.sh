#!/usr/bin/env bash
# Idempotent environment bootstrap for secondary compute server 4090s (4x RTX 4090 48G).
# Run ON 4090s inside /data/ddw/primus-baseline (creates isolated uv Python 3.12 env under /data/ddw).
set -euo pipefail

ROOT="${ROOT:-/data/ddw/primus-baseline}"
DATA_ROOT="${PRIMUS_DATA_ROOT:-/data/ddw/primus-data}"
UV_BIN="${UV_BIN:-/home/root123/.local/bin/uv}"
VENV_DIR="${ROOT}/.venv"

mkdir -p "${ROOT}" "${DATA_ROOT}/weights" "${DATA_ROOT}/loop-v2/com_loop" "${DATA_ROOT}/loop-v2/nnunet_stagec"
cd "${ROOT}"

export UV_CACHE_DIR="${DATA_ROOT}/.uv-cache"
export TMPDIR="${DATA_ROOT}/tmp"
mkdir -p "${UV_CACHE_DIR}" "${TMPDIR}"

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  "${UV_BIN}" venv --python 3.12 "${VENV_DIR}"
fi

"${UV_BIN}" pip install --python "${VENV_DIR}/bin/python" \
  torch torchvision torchaudio \
  nnunetv2 dynamic-network-architectures batchgenerators \
  timm einops safetensors SimpleITK nibabel scikit-learn scipy pandas tqdm

"${VENV_DIR}/bin/python" -c "import torch, nnunetv2, timm, safetensors; print('CUDA:', torch.cuda.is_available(), 'GPUs:', torch.cuda.device_count())"
echo "4090s environment ready at ${VENV_DIR}"
