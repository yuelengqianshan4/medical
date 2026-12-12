#!/usr/bin/env bash
# Unified Conda virtual environment setup matching A6000s (.conda/envs/primus).
# Works automatically on 3090 (/home/sse3090/anaconda3/bin/conda),
# 4090s (/data/root123/anaconda3/bin/conda), and any standard Conda host.
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT="${CONDA_ENVS_PATH:-${PROJECT_DIR}/.conda/envs}"
PKG_ROOT="${CONDA_PKGS_DIRS:-${PROJECT_DIR}/.conda/pkgs}"
PIP_CACHE="${PIP_CACHE_DIR:-${PROJECT_DIR}/.cache/pip}"
ENV_PREFIX="${ENV_ROOT}/primus"

find_conda() {
  if [ -n "${CONDA_BIN:-}" ] && [ -x "${CONDA_BIN}" ]; then
    echo "${CONDA_BIN}"
    return 0
  fi
  for cand in \
    "$(command -v conda 2>/dev/null || true)" \
    "/home/sse3090/anaconda3/bin/conda" \
    "/data/root123/anaconda3/bin/conda" \
    "/home/root123/anaconda3/bin/conda" \
    "/home/root123/miniconda3/bin/conda" \
    "/opt/conda/bin/conda"; do
    if [ -n "${cand}" ] && [ -x "${cand}" ]; then
      echo "${cand}"
      return 0
    fi
  done
  echo "ERROR: conda binary not found" >&2
  return 1
}

CONDA_EXE="$(find_conda)"
echo ">>> Using conda: ${CONDA_EXE}"
echo ">>> Target conda env prefix: ${ENV_PREFIX}"

mkdir -p "${ENV_ROOT}" "${PKG_ROOT}" "${PIP_CACHE}"
export CONDA_ENVS_PATH="${ENV_ROOT}"
export CONDA_PKGS_DIRS="${PKG_ROOT}"
export PIP_CACHE_DIR="${PIP_CACHE}"

PYTHON_BIN="${ENV_PREFIX}/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  "${CONDA_EXE}" create --yes --quiet --prefix "${ENV_PREFIX}" --override-channels \
    --channel https://repo.anaconda.com/pkgs/main python=3.11.16 pip
fi

"${PYTHON_BIN}" -m pip install --progress-bar off \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.10.0+cu128 torchvision==0.25.0+cu128

"${PYTHON_BIN}" -m pip install --progress-bar off --index-url https://pypi.org/simple \
  dynamic-network-architectures==0.4.4 \
  timm==1.0.22 \
  safetensors \
  SimpleITK \
  scikit-learn \
  'nnunetv2 @ https://codeload.github.com/MIC-DKFZ/nnUNet/tar.gz/9920db74331c3a8a6813357c9ba4fde5e5104998'

"${PYTHON_BIN}" -m pip check
"${PYTHON_BIN}" -c "import sys, torch, nnunetv2, dynamic_network_architectures, timm, safetensors; print('READY:', sys.version.split()[0], torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPUs:', torch.cuda.device_count())"
