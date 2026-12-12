#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CONDA_ENVS_PATH="$project_dir/.conda/envs"
export CONDA_PKGS_DIRS="$project_dir/.conda/pkgs"
export PIP_CACHE_DIR="$project_dir/.cache/pip"

python="$CONDA_ENVS_PATH/primus/bin/python"
if [[ ! -x "$python" ]]; then
    conda create --yes --quiet --name primus --override-channels \
        --channel https://repo.anaconda.com/pkgs/main python=3.11.16 pip
fi

"$python" -m pip install --progress-bar off \
    --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.10.0+cu128 torchvision==0.25.0+cu128
"$python" -m pip install --progress-bar off --index-url https://pypi.org/simple \
    dynamic-network-architectures==0.4.4 timm==1.0.22 \
    'nnunetv2 @ https://codeload.github.com/MIC-DKFZ/nnUNet/tar.gz/9920db74331c3a8a6813357c9ba4fde5e5104998'

"$python" -m pip check
