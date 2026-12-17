#!/usr/bin/env bash
set -eu
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
umask 077
export BASE=/data2/primus-baseline
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -eu
export HF_ENDPOINT='https://hf-mirror.com' HF_TOKEN_PATH="/home/root123/.cache/huggingface/token" 
export DT="$BASE/datasets/ctrate_valid_fixed_3039" 
export TMPDIR="$BASE/.tmp" TEMP="$BASE/.tmp" TMP="$BASE/.tmp" XDG_CACHE_HOME="$BASE/.cache" HF_HOME="$BASE/.cache/huggingface" HF_HUB_CACHE="$BASE/.cache/huggingface/hub" HUGGINGFACE_HUB_CACHE="$BASE/.cache/huggingface/hub" HF_DATASETS_CACHE="$BASE/.cache/huggingface/datasets" HF_ASSETS_CACHE="$BASE/.cache/huggingface/assets" HF_XET_CACHE="$BASE/.cache/huggingface/xet" HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 
export PYTHONPYCACHEPREFIX="$BASE/.cache/huggingface/pycache" TORCH_HOME="$BASE/.cache/huggingface/torch" PIP_CACHE_DIR="$BASE/.cache/huggingface/pip"
ulimit -c 0

export HOME="$DT/.download/home"
cd "$DT/.download"
P=/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python
if test "${1:-}" = --selfcheck; then exec nice -n 19 ionice -c 3 "$P" -B -u download3039.py --selfcheck; fi
test "$#" -eq 0
nohup setsid nice -n 19 ionice -c 3 "$P" -B -u download3039.py </dev/null >>download.log 2>&1 &
printf 'downloader launch pid %s\n' "$!"
