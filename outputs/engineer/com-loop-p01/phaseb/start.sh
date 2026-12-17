#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd /data2/primus-baseline/loop-v2/com_loop_p01b
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=17
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" HOME="$PWD/home" XDG_CACHE_HOME="$PWD/cache"
export TORCHINDUCTOR_CACHE_DIR="$PWD/inductor" TRITON_CACHE_DIR="$PWD/triton" TORCH_HOME="$PWD/cache/torch"
export CUDA_CACHE_PATH="$PWD/cache/cuda" NUMBA_CACHE_DIR="$PWD/cache/numba" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 MPLCONFIGDIR="$PWD/cache/mpl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
mkdir -p logs tmp cache home inductor triton hf
exec /home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python -B -u phaseb.py "$@"
