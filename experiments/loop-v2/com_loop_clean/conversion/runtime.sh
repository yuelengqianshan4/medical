#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "${BASH_SOURCE[0]}")"
export OUT=/data2/primus-baseline/loop-v2/com_loop_clean
export TMPDIR=$OUT/tmp TMP=$OUT/tmp TEMP=$OUT/tmp TORCHINDUCTOR_CACHE_DIR=$OUT/inductor TRITON_CACHE_DIR=$OUT/triton HF_HOME=$OUT/hf XDG_CACHE_HOME=$OUT/cache HOME=$OUT/home TORCH_HOME=$OUT/cache/torch CUDA_CACHE_PATH=$OUT/cache/cuda MPLCONFIGDIR=$OUT/cache/mpl NUMBA_CACHE_DIR=$OUT/cache/numba
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MKL_NUM_THREADS=12 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=17 HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
export PY=/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python
export COM_UUID=GPU-6ef3e516-41be-9607-5a42-2f987784592a
mkdir -p "$OUT"/{tmp,cache,home,hf,triton,inductor,logs,checkpoints}
