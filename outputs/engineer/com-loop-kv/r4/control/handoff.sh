#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
control="$(cd "$(dirname "$0")" && pwd -P)"
cd /data2/primus-baseline/loop-v2/com_loop_next/repo/experiments/loop-v2/com_loop_next_queues
export X="$(cd ../../../../ && pwd -P)"
[[ "$X" == /data2/primus-baseline/loop-v2/com_loop_next ]]
py=/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$X/tmp" TEMP="$X/tmp" TMP="$X/tmp" HOME="$X/home" XDG_CACHE_HOME="$X/cache"
export PATH="$(dirname "$py"):$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=17
export TORCHINDUCTOR_CACHE_DIR="$X/inductor" TRITON_CACHE_DIR="$X/triton" TORCH_HOME="$X/cache/torch"
export CUDA_CACHE_PATH="$X/cache/cuda" NUMBA_CACHE_DIR="$X/cache/numba" HF_HOME="$X/hf" HF_HUB_OFFLINE=1 MPLCONFIGDIR="$X/cache/mpl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
if [[ "$#" -eq 0 ]]; then
    exec "$py" -B -u "$control/continue10.py" >"$control/queue2_resume.log" 2>&1
fi
exec "$py" -B -u "$control/continue10.py" "$@"

