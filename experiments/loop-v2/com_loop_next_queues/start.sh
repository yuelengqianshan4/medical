#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
export X="$(cd ../../../../ && pwd -P)"
case "$X" in
  /mnt/data4T-2/ddw/medical_data/loop-v2/com_loop_next) py=/home/sse3090/ddw/medical/.conda/envs/primus/bin/python; script=hepatic.py ;;
  /data2/primus-baseline/loop-v2/com_loop_next) py=/home/root123/ddw/primus-baseline/.conda/envs/primus/bin/python; script=kits.py ;;
  /data/ddw/medical_data/loop-v2/com_loop_next) py=/data/ddw/medical/.conda/envs/primus/bin/python; script=seeds.py ;;
  *) exit 1 ;;
esac
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR="$X/tmp" TEMP="$X/tmp" TMP="$X/tmp" HOME="$X/home" XDG_CACHE_HOME="$X/cache"
export PATH="$(dirname "$py"):$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=17
export TORCHINDUCTOR_CACHE_DIR="$X/inductor" TRITON_CACHE_DIR="$X/triton" TORCH_HOME="$X/cache/torch"
export CUDA_CACHE_PATH="$X/cache/cuda" NUMBA_CACHE_DIR="$X/cache/numba" HF_HOME="$X/hf" HF_HUB_OFFLINE=1 MPLCONFIGDIR="$X/cache/mpl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
mkdir -p "$X"/{logs,tmp,cache,home,inductor,triton,hf}
exec "$py" -B -u "$script" "$@"
