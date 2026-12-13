#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
export X=/data/ddw/medical_data/loop-v2/com_loop_4090_ext
export P=/data/ddw/medical/.conda/envs/primus/bin/python
export PATH="$(dirname "$P"):$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void CUDA_DEVICE_ORDER=PCI_BUS_ID
export HOME="$X/home" TMPDIR="$X/tmp" TEMP="$X/tmp" TMP="$X/tmp" XDG_CACHE_HOME="$X/cache"
export TORCH_HOME="$X/cache/torch" CUDA_CACHE_PATH="$X/cache/cuda" HF_HOME="$X/hf"
export TORCHINDUCTOR_CACHE_DIR="$X/inductor" TRITON_CACHE_DIR="$X/triton"
export MPLCONFIGDIR="$X/cache/mpl" NUMBA_CACHE_DIR="$X/cache/numba"
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=17 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export nnUNet_results="$X/nnUNet_results" nnUNet_raw="$X/nnUNet_raw" nnUNet_preprocessed="$X/nnUNet_preprocessed"
mkdir -p "$X"/{tmp,cache,home,hf,triton,inductor,logs,nnUNet_results,nnUNet_raw,nnUNet_preprocessed}
case "$1" in
  cpu) exec "$P" -B -u controls.py cpu ;;
  test) exec "$P" -B -u lung.py test ;;
  start) exec "$P" -B -u queue_ext.py ;;
  *) exit 2 ;;
esac
