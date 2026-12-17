#!/bin/bash
set -euo pipefail
cd /data2/primus-baseline/llm_concertina
umask 077
ulimit -c 0
source ./env.sh
export PYTHONPATH="$ROOT/src" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export XDG_RUNTIME_DIR="$ROOT/tmp" PYTHONNOUSERSITE=1 MPLCONFIGDIR="$ROOT/cache/matplotlib" NUMBA_CACHE_DIR="$ROOT/cache/numba"
export TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_ALLOC_CONF=expandable_segments:True
export P="$ROOT/conda_env/bin/python"
export PATH="$ROOT/conda_env/bin:/usr/local/bin:/usr/bin:/bin"
mkdir -p outputs/{stage0,folds,logs,preflight}
exec 8>outputs/conversion.lock
flock -n 8
trap 'echo "$(date -u) conversion exit=$?"' EXIT
if ! test -s outputs/stage0/collection.json; then
    exec 9< /data2/primus-baseline/loop-v2/locks/global_gpu1.lock
    flock -n 9
    CUDA_VISIBLE_DEVICES=1 "$P" -B -u src/study_runtime.py collect
    exec 9<&-
fi
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 nice -n 5 "$P" -B -u src/study_runtime.py convert
