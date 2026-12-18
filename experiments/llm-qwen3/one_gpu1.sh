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
export PATH="$ROOT/conda_env/bin:/usr/local/bin:/usr/bin:/bin"
test -s outputs/stage0/collection.json
exec 7>outputs/worker.lock
if ! flock -n 7; then
    flock 7
    sleep 4
fi
exec 9< /data2/primus-baseline/loop-v2/locks/global_gpu1.lock
flock -n 9 || { echo "GPU 1 lease unavailable"; exit 75; }
export CUDA_VISIBLE_DEVICES=1
if [ "$1" = overnight ]; then
    exec "$ROOT/conda_env/bin/python" -B -u src/overnight_worker.py "$2" "$3" "$4"
fi
exec "$ROOT/conda_env/bin/python" -B -u src/study_score.py "$1" "$2"
