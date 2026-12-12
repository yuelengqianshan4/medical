#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/runtime.sh"

exec 9<"$OUT/../locks/global_gpu1.lock"
flock -n 9 || { echo 'GPU 1 lock held'; exit 2; }
if ! test -f "$OUT/split_disjointness_audit.json"; then "$PY" -Bu folddata.py; fi
"$PY" -Bu unit_clean.py
if ! test -e "$OUT/start_epoch"; then date +%s > "$OUT/start_epoch"; fi
export COM_END=$(( $(cat "$OUT/start_epoch") + 6000 ))
export CUDA_VISIBLE_DEVICES="$COM_UUID" NVIDIA_VISIBLE_DEVICES="$COM_UUID"
run_stage(){
    local available=$((COM_END - $(date +%s) - 6))
    if ((available < 15)); then echo 'Time limit'; exit 124; fi
    timeout -k 4s "${available}s" "$PY" -B -u "$1"
}
date -u
run_stage prepare_clean.py
sleep 2
run_stage train_clean.py
date -u
