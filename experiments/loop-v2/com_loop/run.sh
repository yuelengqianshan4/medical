#!/usr/bin/env bash
set -euo pipefail
source runtime.sh
exec >>"$OUT/logs/phase_r2.log" 2>&1
exec 9<"$OUT/../locks/global_gpu1.lock"
flock -n 9 || { echo 'GPU 1 lock held'; exit 2; }
if ! test -e "$OUT/start_epoch"; then date +%s > "$OUT/start_epoch"; fi
export COM_END=$(( $(cat "$OUT/start_epoch") + 6000 ))
export CUDA_VISIBLE_DEVICES="$COM_UUID" NVIDIA_VISIBLE_DEVICES="$COM_UUID"
run_stage(){
    local available=$((COM_END - $(date +%s) - 6))
    if ((available < 15)); then echo 'Time limit'; exit 124; fi
    timeout -k 4s "${available}s" "$PY" -B -u "$1"
}
date -u
run_stage stage_a_b1.py
run_stage stage_b2_b3.py
date -u
