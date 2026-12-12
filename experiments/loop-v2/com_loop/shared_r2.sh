#!/usr/bin/env bash
set -euo pipefail
source runtime.sh
exec >>"$OUT/logs/phase_r2.log" 2>&1
export COM_END=$(( $(cat "$OUT/start_epoch") + 6000 ))
exec 9<"$OUT/../locks/global_gpu1.lock"
flock -n 9 || exit 2
export CUDA_VISIBLE_DEVICES="$COM_UUID" NVIDIA_VISIBLE_DEVICES="$COM_UUID"
left=$((COM_END - $(date +%s) - 6))
test "$left" -gt 15
if [[ "$1" == B3 ]]; then file=b3_primary.py; elif [[ "$1" == B2b ]]; then file=b2b_control.py; else exit 1; fi
timeout -k 4s "${left}s" "$PY" -B -u "$file"
