#!/usr/bin/env bash
set -euo pipefail
source runtime.sh
exec >>"$OUT/logs/phase_r2.log" 2>&1
export COM_END=$(( $(cat "$OUT/start_epoch") + 6000 ))
exec 9<"$OUT/../locks/global_gpu1.lock"
while (( COM_END - $(date +%s) > 20 )); do
    pci=00000000:B8:00.0
    state=$(nvidia-smi -i "$pci" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    compute=$(nvidia-smi -i "$pci" --query-compute-apps=pid --format=csv,noheader)
    IFS=', ' read -r idx uuid used util <<< "$state"
    test "$idx" = 1 && test "$uuid" = "$COM_UUID" || exit 10
    echo "admission $(date -u +%T) $used $util pids=$compute"
    if [[ -z "$compute" && "$used" -lt 2000 && "$util" -eq 0 ]] && flock -n 9; then
        export CUDA_VISIBLE_DEVICES="$COM_UUID" NVIDIA_VISIBLE_DEVICES="$COM_UUID"
        left=$((COM_END - $(date +%s) - 6))
        timeout -k 4s "${left}s" "$PY" -B -u resume_r2.py
        exit $?
    fi
    sleep 13
done
exit 124
