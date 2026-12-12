#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/conversion/runtime.sh"
exec 9<"$OUT/../locks/global_gpu1.lock"
flock -n 9
export COM_END=$(( $(cat "$OUT/start_epoch") + 6000 ))
archive="$OUT/interrupted/$(date +%s)"
mkdir -p "$archive"
cp "$OUT"/{unit_tests,campaign,stage_b_protocol,stage_b_train_telemetry}.json "$archive/"
for name in F_6x2 H_4x3; do
    if [[ -e "$OUT/${name}_best.pt" && ! -e "$OUT/$name.pt" ]]; then
        ln "$OUT/${name}_best.pt" "$archive/"
    fi
done
"$PY" -Bu unit_clean.py
cmp <("$PY" -Bc 'import folddata as f; print(f.read(f.OUT/"unit_tests.json")["clean_code"])') <("$PY" -Bc "import json;print(json.load(open('$archive/unit_tests.json'))['clean_code'])")
sha256sum "$here"/recover_clean.{py,sh}
idle=0
while (( idle < 3 )); do
    (( COM_END > $(date +%s) + 10 ))
    dev=00000000:B8:00.0
    procs=$(nvidia-smi -i "$dev" --query-compute-apps=pid --format=csv,noheader)
    info=$(nvidia-smi -i "$dev" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    echo "$(date -u)" "$info" "$procs"
    if [[ -z "$procs" ]] && awk -F ', ' -v uuid="$COM_UUID" '$1==uuid && $2+0<2000 && $3+0==0 {ok=1}END{exit !ok}' <<< "$info"; then
        idle=$((idle+1))
    else
        idle=0
    fi
    sleep 3
done
export CUDA_VISIBLE_DEVICES="$COM_UUID" NVIDIA_VISIBLE_DEVICES="$COM_UUID"
timeout -k 4s "$((COM_END-$(date +%s)-6))s" "$PY" -Bu "$here/recover_clean.py"
