#!/usr/bin/env bash
# Usage: bash finish_4090.sh <full-manifest SHA256>. Stdout contains the detached PID.
# Return 75 only for pending shards, a held launch lock, or a busy GPU.
set -euo pipefail
cd /data/ddw/medical
export ROOT="$PWD" DATA=/data/ddw/medical_data
export CLEAN="$DATA/loop-v2/com_loop_clean" OUT="$DATA/loop-v2/nnunet_stagec_clean"
export REF="$DATA/loop-v2/nnunet_stagec/reference"
export PORT="$ROOT/experiments/loop-v2/com_loop_clean"
export PYTHON="$PWD/.conda/envs/primus/bin/python"
export PATH="$PWD/.conda/envs/primus/bin:$PATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_HOME="$CLEAN/hf"
export TMPDIR="$CLEAN/tmp" XDG_CACHE_HOME="$CLEAN/cache" TORCH_HOME="$CLEAN/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$CLEAN/cache/inductor" CUDA_CACHE_PATH="$CLEAN/cache/cuda"
export nnUNet_preprocessed="$OUT/nnUNet_preprocessed" nnUNet_results="$OUT/nnUNet_results" nnUNet_raw="$OUT/nnUNet_raw"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$HF_HOME" "$nnUNet_results" "$nnUNet_raw"
export GPU=GPU-d0550b2a-2978-fa35-2377-0286cd174eec

admissible() {
    awk -F ', ' -v uuid="$GPU" \
        '($1==uuid && $2~/^[0-9]+$/ && $2+0>=38000 && $3~/^[0-9]+$/ && $3+0<10){ok=1} END{exit !ok}' <<< "$1"
}
check_env() {
    test -x "$PYTHON"
    test -s "$PORT/clean_shards.py" && test -s "$PORT/clean_seg.py" || return 1
    test -s "$nnUNet_preprocessed/Dataset006_Lung/COLIPRIPlans.json"
    for key in Lung_step1 Lung_step20 Lung_epoch15 Lung_S0_150ep LUNG_150EP_NATIVE_BENCHMARK; do
        test -s "$REF/$key.json"
    done
    test -z "$(git status --short)"
}
[[ $# == 1 ]] || exit 2
if [[ $1 == --check-env ]]; then
    check_env
    admissible "$GPU, 38000, 9"
    if admissible "$GPU, 37999, 0" || admissible "$GPU, 48496, 10" || admissible "other, 48496, 0"; then exit 1; fi
    "$PYTHON" -B "$PORT/clean_seg_test.py" --reference "$REF"
    nvidia-smi -i 3 --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits
    exit 0
fi
digest=$1
[[ $digest =~ ^[a-f0-9]{64}$ ]] || exit 2
exec 8>"$CLEAN/finish_dispatch.lock"
flock -w 15 -E 75 8
receipt="$CLEAN/finish_4090.pid"
if [[ -s $receipt ]]; then
    read -r pid previous < "$receipt"
    [[ $digest == "$previous" && $pid =~ ^[0-9]+$ ]] || exit 1
    if [[ -r /proc/$pid/cmdline ]]; then
        cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline")
        if [[ $cmd == *"$PORT/clean_shards.py finish --manifest-sha256 $digest"* ||
              $cmd == *"$PORT/clean_seg.py --root $ROOT"*'--mode lung4 '* ]]; then
            echo "$pid"
            exit 0
        fi
    fi
    echo "The recorded job $pid exited. Inspect $CLEAN/d1-shards-finish-*.log" >&2
    exit 1
fi
[[ -s $CLEAN/nodule_shards/first_nine.json ]] || exit 75
exec 9>"$CLEAN/launch_4090.lock"
flock -n -E 75 9
check_env
test ! -e "$OUT/campaign_clean.json"
test ! -e "$CLEAN/STAGE_D1_CLEAN_NODULE_BENCHMARK.json"
"$PYTHON" -B - "$digest" <<'PY'
import os, sys, json
from pathlib import Path
sys.path.insert(0,os.environ["PORT"])
import clean_shards as s
early=s.read_manifest(s.EARLY,s.H6_RECEIPT)
full=s.read_manifest(s.OUT,sys.argv[1])
assert all(early[k]==full[k] for k in ("patients_sha256","b1_sha256","audit_sha256"))
assert early["arms"]["H_6x2_clean"]==full["arms"]["H_6x2_clean"]
for name in ("H_6x2_clean","H_4x3_clean"):
    spec=full["arms"][name]
    assert spec["path"]==name+".pt" and spec["step"]==500
    s.d1.verify_sha(s.OUT/spec["path"],spec["sha256"])
first=json.loads((s.SHARDS/"first_nine.json").read_bytes())
assert first["status"]=="complete" and len(first["shards"])==9
for seed in s.cn.STREAMS:
    for arm in s.cn.ARMS[:3]:
        key=f"seed{seed}_{arm}.json"
        shard=json.loads((s.SHARDS/key).read_bytes())
        assert s.checksum([shard["meta"],shard["result"]])==first["shards"][key]==shard["sha256"]
        assert shard["meta"]["driver_sha256"]==s.d1.verify_sha(Path(s.__file__))
PY
row=$(nvidia-smi -i 3 --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
pids=$(nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader,nounits)
echo "$row" >&2
[[ ${row%%,*} == "$GPU" ]] || exit 1
admissible "$row" && [[ -z $pids ]] || exit 75
export CUDA_VISIBLE_DEVICES="$GPU"
log="$CLEAN/d1-shards-finish-$(date +%Y%m%d%H%M%S).log"
nohup "$PYTHON" -B -u "$PORT/clean_shards.py" finish --manifest-sha256 "$digest" \
    8>&- > "$log" 2>&1 </dev/null &
pid=$!
printf '%s %s\n' "$pid" "$digest" > "$receipt.tmp"
mv "$receipt.tmp" "$receipt"
echo "$log" >&2
sleep 2
kill -0 "$pid"
echo "$pid"
