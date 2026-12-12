#!/usr/bin/env bash
# Run from the 4090s Git checkout. Pass the manifest SHA reported by clean_transfer.py.
set -euo pipefail
cd /data/ddw/medical
scripts="$PWD/experiments/loop-v2/com_loop_clean"
data=/data/ddw/medical_data
clean="$data/loop-v2/com_loop_clean"
out="$data/loop-v2/nnunet_stagec_clean"
reference="$data/loop-v2/nnunet_stagec/reference"
python="$PWD/.conda/envs/primus/bin/python"
manifest_sha=${1:?usage: bash launch_4090.sh MANIFEST_SHA256}
export CUDA_VISIBLE_DEVICES=GPU-d0550b2a-2978-fa35-2377-0286cd174eec
export PATH="$PWD/.conda/envs/primus/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export TMPDIR="$clean/tmp" XDG_CACHE_HOME="$clean/cache" TORCH_HOME="$clean/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$clean/cache/inductor" CUDA_CACHE_PATH="$clean/cache/cuda"
export HF_HOME="$clean/hf" HF_HUB_OFFLINE=1
export nnUNet_preprocessed="$out/nnUNet_preprocessed" nnUNet_results="$out/nnUNet_results" nnUNet_raw="$out/nnUNet_raw"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$HF_HOME"
exec 9>"$clean/launch_4090.lock"
flock -n 9
test -z "$(git status --short)"
git rev-parse HEAD
test -f "$scripts/clean_seg.py"
test -f "$nnUNet_preprocessed/Dataset006_Lung/COLIPRIPlans.json"
for key in Lung_step1 Lung_step20 Lung_epoch15 Lung_S0_150ep LUNG_150EP_NATIVE_BENCHMARK; do
  test -s "$reference/$key.json"
done
test ! -e "$out/campaign_clean.json"
test ! -e "$clean/STAGE_D1_CLEAN_NODULE_BENCHMARK.json"
check_gpu() {
  local row
  row=$(nvidia-smi -i 3 --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
  echo "$row"
  awk -F ', ' -v uuid="$CUDA_VISIBLE_DEVICES" \
    '($1==uuid && $2~/^[0-9]+$/ && $2+0>=38000 && $3~/^[0-9]+$/ && $3+0<10){ok=1} END{exit !ok}' <<< "$row"
}
check_gpu
echo "D1 clean start $(date -Is)"
"$python" -B -u "$scripts/clean_nodule.py" --data "$data" --manifest-sha256 "$manifest_sha"
sha4=$("$python" -B - "$clean" <<'PY'
import json,sys
from pathlib import Path
base=Path(sys.argv[1])
assert json.loads((base/"STAGE_D1_CLEAN_NODULE_BENCHMARK.json").read_bytes())["status"]=="complete"
print(json.loads((base/"clean_weights.json").read_bytes())["arms"]["H_4x3_clean"]["sha256"])
PY
)
sleep 2
check_gpu
echo "Lung H_4x3_clean start $(date -Is)"
exec "$python" -B -u "$scripts/clean_seg.py" --root "$PWD" --out "$out" --reference "$reference" \
  --mode lung4 --gpu 3 --uuid "$CUDA_VISIBLE_DEVICES" --sha4 "$sha4" \
  --budget 36000 --mem-fraction 0.88 --min-free 38000
