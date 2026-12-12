#!/usr/bin/env bash
set -euo pipefail
source runtime.sh
exec >>"$OUT/logs/phase_r2.log" 2>&1
epoch=$(cat "$OUT/start_epoch")
exec 9<"$OUT/../locks/global_gpu1.lock"
flock -n 9 || exit 2
export COM_END=$("$PY" -B - <<'PY'
import json,os,pathlib,math,shutil,time
root=pathlib.Path(os.environ['OUT'])
def read(n):return json.loads((root/(n+'.json')).read_bytes())
start=int((root/'start_epoch').read_text())
prev=read('campaign_r2_interrupted')
assert prev['deadline']==start+6000 and prev['status']=='stopped'
gap=read('campaign_B3')['start']-(prev['deadline']-prev['remaining_s'])
# Exclude only the single proven non-running interval, less a 30 s safety margin.
idle=max(0,math.floor(gap)-30)
end=min(start+6300,start+6000+idle)
assert 300<=idle and end-time.time()>10
assert read('stage_b_train_telemetry')['arms']['G16']['endpoint_step']==500
assert not ('G16' in read('CTRATE_COM_LOOP_BENCHMARK')['model_rows'] and 'G16' in read('NODULE_COM_LOOP_BENCHMARK')['models'])
for n in ('campaign_B2b','gpu_history_B2b','g16_evaluation'):
 f=root/(n+'_training.json')
 assert not f.exists()
 shutil.copy2(root/(n+'.json'),f)
out=dict(start_epoch=start,wall_deadline=end,observed_idle_s=gap,idle_credited_s=idle,upper_gpu_seconds=end-start-idle,max_wall_s=6300,phase="G16 endpoint evaluation only")
(root/'r2_budget_accounting.json').write_text(json.dumps(out,indent=2))
print(end)
PY
)
test -n "$COM_END"
export CUDA_VISIBLE_DEVICES="$COM_UUID" NVIDIA_VISIBLE_DEVICES="$COM_UUID"
left=$((COM_END - $(date +%s) - 6))
test "$left" -gt 5
timeout -k 4s "${left}s" "$PY" -B -u finish_eval.py
