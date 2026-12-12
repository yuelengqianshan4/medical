#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
trainer=${1:?trainer class required}
seed=${2:?training seed required}
gpu=${3:?physical GPU UUID required}
seconds=${4:?wall budget in seconds required}
case "$trainer" in
    MirrorStreams|MirrorVolume)
        [[ $seed == historical && $# == 4 ]] || { echo "Expected $trainer historical GPU-UUID seconds" >&2; exit 2; }
        phase=pilot; budget=21600 ;;
    MirrorVolumeFull)
        [[ $seed == 17 && $# == 4 ]] || { echo "Expected MirrorVolumeFull 17 GPU-UUID seconds" >&2; exit 2; }
        phase=pilot; budget=21600 ;;
    MiddleInit)
        [[ $seed == 17 && $# == 4 ]] || { echo "Expected MiddleInit 17 GPU-UUID seconds" >&2; exit 2; }
        phase=pilot; budget=21600 ;;
    MiddleMirror)
        [[ $seed == 17 && $# == 4 && $seconds == 120 ]] || { echo "Expected MiddleMirror 17 GPU-UUID 120" >&2; exit 2; }
        phase=pilot; budget=21600 ;;
    HalfKV)
        [[ $seed == 17 && $# == 4 && $seconds == 240 && -s "$root/experiments/loop-audit/half-init.json" ]] || {
            echo "Expected HalfKV 17 GPU-UUID 240 and the completed half initialization selection" >&2; exit 2;
        }
        phase=pilot; budget=21600 ;;
    HalfKVVolume)
        [[ $seed == 17 && $# == 4 && $seconds == 360 ]] || { echo "Expected HalfKVVolume 17 GPU-UUID 360" >&2; exit 2; }
        phase=pilot; budget=21600 ;;
    RawVolumeFinal)
        [[ $seed == 17 && $# == 4 ]] || { echo "Expected RawVolumeFinal 17 GPU-UUID seconds" >&2; exit 2; }
        phase=full; budget=165600 ;;
    RawVolumeMiddle|RawVolumeHalf)
        [[ $seed == 17 && $# == 4 && $seconds == 900 ]] || { echo "Expected $trainer 17 GPU-UUID 900" >&2; exit 2; }
        phase=full; budget=165600 ;;
    GatedSkip16)
        [[ $seed == 17 && $# == 4 ]] || { echo "Expected GatedSkip16 17 GPU-UUID seconds" >&2; exit 2; }
        phase=full; budget=165600 ;;
    COLIPRIPilotBaseline|COLIPRILoopPilotTrainer|COLIPRIUntiedPilotTrainer|COLIPRIShallowPilotTrainer|COLIPRIGatedPilotTrainer|COLIPRIGatedUntiedPilotTrainer|COLIPRIMiddlePilotTrainer|COLIPRIMiddleUntiedPilotTrainer|COLIPRIMiddleShallowPilotTrainer)
        phase=pilot; budget=21600 ;;
    COLIPRILoopTrainer|COLIPRIUntiedTrainer|COLIPRIShallowTrainer|COLIPRIGatedTrainer|COLIPRIGatedUntiedTrainer|COLIPRIMiddleTrainer|COLIPRIMiddleUntiedTrainer|COLIPRIMiddleShallowTrainer)
        phase=full; budget=165600 ;;
    COLIPRIHalfPilotTrainer|COLIPRIHalfUntiedPilotTrainer|COLIPRIHalfShallowPilotTrainer)
        phase=pilot; budget=21600 ;;
    COLIPRIHalfTrainer|COLIPRIHalfUntiedTrainer|COLIPRIHalfShallowTrainer)
        phase=full; budget=165600 ;;
    *) echo "Unknown Loop experiment trainer: $trainer" >&2; exit 2 ;;
esac
for arg in "${@:5}"; do
    case "$arg" in
        --c|--npz) ;;
        *) echo "Unexpected phase-two training option: $arg (allowed: --c, --npz)" >&2; exit 2 ;;
    esac
done
[[ $seed == historical || $seed =~ ^(17|29|43)$ ]]
[[ $seed != historical || $trainer == MirrorStreams || $trainer == MirrorVolume ]]
[[ $seconds =~ ^[1-9][0-9]*$ && $seconds -gt 10 ]]
[[ $gpu == GPU-* && -s "$root/experiments/train-stats/provenance/freeze.json" ]]
export PRIMUS_DATA_ROOT=${PRIMUS_DATA_ROOT:-/data2/primus-baseline}
export PRIMUS_SEED="$seed" PRIMUS_NUM_GPUS=1 CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nnUNet_n_proc_DA=12
export nnUNet_results="$PRIMUS_DATA_ROOT/loop" nnUNet_preprocessed="$root/experiments/fold0-data"
if [[ $trainer == RawVolumeFinal && ! -s "$root/experiments/loop-full-h1.json" ]]; then
    echo "Expected a complete nine-run model selection" >&2; exit 2
fi
if [[ $trainer == GatedSkip16 ]]; then
    source_fold="$nnUNet_results/baseline-s17/nnUNet_results/Dataset220_KiTS2023/COLIPRIGatedTrainer__COLIPRIPlans__3d_fullres/fold_0"
    [[ -s "$source_fold/checkpoint_final.safetensors" && ! -e "$nnUNet_results/skip16-s17" ]] || {
        echo "Expected the full shared H2 checkpoint and a new skip16-s17 output directory" >&2; exit 2;
    }
fi
export PYTHONPATH="$root/trainers:$root${PYTHONPATH:+:$PYTHONPATH}"
export PRIMUS_CHECKPOINT_SPOOL=${PRIMUS_CHECKPOINT_SPOOL-/tmp}
unset PRIMUS_DEFER_VALIDATION
ledger="$nnUNet_results/attempts/$phase"
mkdir -p -- "$ledger"
exec {card_lock}>"$nnUNet_results/attempts/$gpu.lock"
flock -n "$card_lock" || { echo "GPU is reserved: $gpu" >&2; exit 1; }
apps=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z $apps ]] || { echo "GPU $gpu has active compute processes: $apps" >&2; exit 1; }
free_mib=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
((free_mib >= 16384)) || { echo "GPU $gpu has only $free_mib MiB free" >&2; exit 1; }
exec {budget_lock}>"$ledger/budget.lock"
flock "$budget_lock"
charge=0
for allocation in "$ledger"/*/limit; do
    [[ -f $allocation ]] || continue
    if [[ $trainer == HalfKVVolume && $allocation == "$ledger"/HalfKVVolume-s17-*/limit ]]; then
        echo "The HalfKVVolume allocation already exists" >&2; exit 1
    fi
    read -r reserved < "$allocation"
    elapsed="${allocation%/limit}/elapsed"
    if [[ -s $elapsed ]]; then
        read -r wall status < "$elapsed"
        reserved=$(( ${wall%.*} + 1 ))
    fi
    charge=$((charge + reserved))
done
((charge + seconds <= budget)) || { echo "$phase budget exhausted: $charge + $seconds > $budget" >&2; exit 1; }
run_name="$trainer-s$seed"
if [[ $seed == historical ]]; then run_name="$trainer-$seed"; fi
attempt="$ledger/$run_name-$(date -u +%Y%m%dT%H%M%S.%NZ)"
mkdir -- "$attempt"
printf '%s\n' "$gpu" > "$attempt/gpu"
printf '%s\n' "$PRIMUS_CHECKPOINT_SPOOL" > "$attempt/checkpoint-spool"
sources=(run.sh trainers/colipri_trainer.py trainers/pilot_trainer.py trainers/checkpoint_io.py experiments/run_loop.sh experiments/loop_protocol.md)
job=(bash "$root/run.sh" train -tr "$trainer" "${@:5}")
if [[ $seed == historical ]]; then
    unset PRIMUS_SEED
    sources=(experiments/run_loop.sh experiments/mirror_streams.py experiments/mirror_batch.py experiments/normalization_patches.py)
    job=("$root/.conda/envs/primus/bin/python" -B "$root/experiments/mirror_streams.py" gpu)
    if [[ $trainer == MirrorVolume ]]; then
        sources+=(experiments/mirror_volume.py)
        job=("$root/.conda/envs/primus/bin/python" -B "$root/experiments/mirror_volume.py")
    fi
elif [[ $trainer == MiddleInit ]]; then
    sources=(experiments/run_loop.sh experiments/middle_init.py experiments/middle_protocol.md experiments/pass-depth/cases.json experiments/relaxed-init/screen.py trainers/colipri_trainer.py)
    job=("$root/.conda/envs/primus/bin/python" -u -B -m experiments.middle_init)
elif [[ $trainer == MiddleMirror ]]; then
    sources=(experiments/run_loop.sh experiments/middle_mirror.py experiments/queue_middle_mirror.py
             experiments/mirror_streams.py experiments/mirror_batch.py experiments/normalization_patches.py
             experiments/normalization-patches/case_{00009,00180,00484}.json experiments/middle_protocol.md
             trainers/middle_trainer.py trainers/loop_trainer.py)
    job=("$root/.conda/envs/primus/bin/python" -u -B "$root/experiments/middle_mirror.py")
elif [[ $trainer == HalfKV ]]; then
    sources+=(experiments/half_kv_bench.py experiments/half_kv_attention.py experiments/queue_half_kv.py
              experiments/queue_half.py experiments/half_protocol.md experiments/loop-audit/half-init.json
              experiments/pass-depth/half_kv.py experiments/pass-depth/analyze.py experiments/pass-depth/cases.json
              trainers/half_trainer.py trainers/middle_trainer.py trainers/loop_trainer.py)
    job=("$root/.conda/envs/primus/bin/python" -u -B -m experiments.half_kv_bench)
elif [[ $trainer == HalfKVVolume ]]; then
    sources+=(experiments/half_kv_volume.py experiments/half_kv_attention.py experiments/mirror_batch.py
              experiments/normalization_patches.py experiments/half_protocol.md experiments/loop-audit/half-init.json
              experiments/train-stats/baseline-s17/validation_workload.json experiments/queue_half.py run.py
              trainers/half_trainer.py trainers/middle_trainer.py trainers/loop_trainer.py)
    job=("$root/.conda/envs/primus/bin/python" -u -B -m experiments.half_kv_volume gpu)
elif [[ $trainer == COLIPRIMiddle* ]]; then
    sources+=(trainers/loop_trainer.py trainers/middle_trainer.py experiments/middle_protocol.md experiments/loop-audit/middle-init.json)
elif [[ $trainer == COLIPRIHalf* ]]; then
    sources+=(trainers/loop_trainer.py trainers/middle_trainer.py trainers/half_trainer.py
              experiments/half_protocol.md experiments/loop-audit/half-init.json)
elif [[ $trainer == MirrorVolumeFull ]]; then
    sources=(experiments/run_loop.sh experiments/mirror_volume.py experiments/mirror_streams.py experiments/mirror_batch.py experiments/normalization_patches.py)
    job=("$root/.conda/envs/primus/bin/python" -B "$root/experiments/mirror_volume.py" --frozen-fold)
elif [[ $trainer == RawVolumeFinal ]]; then
    sources=(experiments/run_loop.sh experiments/loop-audit/raw_inference.py experiments/loop-full-h1.json)
    job=("$root/.conda/envs/primus/bin/python" -u -B "$root/experiments/loop-audit/raw_inference.py" --selected --device cuda)
elif [[ $trainer == RawVolumeMiddle || $trainer == RawVolumeHalf ]]; then
    selection=${PRIMUS_MIDDLE_SELECTION:?Expected locked middle selection}
    scheme=middle
    if [[ $trainer == RawVolumeHalf ]]; then scheme=half; fi
    case "$selection" in
        "$root/experiments/loop-$scheme-pilot.json"|"$root/experiments/loop-full-$scheme.json") ;;
        *) echo "Expected $scheme pilot or full selection under $root/experiments" >&2; exit 2 ;;
    esac
    sources=(experiments/run_loop.sh "experiments/${scheme}_protocol.md" experiments/queue_middle_raw.py
             experiments/loop-audit/raw_inference.py trainers/middle_trainer.py trainers/loop_trainer.py "${selection#"$root/"}")
    if [[ $scheme == half ]]; then sources+=(experiments/queue_half.py trainers/half_trainer.py); fi
    job=("$root/.conda/envs/primus/bin/python" -u -B "$root/experiments/loop-audit/raw_inference.py" --selection-file "$selection" --device cuda)
elif [[ $trainer == GatedSkip16 ]]; then
    sources+=(trainers/gated_loop_trainer.py experiments/gated_skip16.py experiments/gated-pass/training_protocol.md)
    job=("$root/.conda/envs/primus/bin/python" -B -m experiments.gated_skip16 "$nnUNet_results/skip16-s17")
elif [[ $trainer == COLIPRIGated* ]]; then
    sources+=(trainers/gated_loop_trainer.py experiments/gated-pass/training_protocol.md)
elif [[ $trainer != COLIPRIPilotBaseline ]]; then
    sources+=(trainers/loop_trainer.py)
fi
tar -czf "$attempt/launch-source.tar.gz" -C "$root" "${sources[@]}"
printf '%s\n' "$seconds" > "$attempt/limit"
flock -u "$budget_lock"
echo "$attempt"
nvidia-smi --id="$gpu" --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu --format=csv,nounits -l 5 > "$attempt/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
if LC_NUMERIC=C /usr/bin/time -q -f '%e %x' -o "$attempt/elapsed" \
    timeout --kill-after=5 "$((seconds - 5))" "${job[@]}" > "$attempt/log" 2>&1; then
    exit 0
else
    status=$?
    if [[ $trainer == HalfKV ]]; then
        "$root/.conda/envs/primus/bin/python" -B -m experiments.queue_half_kv --record-failure "$status" --attempt "$attempt"
    fi
    exit "$status"
fi
