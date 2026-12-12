#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == parallel ]]; then
    shift
    exec "$project_dir/.conda/envs/primus/bin/python" "$project_dir/experiments/schedule_baseline.py" "$@"
fi
export PRIMUS_DATA_ROOT=${PRIMUS_DATA_ROOT:-/data2/primus-baseline}
export PRIMUS_NUM_GPUS=${PRIMUS_NUM_GPUS:-1}
export nnUNet_raw="$PRIMUS_DATA_ROOT/nnUNet_raw"
export nnUNet_preprocessed=${nnUNet_preprocessed:-"$PRIMUS_DATA_ROOT/nnUNet_preprocessed"}
if [[ -n ${PRIMUS_SEED:-} ]]; then
    if [[ ! $PRIMUS_SEED =~ ^(0|[1-9][0-9]{0,9})$ ]] || (( PRIMUS_SEED > 4294967295 )); then
        echo 'PRIMUS_SEED 必须为 0 至 4294967295 的整数' >&2
        exit 2
    fi
    export nnUNet_results="${nnUNet_results:-$PRIMUS_DATA_ROOT}/baseline-s$PRIMUS_SEED/nnUNet_results"
else
    export nnUNet_results=${nnUNet_results:-"$PRIMUS_DATA_ROOT/nnUNet_results"}
fi
export nnUNet_extTrainer="$project_dir/trainers"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
primus_bin="$project_dir/.conda/envs/primus/bin"
export PATH="$primus_bin:$PATH"

case $PRIMUS_NUM_GPUS in
    1) default_devices=0 ;;
    2) default_devices=0,1 ;;
    *) echo 'PRIMUS_NUM_GPUS 必须为 1 或 2' >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$default_devices}

baseline_fold="Dataset220_KiTS2023/COLIPRIPrimusTrainer__COLIPRIPlans__3d_fullres/fold_0"
run_dir="$nnUNet_results/$baseline_fold"
trainer_command=(
    "$primus_bin/nnUNetv2_train_pretrained" 220 3d_fullres 0
    -p COLIPRIPlans -tr COLIPRIPrimusTrainer -num_gpus "$PRIMUS_NUM_GPUS"
)

driver_argv=(bash "$0" "$@")
run_timed() {
    local phase=$1
    shift
    local stamp phase_dir status=0
    stamp=$(date -u +%Y%m%dT%H%M%S.%NZ)
    phase_dir="$run_dir/timing/$phase/$stamp-$$"
    mkdir -p "$phase_dir"
    "$primus_bin/python" - "$#" "$@" "${driver_argv[@]}" > "$phase_dir/command.json" <<'PY'
import json
import os
import sys

n = int(sys.argv[1])
print(json.dumps({"cwd": os.getcwd(), "argv": sys.argv[2:2 + n], "driver_argv": sys.argv[2 + n:]}))
PY
    printf '%s\n' \
        "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" \
        "CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER" \
        "PRIMUS_NUM_GPUS=$PRIMUS_NUM_GPUS" \
        "PRIMUS_SEED=${PRIMUS_SEED:-}" \
        "PRIMUS_SCHEDULER_ATTEMPT=${PRIMUS_SCHEDULER_ATTEMPT:-}" \
        "PRIMUS_DATA_ROOT=$PRIMUS_DATA_ROOT" \
        "nnUNet_results=$nnUNet_results" \
        "nnUNet_raw=$nnUNet_raw" \
        "nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-}" \
        "OMP_NUM_THREADS=${OMP_NUM_THREADS:-}" \
        "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-}" \
        "MKL_NUM_THREADS=${MKL_NUM_THREADS:-}" \
        "nnUNet_compile=${nnUNet_compile:-}" \
        "nnUNet_preprocessed=$nnUNet_preprocessed" \
        "TORCHINDUCTOR_MAX_AUTOTUNE=${TORCHINDUCTOR_MAX_AUTOTUNE:-}" \
        "TORCHINDUCTOR_CUDAGRAPHS=${TORCHINDUCTOR_CUDAGRAPHS:-}" \
        "NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-}" \
        "PRIMUS_DEFER_VALIDATION=${PRIMUS_DEFER_VALIDATION:-0}" > "$phase_dir/config"

    if [[ $phase == train ]]; then
        local resume=0 arg
        for arg in "$@"; do
            if [[ $arg == --c ]]; then
                resume=1
            fi
        done
        printf '%s\n' "$resume" > "$phase_dir/resume.txt"
    fi

    LC_NUMERIC=C /usr/bin/time -q -f '%e' -o "$phase_dir/wall_seconds.txt" \
        "$@" 2>&1 | tee "$phase_dir/console.log" || status=$?
    printf '%s\n' "$status" > "$phase_dir/exit_status.txt"
    return "$status"
}

if [[ ${1:-} != train ]]; then
    unset PRIMUS_DEFER_VALIDATION
fi

training_fold() {
    "$primus_bin/python" - "$@" <<'PY'
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("-p", default="COLIPRIPlans")
parser.add_argument("-tr", default="COLIPRIPrimusTrainer")
parser.add_argument("--from_scratch", action="store_true")
args, _ = parser.parse_known_args()
dataset_dir = Path(os.environ["nnUNet_preprocessed"]) / "Dataset220_KiTS2023"
plans = json.loads((dataset_dir / f"{args.p}.json").read_text())
name = plans["plans_name"] + ("__from_scratch" if args.from_scratch else "")
print(Path(plans["dataset_name"]) / f"{args.tr}__{name}__3d_fullres" / "fold_0")
PY
}

check_training_target() {
    local resume=0 arg checkpoint
    for arg in "$@"; do
        case $arg in
            --c) resume=1 ;;
            --val) return 0 ;;
        esac
    done
    if [[ -z ${PRIMUS_SEED:-} && $resume == 0 ]]; then
        return 0
    fi
    if [[ -n ${PRIMUS_SEED:-} ]]; then
        mkdir -p "$run_dir"
        exec {training_lock}<"$run_dir"
        if ! flock -n "$training_lock"; then
            echo "另一个训练进程已锁定 $run_dir" >&2
            return 2
        fi
    fi
    # nnU-Net selects final first, then the later epoch of latest and best.
    # Leave selection and format resolution to its checkpoint reader.
    for checkpoint in "$run_dir"/checkpoint_{final,latest,best}.{safetensors,pth}; do
        if [[ -f $checkpoint ]]; then
            if [[ $resume == 0 ]]; then
                echo "该种子已有 checkpoint，续训请使用原命令加 --c，独立重跑请指定新的结果父目录：$run_dir" >&2
                return 2
            fi
            return 0
        fi
    done
    if [[ $resume == 1 ]]; then
        echo "缺少续训 checkpoint，请核对结果目录。若从头训练，请去掉 --c：$run_dir" >&2
        return 2
    fi
}

case ${1:-} in
    reproduce|train|validate)
        for arg in "${@:2}"; do
            if [[ $arg == --help || $arg == -h ]]; then
                exec "${trainer_command[@]}" --help
            fi
            if [[ $arg == --val_* && --val_best == "$arg"* ]]; then
                echo 'fold 0 的 validation 目录保存 final checkpoint 的预测；--val_best 会覆盖它。' >&2
                exit 2
            fi
        done
        fold=$(training_fold "${@:2}")
        if [[ $1 == reproduce && $fold != "$baseline_fold" ]]; then
            echo "reproduce 只评估基线 $baseline_fold。其他模型请使用 train 和 validate：$fold" >&2
            exit 2
        fi
        run_dir="$nnUNet_results/$fold"
        ;;
esac

if [[ ${1:-} == train || ${1:-} == reproduce ]]; then
    check_training_target "${@:2}"
fi

case ${1:-} in
    reproduce)
        shift
        mkdir -p "$run_dir/timing"
        stamp=$(date -u +%Y%m%dT%H%M%S.%NZ)
        nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu \
            --format=csv,nounits -l 5 > "$run_dir/timing/gpu-$stamp.csv" &
        monitor=$!
        trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
        run_timed train "${trainer_command[@]}" "$@"
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        trap - EXIT
        if [[ -n ${PRIMUS_SCHEDULER_DIR:-} && ${PRIMUS_SCHEDULER_DIR##*/} == "${PRIMUS_SCHEDULER_ATTEMPT:-}" ]]; then
            date +%s.%N > "$PRIMUS_SCHEDULER_DIR/gpu-end.tmp"
            mv -- "$PRIMUS_SCHEDULER_DIR/gpu-end.tmp" "$PRIMUS_SCHEDULER_DIR/gpu-end.txt"
        fi
        run_timed evaluate "$primus_bin/python" "$project_dir/run.py" evaluate --validation
        report="$nnUNet_results/fold0_report.json"
        "$primus_bin/python" "$project_dir/report.py" > "$report.tmp.$$"
        mv -- "$report.tmp.$$" "$report"
        printf '%s\n' "$report"
        ;;
    train|validate)
        phase=$1
        shift
        if [[ $phase == validate ]]; then
            trainer_command+=(--val)
        fi
        run_timed "$phase" "${trainer_command[@]}" "$@"
        ;;
    bench)
        shift
        if [[ $PRIMUS_NUM_GPUS == 1 ]]; then
            exec "$primus_bin/python" "$project_dir/bench.py" "$@"
        fi
        exec "$primus_bin/torchrun" --standalone --nproc-per-node="$PRIMUS_NUM_GPUS" "$project_dir/bench.py" "$@"
        ;;
    report)
        shift
        exec "$primus_bin/python" "$project_dir/report.py" "$@"
        ;;
    smoke|predict|evaluate)
        if [[ $1 == evaluate && ${2:-} == --validation ]]; then
            run_timed evaluate "$primus_bin/python" "$project_dir/run.py" "$@"
            exit
        fi
        exec "$primus_bin/python" "$project_dir/run.py" "$@"
        ;;
    *)
        echo '用法：bash run.sh {smoke|bench|parallel|reproduce|train|validate|predict|evaluate|report}' >&2
        exit 2
        ;;
esac; exit
