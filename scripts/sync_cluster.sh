#!/usr/bin/env bash
# Unified multi-server code & metrics manager for A6000s (2x96G) and 4090s (4x48G).
# Safety: NEVER passes --delete on remote project roots and NEVER syncs weights/data.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
A6000S_HOST="${A6000S_HOST:-A6000s}"
A6000S_DIR="${A6000S_DIR:-/home/root123/ddw/primus-baseline}"
S4090_HOST="${S4090_HOST:-4090s}"
S4090_DIR="${S4090_DIR:-/data/ddw/primus-baseline}"

COMMON_EXCLUDES=(
  "--exclude=.git/"
  "--exclude=.aris/"
  "--exclude=__pycache__/"
  "--exclude=*.pyc"
  "--exclude=.DS_Store"
  "--exclude=._*"
  "--exclude=*.pt"
  "--exclude=*.pth"
  "--exclude=*.safetensors"
  "--exclude=*.npz"
  "--exclude=*.npy"
  "--exclude=*.b2nd"
  "--exclude=*.nii.gz"
)

usage() {
  cat <<'EOF'
Usage:
  ./scripts/sync_cluster.sh status              # Check GPUs & disk space on A6000s + 4090s
  ./scripts/sync_cluster.sh push [A6000s|4090s|all]  # Push clean code/scripts to server(s)
  ./scripts/sync_cluster.sh pull-metrics        # Pull lightweight JSON/MD metrics to outputs/engineer/
EOF
}

check_status() {
  echo "=== [Server 1: ${A6000S_HOST} (${A6000S_DIR})] ==="
  ssh -o ConnectTimeout=5 "${A6000S_HOST}" "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader && df -h / /data2" || echo "  (${A6000S_HOST} unreachable)"
  echo ""
  echo "=== [Server 2: ${S4090_HOST} (${S4090_DIR})] ==="
  ssh -o ConnectTimeout=5 "${S4090_HOST}" "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader && df -h /data" || echo "  (${S4090_HOST} currently unreachable)"
}

push_to_host() {
  local host="$1"
  local rdir="$2"
  echo ">>> Syncing code to ${host}:${rdir} ..."
  ssh "${host}" "mkdir -p '${rdir}/trainers' '${rdir}/experiments/loop-v2' '${rdir}/experiments/score-audit' '${rdir}/scripts'"
  rsync -av "${COMMON_EXCLUDES[@]}" \
    "${REPO_ROOT}/prepare.py" \
    "${REPO_ROOT}/run.py" \
    "${REPO_ROOT}/run.sh" \
    "${REPO_ROOT}/setup_env.sh" \
    "${REPO_ROOT}/bench.py" \
    "${REPO_ROOT}/report.py" \
    "${host}:${rdir}/"
  rsync -av "${COMMON_EXCLUDES[@]}" "${REPO_ROOT}/trainers/" "${host}:${rdir}/trainers/"
  rsync -av "${COMMON_EXCLUDES[@]}" "${REPO_ROOT}/experiments/loop-v2/" "${host}:${rdir}/experiments/loop-v2/"
  rsync -av "${COMMON_EXCLUDES[@]}" "${REPO_ROOT}/experiments/score-audit/" "${host}:${rdir}/experiments/score-audit/"
  rsync -av "${COMMON_EXCLUDES[@]}" "${REPO_ROOT}/scripts/" "${host}:${rdir}/scripts/"
  echo ">>> Done syncing to ${host}:${rdir}."
}

pull_metrics() {
  mkdir -p "${REPO_ROOT}/outputs/engineer/com-loop" "${REPO_ROOT}/outputs/engineer/com-loop-stagec"
  echo ">>> Pulling lightweight JSON metrics from ${A6000S_HOST} ..."
  rsync -av --include='*.json' --exclude='*' \
    "${A6000S_HOST}:/data2/primus-baseline/loop-v2/com_loop/" \
    "${REPO_ROOT}/outputs/engineer/com-loop/" || true
  rsync -av --include='*.json' --exclude='*' \
    "${A6000S_HOST}:/data2/primus-baseline/loop-v2/nnunet_stagec/" \
    "${REPO_ROOT}/outputs/engineer/com-loop-stagec/" || true
  if ssh "${S4090_HOST}" "test -d /data/ddw/primus-data/loop-v2/nnunet_stagec" 2>/dev/null; then
    mkdir -p "${REPO_ROOT}/outputs/engineer/com-loop-stagec-4090s"
    echo ">>> Pulling lightweight JSON metrics from ${S4090_HOST} ..."
    rsync -av --include='*.json' --exclude='*' \
      "${S4090_HOST}:/data/ddw/primus-data/loop-v2/nnunet_stagec/" \
      "${REPO_ROOT}/outputs/engineer/com-loop-stagec-4090s/" || true
  fi
}

cmd="${1:-status}"
case "${cmd}" in
  status)
    check_status
    ;;
  push)
    target="${2:-all}"
    case "${target}" in
      A6000s) push_to_host "${A6000S_HOST}" "${A6000S_DIR}" ;;
      4090s)  push_to_host "${S4090_HOST}" "${S4090_DIR}" ;;
      all)
        push_to_host "${A6000S_HOST}" "${A6000S_DIR}"
        push_to_host "${S4090_HOST}" "${S4090_DIR}"
        ;;
      *) usage; exit 1 ;;
    esac
    ;;
  pull-metrics)
    pull_metrics
    ;;
  *)
    usage
    exit 1
    ;;
esac
