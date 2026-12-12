#!/usr/bin/env bash
# Unified Git-based multi-server cluster manager for A6000s (2x96G), 4090s (4x48G), and 3090 (2x24G).
# Code is managed strictly via Git (https://github.com/yuelengqianshan4/medical.git);
# environments are managed via Conda (scripts/bootstrap_conda_env.sh);
# only lightweight JSON/MD metrics are pulled back locally.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GIT_URL="${GIT_URL:-https://github.com/yuelengqianshan4/medical.git}"

A6000S_HOST="${A6000S_HOST:-A6000s}"
A6000S_DIR="${A6000S_DIR:-/home/root123/ddw/primus-baseline}"

S4090_HOST="${S4090_HOST:-4090s}"
S4090_DIR="${S4090_DIR:-/data/ddw/medical}"

S3090_HOST="${S3090_HOST:-192.168.164.199}"
S3090_DIR="${S3090_DIR:-/home/sse3090/ddw/medical}"

usage() {
  cat <<'EOF'
Usage:
  ./scripts/sync_cluster.sh status                      # Check GPUs & disk space across A6000s, 4090s, 3090
  ./scripts/sync_cluster.sh git-sync [3090|4090s|all]   # git clone / git pull --ff-only on remote server(s)
  ./scripts/sync_cluster.sh pull-metrics                # Pull lightweight JSON metrics back to outputs/engineer/
EOF
}

check_status() {
  echo "=== [Server 1: ${A6000S_HOST} (${A6000S_DIR})] ==="
  ssh -o ConnectTimeout=10 "${A6000S_HOST}" "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader && df -h / /data2" || echo "  (${A6000S_HOST} unreachable)"
  echo ""
  echo "=== [Server 2: ${S4090_HOST} (${S4090_DIR})] ==="
  ssh -o ConnectTimeout=25 "${S4090_HOST}" "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader && df -h /data" || echo "  (${S4090_HOST} unreachable)"
  echo ""
  echo "=== [Server 3: ${S3090_HOST} (${S3090_DIR})] ==="
  ssh -o ConnectTimeout=15 "${S3090_HOST}" "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader && df -h /mnt/data4T /mnt/data4T-2" || echo "  (${S3090_HOST} unreachable)"
}

git_sync_host() {
  local host="$1"
  local rdir="$2"
  echo ">>> Git syncing ${host}:${rdir} from ${GIT_URL} ..."
  ssh -o ConnectTimeout=25 "${host}" "
    set -euo pipefail
    mkdir -p \"\$(dirname '${rdir}')\"
    if [ ! -d '${rdir}/.git' ]; then
      git clone '${GIT_URL}' '${rdir}'
    else
      cd '${rdir}'
      git fetch origin main
      git checkout main
      git pull --ff-only origin main
    fi
    git -C '${rdir}' rev-parse --short HEAD
  "
}

pull_metrics() {
  mkdir -p "${REPO_ROOT}/outputs/engineer/com-loop" "${REPO_ROOT}/outputs/engineer/com-loop-stagec" "${REPO_ROOT}/outputs/engineer/com-loop-staged"
  rsync -av --include='*.json' --exclude='*' \
    "${A6000S_HOST}:/data2/primus-baseline/loop-v2/nnunet_stagec/" \
    "${REPO_ROOT}/outputs/engineer/com-loop-stagec/" || true
  rsync -av --include='*.json' --exclude='*' \
    "${S3090_HOST}:/home/sse3090/ddw/medical_data/loop-v2/nnunet_stagec/" \
    "${REPO_ROOT}/outputs/engineer/com-loop-stagec/" || true
  rsync -av --include='*.json' --exclude='*' \
    "${S4090_HOST}:/data/ddw/medical_data/loop-v2/staged/" \
    "${REPO_ROOT}/outputs/engineer/com-loop-staged/" || true
}

cmd="${1:-status}"
case "${cmd}" in
  status)
    check_status
    ;;
  git-sync)
    target="${2:-all}"
    case "${target}" in
      3090)  git_sync_host "${S3090_HOST}" "${S3090_DIR}" ;;
      4090s) git_sync_host "${S4090_HOST}" "${S4090_DIR}" ;;
      all)
        git_sync_host "${S3090_HOST}" "${S3090_DIR}"
        git_sync_host "${S4090_HOST}" "${S4090_DIR}"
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
