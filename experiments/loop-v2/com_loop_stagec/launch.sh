#!/usr/bin/env bash
set -euo pipefail
source runtime.sh
exec "$PY" -B -u native_queue.py >> "$OUT/logs/queue.log" 2>&1
