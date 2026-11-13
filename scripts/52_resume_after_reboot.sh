#!/usr/bin/env bash
# 断电/重启后恢复全量结构识别：已在跑则不重复启动。
set -euo pipefail

REPO=/home/ai4e-hermes/ai4ellm
OUT=/home/ai4e-hermes/corpus/structured-full-20261105
PY="$REPO/.venv-paddle/bin/python"
PIDFILE="$REPO/runs/2026-11-05-structure-full-pids.txt"
mkdir -p "$OUT"

start_worker() {
  local idx=$1 gpu=$2 log=$3
  if pgrep -f "51_structure_full.py --shard-index ${idx} --num-shards 2" >/dev/null; then
    echo "worker ${idx} already running"
    return
  fi
  CUDA_VISIBLE_DEVICES=$gpu setsid nohup "$PY" "$REPO/scripts/51_structure_full.py" \
    --shard-index "$idx" --num-shards 2 --out "$OUT" \
    >>"$log" 2>&1 </dev/null &
  echo "worker ${idx} gpu ${gpu} pid $!" | tee -a "$PIDFILE"
}

start_worker 0 2 "$REPO/runs/2026-11-05-structure-full-s0.log"
start_worker 1 3 "$REPO/runs/2026-11-05-structure-full-s1.log"

echo "done_pages=$(find "$OUT" -name '*.done' 2>/dev/null | wc -l) / 555471"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "logs: $REPO/runs/2026-11-05-structure-full-s0.log"
echo "      $REPO/runs/2026-11-05-structure-full-s1.log"
