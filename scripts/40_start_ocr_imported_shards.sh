#!/usr/bin/env bash
# 导入语料 OCR 多 shard 启动器（宿主机 .venv-paddle，无需 root docker）。
# shard 0 续写主输出目录（保留已有断点），shard 1..N-1 写入子目录 shardN。
# 用法: bash scripts/40_start_ocr_imported_shards.sh [num_shards]
# 默认 6 shard，GPU 分配 3,3,3,2,2,2。
set -euo pipefail

REPO=/home/ai4e-hermes/ai4ellm
DATA=/home/ai4e-hermes/corpus/imported-20261103
OUT=/home/ai4e-hermes/corpus/ocr-imported-20261103
PIDFILE=$REPO/runs/2026-11-03-ocr-imported-pids.txt
N=${1:-6}
GPUS=(3 3 3 2 2 2 3 2)

test -s "$DATA/needs_ocr.jsonl"
[ "$N" -ge 1 ] && [ "$N" -le "${#GPUS[@]}" ]

for ((s = 0; s < N; s++)); do
  gpu=${GPUS[$s]}
  if [ "$s" -eq 0 ]; then odir=$OUT; else odir=$OUT/shard$s; fi
  mkdir -p "$odir"
  log=$REPO/runs/2026-11-03-ocr-imported-shard$s.log
  CUDA_VISIBLE_DEVICES=$gpu setsid nohup "$REPO/.venv-paddle/bin/python" \
    "$REPO/scripts/25_ocr_batch.py" \
    --list "$DATA/needs_ocr.jsonl" --out-dir "$odir" --device gpu \
    --shard-index "$s" --num-shards "$N" \
    >>"$log" 2>&1 </dev/null &
  echo "shard $s gpu $gpu pid $! -> $odir" | tee -a "$PIDFILE"
done
