#!/usr/bin/env bash
# 在宿主机直接启动导入语料 OCR（GPU3），不依赖 root docker。
# 前置：scripts/37_ocr_queue_imported.py 已生成 needs_ocr.jsonl；
#       .venv-paddle 可用（paddlepaddle-gpu 3.4.0 + paddleocr 3.7.0）。
# 输出：~/corpus/ocr-imported-20261103/{<stem>.jsonl,<stem>.md,progress.json,failures.jsonl}
set -euo pipefail

REPO=/home/ai4e-hermes/ai4ellm
DATA=/home/ai4e-hermes/corpus/imported-20261103
OUT=/home/ai4e-hermes/corpus/ocr-imported-20261103
LOG=$REPO/runs/2026-11-03-ocr-imported-gpu3.log
PID=$REPO/runs/2026-11-03-ocr-imported-gpu3.pid

test -s "$DATA/needs_ocr.jsonl"
mkdir -p "$OUT"
cd "$REPO"

CUDA_VISIBLE_DEVICES=3 setsid nohup .venv-paddle/bin/python scripts/25_ocr_batch.py \
  --list "$DATA/needs_ocr.jsonl" \
  --out-dir "$OUT" \
  --device gpu \
  --shard-index 0 --num-shards 1 \
  >>"$LOG" 2>&1 < /dev/null &
echo $! >"$PID"
sleep 2
echo "started pid=$(cat "$PID") -> $OUT"
echo "log: $LOG"
