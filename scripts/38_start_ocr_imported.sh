#!/usr/bin/env bash
# 启动导入语料的 OCR worker（GPU3），与现有 449 本 OCR 并行。
# 需先由 37_ocr_queue_imported.py 生成 needs_ocr.jsonl。
set -euo pipefail
REPO=/home/ai4e-hermes/ai4ellm
DATA=/home/ai4e-hermes/corpus/imported-20261103
PROC=/home/ai4e-hermes/imported-processed-20261103
OUT=/home/ai4e-hermes/corpus/ocr-imported-20261103
NAME=ai4ellm-ocr-imported-gpu3

test -s "$DATA/needs_ocr.jsonl"
mkdir -p "$OUT"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus '"device=3"' \
  -v "$DATA":/corpus:ro \
  -v "$PROC":"$PROC":ro \
  -v "$OUT":/ocr-out \
  -v "$REPO":/work:ro \
  ai4ellm-ocr:paddleocr3.7 \
  /venv-paddle/bin/python /work/scripts/25_ocr_batch.py \
  --list /corpus/needs_ocr.jsonl --out-dir /ocr-out --device gpu \
  --shard-index 0 --num-shards 1
echo "started $NAME -> $OUT"
