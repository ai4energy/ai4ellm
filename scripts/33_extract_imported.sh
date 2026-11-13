#!/usr/bin/env bash
# 对统一命名后的搬入文档做重新提取。
# 输入: ~/imported-processed-20261103
# 输出: ~/corpus/imported-20261103
set -euo pipefail

REPO=/home/ai4e-hermes/ai4ellm
PIPE=/home/ai4e-hermes/ai4ellm-remote/corpus_pipeline
CONFIG="$REPO/configs/corpus_imported.yaml"
LOG="$REPO/runs/2026-11-03-corpus-imported.log"

cd "$PIPE"
"$REPO/.venv/bin/python" main.py --config "$CONFIG" 2>&1 | tee -a "$LOG"
