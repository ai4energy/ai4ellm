#!/usr/bin/env bash
# 导入语料 OCR 收尾：等当前 worker 退出 → 按缺页清单补跑对应 shard → 复验。
# 最多 3 轮；最终校验写 runs/2026-11-05-ocr-verify.json。
set -euo pipefail

REPO=/home/ai4e-hermes/ai4ellm
BASE=/home/ai4e-hermes/corpus/ocr-imported-20261103
LIST=/home/ai4e-hermes/corpus/imported-20261103/needs_ocr.jsonl
PY="$REPO/.venv-paddle/bin/python"
LOG="$REPO/runs/2026-11-05-finish-imported.log"
VJSON="$REPO/runs/2026-11-05-ocr-verify.json"

echo "[$(date -u +%H:%M)] waiting for current workers..."
while pgrep -f "25_ocr_batch.py --list $LIST" >/dev/null; do sleep 15; done
echo "[$(date -u +%H:%M)] current workers done"

for round in 1 2 3; do
  "$REPO/.venv/bin/python" "$REPO/scripts/42_ocr_verify.py" --out "$VJSON" >>"$LOG" 2>&1
  echo "[$(date -u +%H:%M)] verify round $round done"
  SHARDS=$(python3 - "$LIST" "$VJSON" <<'EOF'
import json, sys
from pathlib import Path
books = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
idx = {Path(b["path"]).stem: i % 6 for i, b in enumerate(books)}
r = json.load(open(sys.argv[2]))
miss = set()
for m in r["missing"]:
    if m["book"] in idx:
        miss.add(idx[m["book"]])
for p in r["no_jsonl_files"]:
    stem = Path(p).stem
    if stem in idx:
        miss.add(idx[stem])
print(" ".join(str(s) for s in sorted(miss)))
EOF
)
  echo "[$(date -u +%H:%M)] shards needing repair: ${SHARDS:-none}"
  [ -z "$SHARDS" ] && break
  for s in $SHARDS; do
    if [ "$s" -eq 5 ]; then DPI=150; else DPI=200; fi
    if [ "$s" -lt 3 ]; then GPU=3; else GPU=2; fi
    if [ "$s" -eq 0 ]; then OD=$BASE; else OD=$BASE/shard$s; fi
    echo "[$(date -u +%H:%M)] repairing shard $s on GPU$GPU dpi $DPI"
    CUDA_VISIBLE_DEVICES=$GPU "$PY" "$REPO/scripts/25_ocr_batch.py" \
      --list "$LIST" --out-dir "$OD" --device gpu --dpi "$DPI" \
      --shard-index "$s" --num-shards 6 >>"$LOG" 2>&1 || true
    echo "[$(date -u +%H:%M)] shard $s repair finished"
  done
done

"$REPO/.venv/bin/python" "$REPO/scripts/42_ocr_verify.py" --out "$VJSON" >>"$LOG" 2>&1
echo "[$(date -u +%H:%M)] FINAL VERIFY DONE"
cat "$VJSON" | python3 -c "import json,sys;d=json.load(sys.stdin);print({k:d[k] for k in ('books','no_jsonl','books_with_missing','total_missing_pages')})"
