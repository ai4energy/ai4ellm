#!/usr/bin/env bash
# 把归档里值得复用的资产“搬”到我们这边：复制成功后删除源文件。
# 私密文件移到 sensitive-quarantine，不进入语料。
# 不搬：corpus_excluded、uploads-archive、corpus_organized_v2 的 05/99。
set -euo pipefail

SRC=/data/robotlele/organized/_archive/ai4ellm-corpus/ai4ellm
DEST=/home/ai4e-hermes/ai4ellm-data/imported-20261103
RSYNC=(rsync -rltD --no-o --no-g --remove-source-files --info=progress2)
mkdir -p "$DEST"/{origin-files-organized,corpus-organized-v2,pretrain,adapters,corpus-books,corpus-lib,meidianhuaxin-corpus,sensitive-quarantine,manifests}

echo "== small assets (move) =="
"${RSYNC[@]}" "$SRC/output/pretrain_data_v2/pretrain.jsonl" "$DEST/pretrain/pretrain_data_v2.jsonl"
"${RSYNC[@]}" "$SRC/output/pretrain_data/pretrain.jsonl" "$DEST/pretrain/pretrain_data.jsonl"
"${RSYNC[@]}" "$SRC/corpus_pipeline/output/pretrain.jsonl" "$DEST/pretrain/corpus_pipeline_pretrain.jsonl"
"${RSYNC[@]}" "$SRC/corpus_pipeline/output/jsonl/corpus.jsonl" "$DEST/pretrain/corpus_pipeline_corpus.jsonl"
cp -a "$SRC/output/pretrain_data_v2/report.json" "$DEST/manifests/pretrain_data_v2_report.json"
cp -a "$SRC/output/pretrain_data/pipeline_report.json" "$DEST/manifests/pretrain_data_report.json"
cp -a "$SRC/output/failed_pdfs.json" "$DEST/manifests/failed_pdfs.json"
cp -a "$SRC/output/miner_ocr_report.json" "$DEST/manifests/miner_ocr_report.json"

"${RSYNC[@]}" "$SRC/train_output/pretrain_qwen3.5_9b_lora/final/" "$DEST/adapters/qwen3.5-9b-lora-final/"
"${RSYNC[@]}" --exclude='.git/' --exclude='__pycache__/' --exclude='*.pyc' \
    /data/home/ai4e-ems/corpus-books/ "$DEST/corpus-books/"
"${RSYNC[@]}" --exclude='.git/' --exclude='__pycache__/' --exclude='*.pyc' \
    /data/home/ai4e-ems/corpus-lib/ "$DEST/corpus-lib/"
"${RSYNC[@]}" --exclude='.git/' --exclude='__pycache__/' --exclude='*.pyc' \
    /data/home/ai4e-hermes/meidianhuaxin/corpus/ "$DEST/meidianhuaxin-corpus/"

echo "== origin-files-organized (move 58G) =="
"${RSYNC[@]}" --exclude='.git/' --exclude='__pycache__/' --exclude='*.pyc' \
    "$SRC/origin-files-organized/" "$DEST/origin-files-organized/"

echo "== corpus_organized_v2 technical categories (move, skip sensitive/archives) =="
python3 -I - "$SRC" "$DEST" <<'PY'
import json, sys
from pathlib import Path
src, dest = Path(sys.argv[1]), Path(sys.argv[2])
sel = ["01-基础理论", "02-能源技术", "03-能源系统", "04-数字化与智能化", "06-方法与工具"]
sens = [json.loads(l) for l in open("/home/ai4e-hermes/ai4ellm/data/corpus-index/sensitive2_corpus_organized_v2.jsonl", encoding="utf-8")]
for cat in sel:
    root = src / "corpus_organized_v2" / cat
    rels = [str(Path(r["path"]).relative_to(root)) for r in sens
            if root in Path(r["path"]).parents]
    (dest / "manifests" / f"exclude_{cat}.txt").write_text(
        "\n".join(rels) + ("\n" if rels else ""), encoding="utf-8")
    print(cat, "sensitive", len(rels))
PY
for cat in 01-基础理论 02-能源技术 03-能源系统 04-数字化与智能化 06-方法与工具; do
    echo "-- $cat"
    "${RSYNC[@]}" --exclude-from="$DEST/manifests/exclude_${cat}.txt" \
        --exclude='.git/' --exclude='__pycache__/' --exclude='*.pyc' \
        --exclude='*.zip' --exclude='*.rar' --exclude='*.7z' --exclude='*.tar' \
        --exclude='*.tar.gz' --exclude='*.exe' \
        "$SRC/corpus_organized_v2/$cat/" "$DEST/corpus-organized-v2/$cat/"
done

echo "== move sensitive files to quarantine =="
python3 -I - "$SRC" "$DEST" <<'PY'
import json, shutil, sys
from pathlib import Path
src, dest = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in open("/home/ai4e-hermes/ai4ellm/data/corpus-index/sensitive2_corpus_organized_v2.jsonl", encoding="utf-8")]
for r in rows:
    p = Path(r["path"])
    if not p.exists():
        continue
    rel = p.relative_to(src / "corpus_organized_v2")
    out = dest / "sensitive-quarantine" / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(p), str(out))
    print("quarantine", rel)
PY

{
  echo "# move summary $(date -Is)"
  du -sh "$DEST"/*
  echo "--- counts ---"
  for d in origin-files-organized corpus-organized-v2 pretrain adapters corpus-books corpus-lib meidianhuaxin-corpus sensitive-quarantine; do
      printf '%s files=%s\n' "$d" "$(find "$DEST/$d" -type f 2>/dev/null | wc -l)"
  done
} | tee "$DEST/manifests/move-summary.txt"
chown -R 1001:1001 "$DEST"
