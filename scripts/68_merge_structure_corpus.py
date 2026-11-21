#!/usr/bin/env python3
"""把结构语料并入 CPT 语料：有结构 chunk 的书，用结构文本替换其 OCR 记录。

为什么替换而不是追加：结构输出覆盖同一批书（OCR staging 里的 1,859 本），
文本来自同一批页，只是 PP-StructureV3 把公式还原成 LaTeX、表格还原成 HTML。
两版都留会重复计 token，且 OCR 版的公式退化成字符碎片。

规则：
- 读 `corpus/structured-corpus-20261111/*.jsonl` 的 book_id 集合；
- 流式读 `corpus/merged-20261105/pretrain.clean.jsonl`：
  - `meta.book_id` 命中有结构输出的书 **且** `meta.source_batch == "ocr"` → 丢弃；
  - 其它记录原样保留（非 OCR 的直接提取、导入批、无结构输出的书）；
- 追加结构 chunk，meta 标 `source_batch="structure"`、`structure=True`、
  并带 `pages/formula/table/figures/bad_tables`。

输出：`corpus/cpt-20261113/pretrain.structure.jsonl` + `merge-stats.json`。

用法：
  .venv/bin/python scripts/68_merge_structure_corpus.py [--dry-run]
"""
import argparse
import glob
import json
import os
import time
from collections import Counter
from pathlib import Path

SRC_PRETRAIN = Path("/home/ai4e-hermes/corpus/merged-20261105/pretrain.clean.jsonl")
SRC_STRUCT = Path("/home/ai4e-hermes/corpus/structured-corpus-20261111")
OUT = Path("/home/ai4e-hermes/corpus/cpt-20261113")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--src-struct", default=str(SRC_STRUCT),
                    help="结构语料目录（HQ 版用 structured-corpus-hq-20261113）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "pretrain.structure.jsonl"

    struct_files = sorted(glob.glob(str(Path(args.src_struct) / "*.jsonl")))
    # 排除 HQ 版目录里的 per-book-stats.jsonl 等非书本文件
    struct_files = [p for p in struct_files
                    if not Path(p).name.startswith(("per-book-stats", "stats"))]
    struct_books = {Path(p).stem for p in struct_files}
    print(f"structure books: {len(struct_books)}", flush=True)

    st = Counter()
    dst_f = None if args.dry_run else dst.open("w", encoding="utf-8")
    t0 = time.perf_counter()
    with SRC_PRETRAIN.open(encoding="utf-8") as f:
        for line in f:
            st["pretrain_in"] += 1
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                st["pretrain_bad_json"] += 1
                continue
            m = r.get("meta") or {}
            bid = m.get("book_id")
            if bid in struct_books and m.get("source_batch") == "ocr":
                st["ocr_dropped"] += 1
                st["ocr_dropped_chars"] += len(r.get("text") or "")
                continue
            st["kept"] += 1
            st["kept_chars"] += len(r.get("text") or "")
            if dst_f:
                dst_f.write(line if line.endswith("\n") else line + "\n")
    print(f"pretrain pass done in {time.perf_counter()-t0:.0f}s", flush=True)

    for p in struct_files:
        book = Path(p).stem
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                st["struct_bad_json"] += 1
                continue
            if "text" not in r:
                st["struct_bad_record"] += 1
                continue
            m = r.get("meta") or {}
            rec = {
                "text": r["text"],
                "meta": {
                    "book_id": book,
                    "source_batch": "structure",
                    "structure": True,
                    "source_type": "pp-structure-v3",
                    "pages": m.get("pages"),
                    "formula": m.get("formula", 0),
                    "table": m.get("table", 0),
                    "figures": m.get("figures", 0),
                    "bad_tables": m.get("bad_tables", 0),
                },
            }
            st["struct_added"] += 1
            st["struct_chars"] += len(rec["text"])
            if dst_f:
                dst_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if dst_f:
        dst_f.close()

    summary = dict(st)
    summary["out_records"] = st["kept"] + st["struct_added"]
    summary["out_chars"] = st["kept_chars"] + st["struct_chars"]
    (out / "merge-stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
