#!/usr/bin/env python3
"""表格语义级 QC：从结构输出直接读全量 HTML，判"结构合法但语义坏"的表。

旧 QC（`58`/`65`）只查 `<table>`/`</table>` 是否闭合，92,089 条全过，
但已知存在"整张多行表被压成 2 行 7 格"这类塌缩。这里加语义判据：

  collapse      行数 ≤2 且单元格 ≥5（表格结构塌缩）
  long_cell     任一单元格 >120 字符（正文被塞进格子）
  digit_cell    任一单元格含 >10 个数字（数字流，多为排版错乱）
  empty_heavy   空单元格占比 >50%
  ragged        各行单元格数不一致（不考虑 rowspan/colspan 的粗判）
  single_col    只有 1 列（多半是正文被误判成表）
  duplicate_row 完全相同行占比 >40%

严重级（severe）= collapse / long_cell / digit_cell / empty_heavy 任一命中。
输出按书聚合，供挑选 300 DPI 二次 pass 的目标。

用法：
  .venv/bin/python scripts/66_table_qc.py                      # 全量
  .venv/bin/python scripts/66_table_qc.py --limit 5000          # 试跑
"""
import argparse
import html as htmllib
import json
import os
import re
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

D = Path("/home/ai4e-hermes/corpus/structured-full-20261105")
OUT = Path("/home/ai4e-hermes/corpus/structured-table-qc-20261112")

TR = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
CELL = re.compile(r"<t[dh]\b([^>]*)>(.*?)</t[dh]>", re.I | re.S)
TAG = re.compile(r"<[^>]+>")
DIGIT = re.compile(r"\d")
WS = re.compile(r"\s+")
COLSPAN = re.compile(r"colspan\s*=\s*[\"']?(\d+)", re.I)

LONG_CELL = 120
DIGIT_CELL = 10
EMPTY_HEAVY = 0.5
DUP_ROW = 0.4


def strip_tags(s: str) -> str:
    return htmllib.unescape(WS.sub(" ", TAG.sub("", s or ""))).strip()


def qc_table(html: str) -> dict:
    h = html or ""
    rows = TR.findall(h)
    row_cells = []      # 有效列宽（colspan 展开）
    texts = []
    empty = 0
    max_chars = 0
    max_digits = 0
    for r in rows:
        cells = CELL.findall(r)
        width = 0
        for attrs, body in cells:
            m = COLSPAN.search(attrs or "")
            width += int(m.group(1)) if m else 1
            t = strip_tags(body)
            texts.append(t)
            if not t:
                empty += 1
            max_chars = max(max_chars, len(t))
            max_digits = max(max_digits, len(DIGIT.findall(t)))
        row_cells.append(width)
    n_cells = len(texts)
    empty_ratio = empty / n_cells if n_cells else 0.0
    # 行内重复
    dup_ratio = 0.0
    if len(rows) > 1:
        seen = Counter(texts_per_row(rows))
        dup_ratio = 1 - len(seen) / len(rows)
    flags = []
    if len(rows) <= 2 and n_cells >= 5:
        flags.append("collapse")
    if max_chars > LONG_CELL:
        flags.append("long_cell")
    if max_digits > DIGIT_CELL:
        flags.append("digit_cell")
    if empty_ratio > EMPTY_HEAVY:
        flags.append("empty_heavy")
    if len(row_cells) >= 2 and len(set(row_cells)) > 1:
        flags.append("ragged")
    if n_cells and all(c <= 1 for c in row_cells):
        flags.append("single_col")
    if dup_ratio > DUP_ROW:
        flags.append("duplicate_row")
    severe = bool({"collapse", "long_cell", "digit_cell", "empty_heavy"} & set(flags))
    return {"rows": len(rows), "cells": n_cells, "empty": empty,
            "empty_ratio": round(empty_ratio, 3), "max_cell_chars": max_chars,
            "max_cell_digits": max_digits, "dup_row_ratio": round(dup_ratio, 3),
            "row_widths": row_cells[:20], "flags": flags, "severe": severe}


def texts_per_row(rows) -> list[str]:
    out = []
    for r in rows:
        cells = CELL.findall(r)
        out.append("|".join(strip_tags(b) for _, b in cells))
    return out


def parse_page(p: str):
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        return {"error": repr(e), "path": p}
    base = Path(p).parent
    book = base.parent.parent.name
    page = base.parent.name.split("_")[0]
    out = []
    for b in d.get("parsing_res_list") or []:
        if b.get("block_label") != "table":
            continue
        html = b.get("block_content") or ""
        q = qc_table(html)
        q.update({"book_id": book, "page": page})
        out.append(q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--index-pages",
                    default="/home/ai4e-hermes/corpus/structured-index-20261112/pages.jsonl",
                    help="用该索引的页面清单（只取有表的页），避免全树 os.walk")
    ap.add_argument("--page-list", default="",
                    help="预筛好的页目录纯文本清单（优先于 --index-pages）")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = []
    if args.page_list and Path(args.page_list).exists():
        # 预先筛好的页目录清单（每行一个 path），跳过逐行 JSON 解析
        for line in open(args.page_list, encoding="utf-8"):
            p = Path(line.strip())
            if p.name:
                files.append(str(p / (p.name + "_res.json")))
    elif args.index_pages and Path(args.index_pages).exists():
        with open(args.index_pages, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not r.get("table"):
                    continue
                p = Path(r["path"])
                res = p / (p.name + "_res.json")
                if res.exists():
                    files.append(str(res))
    else:
        for root, _, fs in os.walk(D):
            for f in fs:
                if f.endswith("_res.json"):
                    files.append(os.path.join(root, f))
    files.sort()
    if args.limit:
        files = files[: args.limit]
    print(f"pages to scan: {len(files)}", flush=True)

    flag_counts = Counter()
    n = severe = 0
    cells = empty = 0
    per_book = defaultdict(lambda: {"tables": 0, "severe": 0, "flags": Counter()})
    f_out = (out / "tables-qc.jsonl").open("w", encoding="utf-8")
    with Pool(args.workers) as pool:
        for rows in pool.imap_unordered(parse_page, files, chunksize=20):
            if isinstance(rows, dict) and "error" in rows:
                continue
            for q in rows:
                n += 1
                cells += q["cells"]; empty += q["empty"]
                if q["severe"]:
                    severe += 1
                for fl in q["flags"]:
                    flag_counts[fl] += 1
                pb = per_book[q["book_id"]]
                pb["tables"] += 1
                if q["severe"]:
                    pb["severe"] += 1
                for fl in q["flags"]:
                    pb["flags"][fl] += 1
                f_out.write(json.dumps(q, ensure_ascii=False) + "\n")
                if n % 20000 == 0:
                    print(f"progress tables={n}", flush=True)
    f_out.close()

    # 按书聚合：severe 表数降序，过滤表太少(<3)的书
    ranked = []
    for book, s in per_book.items():
        if s["tables"] < 3:
            continue
        ranked.append({"book_id": book, "tables": s["tables"], "severe": s["severe"],
                       "severe_rate": round(s["severe"] / s["tables"], 3),
                       "flags": dict(s["flags"])})
    ranked.sort(key=lambda x: (-x["severe"], -x["severe_rate"]))

    summary = {"tables": n, "severe": severe,
               "severe_rate": round(severe / max(1, n), 4),
               "flags": dict(flag_counts),
               "flag_rates": {k: round(v / max(1, n), 4) for k, v in flag_counts.items()},
               "cells": cells, "empty_cells": empty,
               "empty_ratio": round(empty / max(1, cells), 4),
               "books": len(per_book)}
    (out / "qc-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    (out / "top-books.json").write_text(json.dumps(ranked[:100], ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
