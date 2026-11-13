#!/usr/bin/env python3
"""全量结构索引/QC（2026-11-12 版）：公式含行内，区分 display / inline。

相对 `58_structure_index_qc.py` 的变化：
- 公式来源两处：`parsing_res_list` 的 formula block（display）+ `formula_res_list`
  （PP-Structure 的公式检测，同时含 display 与 inline）。旧的索引只统计前者，
  行内公式全丢，公式数被低估。这里把两处合并，逐条标 `kind`；
- 同一页里 `formula_res_list` 的 display 条目与 parsing block 文本完全相同的，
  判为 display 并去重，其余判为 inline；
- 图题配对仍按 block 顺序 ±2，但把图块 bbox 与图题 bbox 的纵向距离记下来，
  供后续改配对规则时用。

只读 `corpus/structured-full-20261105/`；输出 `corpus/structured-index-20261112/`。

用法：
  .venv/bin/python scripts/65_structure_index_full.py
  .venv/bin/python scripts/65_structure_index_full.py --limit 5000   # 试跑
"""
import argparse
import json
import os
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

D = Path("/home/ai4e-hermes/corpus/structured-full-20261105")
OUT = Path("/home/ai4e-hermes/corpus/structured-index-20261112")
TABLE_ROW = re.compile(r"<tr\b", re.I)
TABLE_CELL = re.compile(r"<t[dh]\b", re.I)
TABLE_EMPTY = re.compile(r"<t[dh][^>]*>\s*</t[dh]>", re.I)
LATEX_CMD = re.compile(r"\\[A-Za-z]+")


def qc_formula(s: str, kind: str):
    t = (s or "").strip().strip("$").strip()
    if not t:
        return None
    braces = t.count("{") - t.count("}")
    # 行内公式普遍更短，长度阈值分开
    maxlen = 400 if kind == "inline" else 2000
    ok = braces == 0 and not t.rstrip().endswith("\\") and len(t) <= maxlen
    return {"kind": kind, "text": t[:1000], "chars": len(t), "braces": braces,
            "commands": len(LATEX_CMD.findall(t)), "basic_ok": bool(ok)}


def qc_table(html: str):
    h = html or ""
    rows = len(TABLE_ROW.findall(h))
    cells = len(TABLE_CELL.findall(h))
    empty = len(TABLE_EMPTY.findall(h))
    ok = "<table" in h.lower() and "</table>" in h.lower()
    return {"rows": rows, "cells": cells, "empty_cells": empty,
            "basic_ok": bool(ok), "html": h[:2000]}


def parse_page(p: str):
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        return {"error": repr(e), "path": p}
    base = Path(p).parent
    book = base.parent.parent.name
    page = base.parent.name.split("_")[0]
    md = base / (base.name + ".md")
    counts = Counter()
    formulas, tables, figures = [], [], []
    blocks = d.get("parsing_res_list") or []

    # --- display 公式（parsing block） ---
    display_texts = set()
    for b in blocks:
        if b.get("block_label") == "formula":
            t = (b.get("block_content") or "").strip()
            if t:
                display_texts.add(t)
                f = qc_formula(t, "display")
                if f:
                    formulas.append(f)

    # --- formula_res_list：display 去重，其余算 inline ---
    inline = 0
    for x in d.get("formula_res_list") or []:
        t = (x.get("rec_formula") or "").strip()
        if not t:
            continue
        if t in display_texts:
            continue
        f = qc_formula(t, "inline")
        if f:
            formulas.append(f)
            inline += 1

    # --- 表格 / 图 ---
    titles = [(i, b) for i, b in enumerate(blocks) if b.get("block_label") == "figure_title"]
    used_titles = set()
    for i, b in enumerate(blocks):
        lab = b.get("block_label", "?")
        counts[lab] += 1
        content = b.get("block_content") or ""
        if lab == "table":
            tables.append(qc_table(content))
        elif lab in ("image", "chart"):
            best = None
            for j, tb in titles:
                if j in used_titles:
                    continue
                if abs(j - i) <= 2:
                    best = (j, tb); break
            paired = best is not None
            gap = None
            if paired:
                used_titles.add(best[0])
                bb = b.get("block_bbox") or []
                tb = best[1].get("block_bbox") or []
                if len(bb) == 4 and len(tb) == 4:
                    try:
                        gap = int(tb[1]) - int(bb[3])  # 图题 top - 图块 bottom
                    except Exception:
                        gap = None
            figures.append({"label": lab, "paired": paired,
                            "title": (best[1].get("block_content") or "")[:300] if best else "",
                            "caption_gap": gap, "block_index": i})

    imgs = 0
    idir = base / "imgs"
    if idir.is_dir():
        try:
            imgs = len(os.listdir(idir))
        except Exception:
            pass
    return {
        "book_id": book, "page": page, "path": str(base), "md": str(md),
        "md_bytes": md.stat().st_size if md.exists() else 0, "imgs": imgs,
        "labels": dict(counts), "formula_display": len(display_texts),
        "formula_inline": inline, "table": len(tables),
        "image": counts.get("image", 0), "chart": counts.get("chart", 0),
        "figure_title": counts.get("figure_title", 0),
        "formulas": formulas, "tables": tables, "figures": figures,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = []
    for root, _, fs in os.walk(D):
        for f in fs:
            if f.endswith("_res.json"):
                files.append(os.path.join(root, f))
    files.sort()
    if args.limit:
        files = files[: args.limit]

    pages_f = (out / "pages.jsonl").open("w", encoding="utf-8")
    form_f = (out / "formulas.jsonl").open("w", encoding="utf-8")
    tab_f = (out / "tables.jsonl").open("w", encoding="utf-8")
    fig_f = (out / "figures.jsonl").open("w", encoding="utf-8")
    labels = Counter()
    n = f_disp = f_inline = tables = images = charts = fig_pairs = fig_total = 0
    f_ok = f_bad = t_ok = t_cells = t_empty = 0
    errors = 0
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(parse_page, files, chunksize=20):
            if r is None:
                continue
            if "error" in r:
                errors += 1; continue
            n += 1
            labels.update(r["labels"])
            f_disp += r["formula_display"]; f_inline += r["formula_inline"]
            tables += r["table"]
            images += r["image"]; charts += r["chart"]
            fig_total += len(r["figures"])
            fig_pairs += sum(1 for x in r["figures"] if x["paired"])
            pages_f.write(json.dumps({k: r[k] for k in
                ("book_id", "page", "path", "md", "md_bytes", "imgs", "labels",
                 "formula_display", "formula_inline", "table", "image", "chart",
                 "figure_title")}, ensure_ascii=False) + "\n")
            for f in r["formulas"]:
                f_ok += int(f["basic_ok"]); f_bad += int(not f["basic_ok"])
                form_f.write(json.dumps({"book_id": r["book_id"], "page": r["page"], **f},
                                        ensure_ascii=False) + "\n")
            for t in r["tables"]:
                t_ok += int(t["basic_ok"]); t_cells += t["cells"]; t_empty += t["empty_cells"]
                tab_f.write(json.dumps({"book_id": r["book_id"], "page": r["page"], **t},
                                       ensure_ascii=False) + "\n")
            for g in r["figures"]:
                fig_f.write(json.dumps({"book_id": r["book_id"], "page": r["page"], **g},
                                       ensure_ascii=False) + "\n")
            if n % 20000 == 0:
                print(f"progress pages={n}", flush=True)
    for f in (pages_f, form_f, tab_f, fig_f):
        f.close()
    summary = {"pages": n, "errors": errors, "labels": dict(labels),
               "formula_display": f_disp, "formula_inline": f_inline,
               "formulas_total": f_disp + f_inline,
               "formula_basic_ok": f_ok, "formula_basic_bad": f_bad,
               "tables": tables, "table_basic_ok": t_ok, "table_cells": t_cells,
               "table_empty_cells": t_empty,
               "images": images, "charts": charts,
               "figures_total": fig_total, "figures_paired": fig_pairs,
               "figure_pair_rate": round(fig_pairs / max(1, fig_total), 4)}
    (out / "qc-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
