#!/usr/bin/env python3
"""为 structured-full 建页面/公式/表/图索引，并做基础 QC。

只读结构输出；输出到 corpus/structured-index-20261107/。
"""
import json
import os
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

D = Path("/home/ai4e-hermes/corpus/structured-full-20261105")
OUT = Path("/home/ai4e-hermes/corpus/structured-index-20261107")
TABLE_ROW = re.compile(r"<tr\b", re.I)
TABLE_CELL = re.compile(r"<t[dh]\b", re.I)
TABLE_EMPTY = re.compile(r"<t[dh][^>]*>\s*</t[dh]>", re.I)
LATEX_CMD = re.compile(r"\\[A-Za-z]+")


def qc_formula(s: str):
    t = (s or "").strip().strip("$").strip()
    if not t:
        return None
    braces = t.count("{") - t.count("}")
    ok = braces == 0 and not t.rstrip().endswith("\\") and len(t) <= 2000
    return {"text": t[:1000], "chars": len(t), "braces": braces,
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
    titles = [(i, b) for i, b in enumerate(blocks) if b.get("block_label") == "figure_title"]
    used_titles = set()
    for i, b in enumerate(blocks):
        lab = b.get("block_label", "?")
        counts[lab] += 1
        content = b.get("block_content") or ""
        if lab == "formula":
            f = qc_formula(content)
            if f:
                formulas.append(f)
        elif lab == "table":
            tables.append(qc_table(content))
        elif lab in ("image", "chart"):
            best = None
            for j, tb in titles:
                if j in used_titles:
                    continue
                if abs(j - i) <= 2:
                    best = (j, tb); break
            paired = best is not None
            if paired:
                used_titles.add(best[0])
            figures.append({"label": lab, "paired": paired,
                            "title": (best[1].get("block_content") or "")[:300] if best else "",
                            "block_index": i})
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
        "labels": dict(counts), "formula": len(formulas), "table": len(tables),
        "image": counts.get("image", 0), "chart": counts.get("chart", 0),
        "figure_title": counts.get("figure_title", 0),
        "formulas": formulas, "tables": tables, "figures": figures,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for root, _, fs in os.walk(D):
        for f in fs:
            if f.endswith("_res.json"):
                files.append(os.path.join(root, f))
    pages_f = (OUT / "pages.jsonl").open("w", encoding="utf-8")
    form_f = (OUT / "formulas.jsonl").open("w", encoding="utf-8")
    tab_f = (OUT / "tables.jsonl").open("w", encoding="utf-8")
    fig_f = (OUT / "figures.jsonl").open("w", encoding="utf-8")
    labels = Counter()
    n = formulas = tables = images = charts = fig_pairs = fig_total = 0
    f_ok = f_bad = t_ok = t_cells = t_empty = 0
    errors = 0
    with Pool(12) as pool:
        for r in pool.imap_unordered(parse_page, files, chunksize=20):
            if r is None:
                continue
            if "error" in r:
                errors += 1; continue
            n += 1
            labels.update(r["labels"])
            formulas += r["formula"]; tables += r["table"]
            images += r["image"]; charts += r["chart"]
            fig_total += len(r["figures"]); fig_pairs += sum(1 for x in r["figures"] if x["paired"])
            pages_f.write(json.dumps({k: r[k] for k in
                ("book_id", "page", "path", "md", "md_bytes", "imgs", "labels",
                 "formula", "table", "image", "chart", "figure_title")}, ensure_ascii=False) + "\n")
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
               "formulas": formulas, "formula_basic_ok": f_ok, "formula_basic_bad": f_bad,
               "tables": tables, "table_basic_ok": t_ok, "table_cells": t_cells,
               "table_empty_cells": t_empty,
               "images": images, "charts": charts,
               "figures_total": fig_total, "figures_paired": fig_pairs,
               "figure_pair_rate": round(fig_pairs / max(1, fig_total), 4)}
    (OUT / "qc-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
