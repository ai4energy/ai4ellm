#!/usr/bin/env python3
"""把结构识别输出切成训练语料 chunk（text + LaTeX + 表格 HTML + 图题）。

只读 corpus/structured-full-20261105/；按书输出到
corpus/structured-corpus-20261111/<book_id>.jsonl，最后汇总 stats.json。

每页的 <page>.md 已是「正文 + $inline$ + $$display$$ + <table> HTML +
图题」的混合 Markdown（PP-StructureV3 生成），直接按页取用，再按块聚合。
质量标记来自同页 <page>_res.json：
  - formula_res_list 条数（含行内）
  - table_res_list：空单元格比例
  - parsing_res_list：图/图题配对
不可用页（正文过短、全是页码/页眉）跳过。

用法：
  .venv/bin/python scripts/64_build_structure_corpus.py            # 全量（可重跑）
  .venv/bin/python scripts/64_build_structure_corpus.py --limit 20 # 试跑
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/ai4e-hermes/corpus/structured-full-20261105")
OUT = Path("/home/ai4e-hermes/corpus/structured-corpus-20261111")

MIN_PAGE_CHARS = 120          # 低于视为封面/空白页
TARGET_CHUNK_CHARS = 1600     # 聚合目标
MAX_CHUNK_CHARS = 3000        # 超过则硬切
EMPTY_CELL = re.compile(r"<t[dh][^>]*>\s*</t[dh]>", re.I)
CELL = re.compile(r"<t[dh]\b", re.I)
LATEX_CMD = re.compile(r"\\[A-Za-z]+")


IMG_DIV = re.compile(
    r'<div style="text-align: center;">\s*<img src="imgs/[^"]*"[^>]*/>\s*</div>', re.I)
CENTER_DIV = re.compile(r'<div style="text-align: center;">(.*?)</div>', re.S)


def clean_md(md: str) -> str:
    """训练文本里不留本地图片路径：图片→[图]，居中容器→纯文本。"""
    md = IMG_DIV.sub("[图]", md)
    md = CENTER_DIV.sub(lambda m: m.group(1).strip(), md)
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def page_files(book_dir: Path):
    """返回 [(page_no, md_path, res_path)]，按页号数值排序。"""
    out = []
    for d in book_dir.iterdir():
        if not d.is_dir() or not d.name.endswith("_0"):
            continue
        page = d.name[:-2]
        inner = d / page
        md = inner / f"{page}.md"
        res = inner / f"{page}_res.json"
        if md.exists():
            out.append((page, md, res))
    def key(t):
        p = t[0]
        return (0, int(p)) if p.isdigit() else (1, p)
    return sorted(out, key=key)


def page_quality(md_text: str, res_path: Path) -> dict:
    q = {"chars": len(md_text), "formula": 0, "table": 0,
         "empty_cell_ratio": None, "figure_caption": 0, "bad": False}
    if res_path.exists():
        try:
            d = json.loads(res_path.read_text(encoding="utf-8"))
        except Exception:
            d = {}
        q["formula"] = len(d.get("formula_res_list") or [])
        labels = Counter((b.get("block_label") or "") for b in d.get("parsing_res_list") or [])
        q["table"] = labels.get("table", 0)
        q["figure_caption"] = labels.get("figure_title", 0)
        for b in d.get("parsing_res_list") or []:
            if b.get("block_label") == "table":
                html = b.get("block_content") or ""
                cells = len(CELL.findall(html))
                if cells:
                    ratio = len(EMPTY_CELL.findall(html)) / cells
                    if q["empty_cell_ratio"] is None or ratio > q["empty_cell_ratio"]:
                        q["empty_cell_ratio"] = round(ratio, 3)
    else:
        # 没有 res 时从 markdown 粗判
        q["formula"] = md_text.count("$$") // 2 + md_text.count("$") // 2
        q["table"] = md_text.lower().count("<table")
    if q["chars"] < MIN_PAGE_CHARS:
        q["bad"] = True
    # 表格空单元格 >60% 认为是坏表：仍保留正文，但打标
    if q["empty_cell_ratio"] is not None and q["empty_cell_ratio"] > 0.6:
        q["bad_table"] = True
    return q


def split_page(md_text: str) -> list[str]:
    """按段落切页内文本（保留 $$ 块与 <table> 不被拆开）。"""
    text = md_text.strip()
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    parts, buf = [], []
    for para in re.split(r"\n{2,}", text):
        if len("\n\n".join(buf + [para])) > MAX_CHUNK_CHARS and buf:
            parts.append("\n\n".join(buf))
            buf = [para]
        else:
            buf.append(para)
    if buf:
        parts.append("\n\n".join(buf))
    return parts


def build_book(book_dir: Path) -> tuple[list[dict], dict]:
    rows, stats = [], Counter()
    buf, buf_meta = [], {"pages": [], "formula": 0, "table": 0, "figures": 0,
                         "bad_pages": 0, "bad_tables": 0}

    def flush():
        nonlocal buf, buf_meta
        text = "\n\n".join(buf).strip()
        if text:
            rows.append({
                "text": text,
                "meta": {
                    "book_id": book_dir.name,
                    "pages": buf_meta["pages"],
                    "formula": buf_meta["formula"],
                    "table": buf_meta["table"],
                    "figures": buf_meta["figures"],
                    "bad_pages": buf_meta["bad_pages"],
                    "bad_tables": buf_meta["bad_tables"],
                    "source": "PP-StructureV3@200dpi",
                },
            })
            stats["chunks"] += 1
            stats["chars"] += len(text)
            if buf_meta["formula"]:
                stats["chunks_with_formula"] += 1
            if buf_meta["table"]:
                stats["chunks_with_table"] += 1
        buf, buf_meta = [], {"pages": [], "formula": 0, "table": 0, "figures": 0,
                             "bad_pages": 0, "bad_tables": 0}

    for page, md_path, res_path in page_files(book_dir):
        stats["pages"] += 1
        try:
            md = clean_md(md_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            stats["read_error"] += 1
            continue
        q = page_quality(md, res_path)
        if q["bad"]:
            stats["skipped_short"] += 1
            continue
        if q.get("bad_table"):
            stats["pages_bad_table"] += 1
        for piece in split_page(md):
            if len("\n\n".join(buf + [piece])) > MAX_CHUNK_CHARS and buf:
                flush()
            buf.append(piece)
            buf_meta["pages"].append(page)
            buf_meta["formula"] += q["formula"]
            buf_meta["table"] += q["table"]
            buf_meta["figures"] += q["figure_caption"]
            if q.get("bad_table"):
                buf_meta["bad_tables"] += 1
            if len("\n\n".join(buf)) >= TARGET_CHUNK_CHARS:
                flush()
    flush()
    return rows, dict(stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 本书（试跑）")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    books = sorted(d for d in ROOT.iterdir() if d.is_dir())
    if args.limit:
        books = books[: args.limit]
    total = Counter()
    per_book = {}
    for i, b in enumerate(books, 1):
        rows, st = build_book(b)
        if rows:
            p = out / f"{b.name}.jsonl"
            with p.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            total.update(st)
            total["books"] += 1
            per_book[b.name] = st
        if i % 50 == 0:
            print(f"[{i}/{len(books)}] books={total['books']} chunks={total['chunks']} "
                  f"chars={total['chars']:,}", flush=True)

    summary = {"books": total["books"], "pages": total["pages"],
               "chunks": total["chunks"], "chars": total["chars"],
               "chunks_with_formula": total["chunks_with_formula"],
               "chunks_with_table": total["chunks_with_table"],
               "skipped_short": total["skipped_short"],
               "pages_bad_table": total["pages_bad_table"],
               "read_error": total["read_error"],
               "avg_chunk_chars": round(total["chars"] / max(1, total["chunks"]), 1)}
    (out / "stats.json").write_text(json.dumps(
        {"summary": summary, "per_book": per_book}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
