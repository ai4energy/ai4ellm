#!/usr/bin/env python3
"""重建结构语料的高质量版：过滤坏表 + 公式编号回填。

两件事在同一遍里做（都要按页读 `_res.json` 和 `.md`）：

1. **坏表过滤**（--filter-tables）：用 `66_table_qc.py` 的逐表判定，
   页内第 k 张表若 severe，就把 markdown 里第 k 个 `<table>…</table>`
   替换成 `[表格：结构识别质量不足，已过滤]`。表顺序与 QC 记录顺序一致
   （同一份 `parsing_res_list`）。
2. **公式编号回填**（--attach-numbers）：用 `67_pair_blocks.py` 的配对结果，
   把 `(3-17)` 这类编号接回公式：`$$c=f(T) \\qquad (3-17)$$`。
   只处理 `paired=true` 的编号。

输出 `corpus/structured-corpus-hq-20261113/`，chunk 规则与 `64` 完全相同
（目标 1,600 字符、上限 3,000、跳过 <120 字符页），便于和原版逐本对比。

用法：
  .venv/bin/python scripts/71_rebuild_corpus_hq.py            # 两项都做
  .venv/bin/python scripts/71_rebuild_corpus_hq.py --no-numbers
"""
import argparse
import importlib.util
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/ai4e-hermes/corpus/structured-full-20261105")
OUT = Path("/home/ai4e-hermes/corpus/structured-corpus-hq-20261113")
TABLE_QC = Path("/home/ai4e-hermes/corpus/structured-table-qc-20261112/tables-qc.jsonl")
NUM_PAIRS = Path("/home/ai4e-hermes/corpus/structured-pairs-20261113/formula-number-pairs.jsonl")

TABLE_BLOCK = re.compile(r"<table\b.*?</table>", re.I | re.S)
DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$", re.S)


def load_jsonl(path, key=lambda r: (r["book_id"], r["page"])):
    out = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[key(r)].append(r)
    return out


def import_64():
    spec = importlib.util.spec_from_file_location(
        "b64", "/home/ai4e-hermes/ai4ellm/scripts/64_build_structure_corpus.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def apply_page(md: str, res: dict | None, severe_flags: list[bool] | None,
               numbers: dict[int, str] | None, st: Counter) -> str:
    """在一页 md 上：过滤 severe 表、给公式加编号。"""
    if severe_flags:
        blocks = list(TABLE_BLOCK.finditer(md))
        # 从后往前替换，避免偏移错位
        for k in range(min(len(blocks), len(severe_flags)) - 1, -1, -1):
            if k < len(severe_flags) and severe_flags[k]:
                m = blocks[k]
                md = md[:m.start()] + "[表格：结构识别质量不足，已过滤]" + md[m.end():]
                st["tables_masked"] += 1

    if numbers and res:
        blocks = res.get("parsing_res_list") or []
        fblocks = [b for b in blocks if b.get("block_label") == "formula"]
        ftexts = [(b.get("block_content") or "") for b in fblocks]
        # 首页解析：md 里的 $$...$$ 与 parsing_res_list 的 formula 块按顺序对应
        spans = list(DISPLAY_MATH.finditer(md))
        if len(spans) == len(fblocks):
            # 从后往前替换，避免偏移错位
            for k in range(len(spans) - 1, -1, -1):
                bi = None
                # 找到该 formula 块在 blocks 里的下标
                for off, b in enumerate(blocks):
                    if b is fblocks[k]:
                        bi = off
                        break
                num = numbers.get(bi) if bi is not None else None
                if not num:
                    continue
                norm_md = re.sub(r"\s+", "", spans[k].group(1))
                norm_blk = re.sub(r"\s+", "", ftexts[k])
                if norm_md != norm_blk:
                    st["number_mismatch"] += 1
                    continue
                m = spans[k]
                md = md[:m.start()] + "$$" + ftexts[k] + " \\qquad " + num + "$$" + md[m.end():]
                st["numbers_attached"] += 1
        else:
            # 数量对不上，退回逐条内容搜索（容忍空白差异）
            for off, b in enumerate(blocks):
                if b.get("block_label") != "formula":
                    continue
                num = numbers.get(off)
                if not num:
                    continue
                content = (b.get("block_content") or "").strip()
                if not content:
                    continue
                pat = re.compile(r"\$\$\s*" + re.escape(content) + r"\s*\$\$")
                m = pat.search(md)
                if not m:
                    st["number_miss"] += 1
                    continue
                md = md[:m.start()] + "$$" + content + " \\qquad " + num + "$$" + md[m.end():]
                st["numbers_attached"] += 1
    return md


def build_book(book: Path, out: Path, filter_tables: bool, attach_numbers: bool):
    """处理一本书，写出 jsonl，返回 (book_name, stats dict)。"""
    global _B64
    if _B64 is None:
        _B64 = import_64()
    b64 = _B64
    rows, st = [], Counter()
    buf, meta = [], {"pages": [], "formula": 0, "table": 0, "figures": 0,
                     "bad_tables": 0}
    book_name = book.name

    def flush():
        nonlocal buf, meta
        text = "\n\n".join(buf).strip()
        if text:
            rows.append({"text": text, "meta": {
                "book_id": book_name, "pages": meta["pages"],
                "formula": meta["formula"], "table": meta["table"],
                "figures": meta["figures"], "bad_tables": meta["bad_tables"],
                "source": "PP-StructureV3@200dpi+hq"}})
            st["chunks"] += 1
            st["chars"] += len(text)
        buf, meta = [], {"pages": [], "formula": 0, "table": 0, "figures": 0,
                         "bad_tables": 0}

    for page, md_path, res_path in b64.page_files(book):
        st["pages"] += 1
        try:
            md = b64.clean_md(md_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            st["read_error"] += 1
            continue
        q = b64.page_quality(md, res_path)
        if q["bad"]:
            st["skipped_short"] += 1
            continue

        res = None
        if res_path.exists():
            try:
                res = json.loads(res_path.read_text(encoding="utf-8"))
            except Exception:
                res = None

        key = (book_name, page)
        severe_flags = None
        if filter_tables and key in _TABLE_QC:
            severe_flags = [bool(r.get("severe")) for r in _TABLE_QC[key]]
        numbers = None
        if attach_numbers and key in _NUM_PAIRS:
            numbers = {r["formula_index"]: (r.get("number_text") or r["number"])
                       for r in _NUM_PAIRS[key] if r.get("paired")}
        md = apply_page(md, res, severe_flags, numbers, st)

        for piece in b64.split_page(md):
            if len("\n\n".join(buf + [piece])) > b64.MAX_CHUNK_CHARS and buf:
                flush()
            buf.append(piece)
            meta["pages"].append(page)
            meta["formula"] += q["formula"]
            meta["table"] += q["table"]
            meta["figures"] += q["figure_caption"]
            if q.get("bad_table"):
                meta["bad_tables"] += 1
            if len("\n\n".join(buf)) >= b64.TARGET_CHUNK_CHARS:
                flush()
    flush()

    if rows:
        p = out / f"{book_name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        st["books"] = 1
    return book_name, dict(st)


def _worker(args):
    book, out, ft, an = args
    return build_book(book, out, ft, an)


_TABLE_QC = {}
_NUM_PAIRS = {}
_B64 = None


def sidecar_name(out: Path) -> Path:
    return out / "per-book-stats.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--filter-tables", default=True, action="store_true")
    ap.add_argument("--no-tables", dest="filter_tables", action="store_false")
    ap.add_argument("--attach-numbers", default=True, action="store_true")
    ap.add_argument("--no-numbers", dest="attach_numbers", action="store_false")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="并行进程数（按书本分片）")
    ap.add_argument("--resume", action="store_true", help="跳过已有输出文件的书")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    global _TABLE_QC, _NUM_PAIRS
    _TABLE_QC = load_jsonl(TABLE_QC) if args.filter_tables else {}
    _NUM_PAIRS = load_jsonl(NUM_PAIRS) if args.attach_numbers else {}
    print(f"table QC pages {len(_TABLE_QC)}, number pages {len(_NUM_PAIRS)}", flush=True)

    books = sorted(d for d in ROOT.iterdir() if d.is_dir())
    if args.limit:
        books = books[: args.limit]
    if args.resume:
        before = len(books)
        books = [b for b in books if not (out / f"{b.name}.jsonl").exists()]
        print(f"resume: skip {before - len(books)} done books, {len(books)} left",
              flush=True)

    total = Counter()
    per_book = {}
    sidecar = (out / "per-book-stats.jsonl").open("a", encoding="utf-8")
    tasks = [(b, out, args.filter_tables, args.attach_numbers) for b in books]

    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for i, (name, st) in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1), 1):
                sidecar.write(json.dumps({"book": name, **st}, ensure_ascii=False) + "\n")
                if st.get("books"):
                    total.update(st)
                    per_book[name] = st
                if i % 50 == 0:
                    print(f"[{i}/{len(tasks)}] books={total['books']} chunks={total['chunks']} "
                          f"masked_tables={total['tables_masked']} "
                          f"numbers={total['numbers_attached']}", flush=True)
    else:
        for i, t in enumerate(tasks, 1):
            name, st = _worker(t)
            sidecar.write(json.dumps({"book": name, **st}, ensure_ascii=False) + "\n")
            if st.get("books"):
                total.update(st)
                per_book[name] = st
            if i % 50 == 0:
                print(f"[{i}/{len(tasks)}] books={total['books']} chunks={total['chunks']} "
                      f"masked_tables={total['tables_masked']} "
                      f"numbers={total['numbers_attached']}", flush=True)
    sidecar.close()

    # 汇总时把 sidecar 里历史的也算上（支持 resume 后重算 total）
    agg = Counter()
    agg_book = {}
    with sidecar_name(out).open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = r.pop("book", None)
            if not r.get("books"):
                continue
            agg.update(r)
            agg_book[name] = r
    total = agg
    per_book = agg_book

    summary = {
        "books": total["books"], "pages": total["pages"],
        "chunks": total["chunks"], "chars": total["chars"],
        "avg_chunk_chars": round(total["chars"] / max(1, total["chunks"]), 1),
        "tables_masked": total["tables_masked"],
        "numbers_attached": total["numbers_attached"],
        "number_miss": total["number_miss"],
        "number_mismatch": total["number_mismatch"],
        "skipped_short": total["skipped_short"],
        "workers": args.workers,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out / "stats.json").write_text(json.dumps(
        {"summary": summary, "per_book": per_book}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
