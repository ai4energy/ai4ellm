#!/usr/bin/env python3
"""为 RAG pilot 构建 passage 集：按页切分，保留书名+页码。

选书：从 cpt-hq 语料中挑 CJK 占比 > --min-cjk、字符数 > --min-chars 的中文书，
      按中文字符数取前 N 本。
切分：直接读 `structured-full-20261105/<book>/p<page>_0/p<page>/p<page>.md`，
      按页切 400–800 字符的 passage，页码精确。

输出：`data/rag-pilot/passages.jsonl`、`books.jsonl`、`stats.json`
"""
import argparse
import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

CJK = re.compile(r"[一-鿿]")
SENT = re.compile(r"(?<=[。！？!?；;])")
STRUCT = Path("/home/ai4e-hermes/corpus/structured-full-20261105")
CORPUS = Path("/home/ai4e-hermes/corpus/cpt-hq-20261113/pretrain.structure.jsonl")
MANIFEST = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
OUT = Path("/home/ai4e-hermes/ai4ellm/data/rag-pilot")


def import_64():
    spec = importlib.util.spec_from_file_location(
        "b64", "/home/ai4e-hermes/ai4ellm/scripts/64_build_structure_corpus.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pick_books(n: int, min_cjk: float, min_chars: int) -> list[str]:
    stats = defaultdict(lambda: [0, 0])  # chars, cjk
    with CORPUS.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            m = r.get("meta") or {}
            b = m.get("book_id")
            if not b:
                continue
            t = r.get("text") or ""
            stats[b][0] += len(t)
            stats[b][1] += len(CJK.findall(t))
    rows = []
    for b, (c, cj) in stats.items():
        if c >= min_chars and cj / max(1, c) >= min_cjk:
            rows.append((cj, c, b))
    rows.sort(reverse=True)
    return [b for _, _, b in rows[:n]]


def split_text(text: str, target: int, maxc: int) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces = []
    for p in paras:
        if len(p) <= maxc:
            pieces.append(p)
            continue
        sents = [s for s in SENT.split(p) if s]
        buf = ""
        for s in sents:
            if len(s) > maxc:
                s = s[:maxc]
            if buf and len(buf) + len(s) > maxc:
                pieces.append(buf.strip())
                buf = s
            elif len(buf) >= target:
                pieces.append(buf.strip())
                buf = s
            else:
                buf += s
        if buf.strip():
            pieces.append(buf.strip())
    out, buf = [], ""
    for p in pieces:
        if buf and len(buf) + len(p) + 2 > maxc:
            out.append(buf)
            buf = p
        elif len(buf) >= target:
            out.append(buf)
            buf = p
        else:
            buf = (buf + "\n\n" + p) if buf else p
    if buf:
        out.append(buf)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", type=int, default=30)
    ap.add_argument("--min-cjk", type=float, default=0.3)
    ap.add_argument("--min-chars", type=int, default=100000)
    ap.add_argument("--target", type=int, default=450)
    ap.add_argument("--max-chars", type=int, default=800)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    books = pick_books(args.books, args.min_cjk, args.min_chars)
    print(f"selected books: {len(books)}", flush=True)
    (out / "books.jsonl").write_text(
        "\n".join(json.dumps({"book_id": b}, ensure_ascii=False) for b in books) + "\n",
        encoding="utf-8")

    b64 = import_64()
    st = Counter()
    with (out / "passages.jsonl").open("w", encoding="utf-8") as f:
        for bi, book in enumerate(books, 1):
            bdir = STRUCT / book
            if not bdir.is_dir():
                st["missing_book"] += 1
                continue
            nbook = 0
            for page, md_path, res_path in b64.page_files(bdir):
                try:
                    md = b64.clean_md(md_path.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    st["read_error"] += 1
                    continue
                q = b64.page_quality(md, res_path)
                if q["bad"]:
                    st["skip_short"] += 1
                    continue
                for k, p in enumerate(split_text(md, args.target, args.max_chars)):
                    if len(p) < 80:
                        st["skip_tiny"] += 1
                        continue
                    rec = {"id": f"{book}#p{page}#{k}", "text": p,
                           "book_id": book, "page": page, "chars": len(p)}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    st["passages"] += 1
                    st["chars"] += len(p)
                    nbook += 1
            st["books"] += 1
            print(f"[{bi}/{len(books)}] {book[:50]} pages_ok passages={nbook}", flush=True)
    (out / "stats.json").write_text(json.dumps(dict(st), ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps(dict(st), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
