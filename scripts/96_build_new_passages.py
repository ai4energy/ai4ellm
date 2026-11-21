#!/usr/bin/env python3
"""从暂存书中抽取文本层页，切 passage（400–800 字符），输出去重前的 RAG 语料。

输入：data/new-books-20261115/textlayer.tsv（verdict=text/mixed）
输出：data/rag-new-20261115/{passages.jsonl,books.jsonl,stats.json}
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("/data/home/ai4e-hermes/books-inbox-20261115")
MAP = BASE / "mapping.tsv"
TL = Path("/home/ai4e-hermes/ai4ellm/data/new-books-20261115/textlayer.tsv")
OUT = Path("/home/ai4e-hermes/ai4ellm/data/rag-new-20261115")
SENT = re.compile(r"(?<=[。！？!?；;])")
PAGENO = re.compile(r"^\s*[-—–]?\s*\d{1,4}\s*[-—–]?\s*$")


def clean_page(text):
    text = text.replace(" ", " ").replace("　", " ")
    lines = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or PAGENO.match(ln):
            continue
        lines.append(ln)
    return lines


def split_text(text, target=450, maxc=800):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces = []
    for p in paras:
        if len(p) <= maxc:
            pieces.append(p)
            continue
        buf = ""
        for s in SENT.split(p):
            if not s:
                continue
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
    return [x for x in out if len(x) >= 80]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--textlayer", default=str(TL))
    ap.add_argument("--mapping", default=str(MAP))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--min-cpp", type=float, default=150)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import fitz

    meta = {}
    for r in csv.DictReader(open(args.mapping, encoding="utf-8"), delimiter="\t"):
        meta[(r["category"], r["new_name"])] = r
    rows = [r for r in csv.DictReader(open(args.textlayer, encoding="utf-8"),
                                      delimiter="\t")
            if r["verdict"] in ("text", "mixed") and float(r["chars_per_page"])
            >= args.min_cpp]

    st = Counter()
    with (out / "passages.jsonl").open("w", encoding="utf-8") as fp, \
            (out / "books.jsonl").open("w", encoding="utf-8") as fb:
        for bi, r in enumerate(rows, 1):
            m = meta.get((r["category"], r["new_name"]), {})
            path = BASE / r["category"] / r["new_name"]
            book_id = "nb__" + (m.get("sha256") or hashlib.sha1(
                str(path).encode()).hexdigest())[:12]
            try:
                d = fitz.open(path)
            except Exception:
                st["open_error"] += 1
                continue
            pages = []
            for p in d:
                pages.append(clean_page(p.get_text() or ""))
            d.close()
            npages = len(pages)
            if npages < 3:
                st["too_short"] += 1
                continue
            # 页眉页脚：短行在 >30% 页面重复出现
            cnt = Counter()
            for lines in pages:
                for ln in set(lines):
                    if len(ln) <= 80:
                        cnt[ln] += 1
            hf = {ln for ln, c in cnt.items() if npages >= 10 and c / npages > 0.3
                  and not re.search(r"[。！？.!?；;]$", ln)}
            nrec = 0
            for pi, lines in enumerate(pages, 1):
                text = "\n".join(ln for ln in lines if ln not in hf)
                for k, piece in enumerate(split_text(text)):
                    rec = {"id": f"{book_id}#p{pi}#{k}", "text": piece,
                           "book_id": book_id, "page": f"p{pi}", "chars": len(piece),
                           "title": m.get("title") or "",
                           "lang": m.get("lang") or ""}
                    fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    nrec += 1
            if nrec:
                fb.write(json.dumps({"book_id": book_id,
                                     "title": m.get("title") or "",
                                     "author": m.get("author") or "",
                                     "year": m.get("year") or "",
                                     "publisher": m.get("publisher") or "",
                                     "lang": m.get("lang") or "",
                                     "category": r["category"],
                                     "pages": npages,
                                     "sha256": m.get("sha256") or "",
                                     "source_path": m.get("source_path") or "",
                                     "new_name": r["new_name"],
                                     "passages": nrec}, ensure_ascii=False) + "\n")
                st["books"] += 1
                st["passages"] += nrec
            st["pages"] += npages
            if bi % 50 == 0:
                print(f"[{bi}/{len(rows)}] books={st['books']} passages={st['passages']}",
                      flush=True)
    (out / "stats.json").write_text(json.dumps(dict(st), ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps(dict(st), ensure_ascii=False))


if __name__ == "__main__":
    main()
