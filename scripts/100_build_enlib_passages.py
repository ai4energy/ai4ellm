#!/usr/bin/env python3
"""把第一批英文大库（manifest batch=original，3,544 本）抽成页级 passage。

- 有原生文本层：PyMuPDF 按页抽取
- 仅 OCR：读取 corpus/ocr-20261102/gpu{2,3}/<stem>.jsonl（页级）
- 去页眉页脚、切 600–1000 字符、按 passage 标 lang（zh/en）
输出 data/rag-en-lib-20261116/{passages.jsonl,books.jsonl,stats.json}
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

MANIFEST = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
OCR_DIRS = [Path("/home/ai4e-hermes/corpus/ocr-20261102/gpu2"),
            Path("/home/ai4e-hermes/corpus/ocr-20261102/gpu3")]
OUT = Path("/home/ai4e-hermes/ai4ellm/data/rag-en-lib-20261116")
CJK = re.compile(r"[一-鿿]")
PAGENO = re.compile(r"^\s*[-—–]?\s*\d{1,4}\s*[-—–]?\s*$")
SENT_CN = re.compile(r"(?<=[。！？!?；;])")
SENT_EN = re.compile(r"(?<=[.!?])\s+")


def clean_lines(text):
    out = []
    for ln in text.replace(" ", " ").replace("　", " ").splitlines():
        ln = ln.strip()
        if ln and not PAGENO.match(ln):
            out.append(ln)
    return out


def split_text(text, target=600, maxc=1000):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces = []
    for p in paras:
        if len(p) <= maxc:
            pieces.append(p)
            continue
        sents = [s for s in re.split(SENT_EN, p) if s.strip()]
        buf = ""
        for s in sents:
            if len(s) > maxc:
                s = s[:maxc]
            if buf and len(buf) + len(s) + 1 > maxc:
                pieces.append(buf.strip())
                buf = s
            elif len(buf) >= target:
                pieces.append(buf.strip())
                buf = s
            else:
                buf = (buf + " " + s) if buf else s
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
    return [x for x in out if len(x) >= 120]


def page_texts(r):
    """返回 [(page_label, text), ...]"""
    path = r.get("source_path") or ""
    stem = os.path.splitext(os.path.basename(path))[0]
    if r.get("has_text") and os.path.exists(path):
        try:
            import fitz
            d = fitz.open(path)
            pages = []
            for i, p in enumerate(d):
                pages.append((f"p{i+1}", p.get_text() or ""))
            d.close()
            if sum(len(t) for _, t in pages) >= 500:
                return pages, "pdf"
        except Exception:
            pass
    for od in OCR_DIRS:
        j = od / f"{stem}.jsonl"
        if j.exists():
            pages = []
            for line in open(j, encoding="utf-8", errors="replace"):
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                pages.append((f"p{int(o.get('page', 0)) + 1}", o.get("text") or ""))
            if pages:
                return pages, "ocr"
    return [], "missing"


def process_chunk(args):
    ci, books = args
    out = OUT / "parts"
    out.mkdir(parents=True, exist_ok=True)
    st = Counter()
    with (out / f"part-{ci:03d}.jsonl").open("w", encoding="utf-8") as fp, \
            (out / f"books-{ci:03d}.jsonl").open("w", encoding="utf-8") as fb:
        for r in books:
            pages, src = page_texts(r)
            if not pages:
                st["missing"] += 1
                continue
            npages = len(pages)
            # 页眉页脚
            cnt = Counter()
            for _, text in pages:
                for ln in set(clean_lines(text)):
                    if len(ln) <= 100:
                        cnt[ln] += 1
            hf = {ln for ln, c in cnt.items() if npages >= 10 and c / npages > 0.3
                  and not re.search(r"[。！？.!?；;]$", ln)}
            nrec = 0
            for pi, (plabel, text) in enumerate(pages, 1):
                body = "\n".join(ln for ln in clean_lines(text) if ln not in hf)
                for k, piece in enumerate(split_text(body)):
                    c = len(CJK.findall(piece))
                    lang = "zh" if (c >= 30 or c / max(1, len(piece)) >= 0.10) else "en"
                    fp.write(json.dumps({
                        "id": f"{r['book_id']}#{plabel}#{k}", "text": piece,
                        "book_id": r["book_id"], "page": plabel, "chars": len(piece),
                        "title": r.get("title") or "", "lang": lang,
                        "source": "enlib", "extract": src}, ensure_ascii=False) + "\n")
                    nrec += 1
                    st[f"pass_{lang}"] += 1
            if nrec:
                fb.write(json.dumps({
                    "book_id": r["book_id"], "title": r.get("title") or "",
                    "author": r.get("author") or "", "year": r.get("year") or "",
                    "publisher": r.get("publisher") or "", "pages": npages,
                    "source_path": r.get("source_path") or "",
                    "extract": src, "passages": nrec,
                    "lang_guess": "zh" if npages and any(
                        len(CJK.findall(t)) > 20 for _, t in pages[:5]) else "en",
                }, ensure_ascii=False) + "\n")
                st["books"] += 1
            st["pages"] += npages
    return ci, dict(st)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--chunks", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parts").mkdir(exist_ok=True)

    books = []
    for line in open(MANIFEST, encoding="utf-8"):
        r = json.loads(line)
        if r.get("batch") == "original":
            books.append(r)
    if args.limit:
        books = books[:args.limit]
    print(f"books {len(books)}", flush=True)
    chunks = [(i, books[i::args.chunks]) for i in range(args.chunks)]
    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        for ci, st in pool.imap_unordered(process_chunk, chunks):
            print(f"part {ci} done {st}", flush=True)
    print(f"workers done in {time.perf_counter()-t0:.0f}s", flush=True)

    # 合并
    st = Counter()
    with (OUT / "passages.jsonl").open("w", encoding="utf-8") as fp, \
            (OUT / "books.jsonl").open("w", encoding="utf-8") as fb:
        for i in range(args.chunks):
            p = OUT / "parts" / f"part-{i:03d}.jsonl"
            if p.exists():
                with p.open(encoding="utf-8") as f:
                    for line in f:
                        fp.write(line)
                        st["passages"] += 1
            b = OUT / "parts" / f"books-{i:03d}.jsonl"
            if b.exists():
                with b.open(encoding="utf-8") as f:
                    for line in f:
                        fb.write(line)
                        st["books"] += 1
    (OUT / "stats.json").write_text(json.dumps(dict(st), ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps(dict(st), ensure_ascii=False))


if __name__ == "__main__":
    main()
