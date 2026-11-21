#!/usr/bin/env python3
"""补齐英文大库中因文本层过差而漏掉的 13 本：优先用已有 OCR 文本。

- 若原生文本 <100 字/页且存在 OCR jsonl，用 OCR
- 去重（对现有英文语料哈希）后追加到 rag-en-dedup passages.jsonl
- 重建 BM25、更新 stats
"""
import hashlib
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module
m100 = import_module("100_build_enlib_passages")

MANIFEST = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
EN = Path("/home/ai4e-hermes/ai4ellm/data/rag-en-dedup-20261116")
LIB = Path("/home/ai4e-hermes/ai4ellm/data/rag-en-lib-20261116")
CJK = re.compile(r"[一-鿿]")
LATIN = re.compile(r"[a-z0-9_./%+\-]{2,}")


def tokenize(text):
    t = text.lower()
    latin = LATIN.findall(t)
    chars = CJK.findall(t)
    return latin + chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def norm_hash(t):
    return hashlib.blake2b(re.sub(r"\s+", " ", t.strip().lower()).encode(),
                           digest_size=8).digest()


def pages_for(r):
    path = r.get("source_path") or ""
    stem = os.path.splitext(os.path.basename(path))[0]
    ocr = None
    for od in m100.OCR_DIRS:
        j = od / f"{stem}.jsonl"
        if j.exists():
            ocr = []
            for line in open(j, encoding="utf-8", errors="replace"):
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                ocr.append((f"p{int(o.get('page', 0)) + 1}", o.get("text") or ""))
            break
    native = None
    if path and os.path.exists(path):
        try:
            import fitz
            d = fitz.open(path)
            native = [(f"p{i+1}", p.get_text() or "") for i, p in enumerate(d)]
            d.close()
        except Exception:
            native = None
    if native:
        cpp = sum(len(t) for _, t in native) / max(1, len(native))
        if cpp >= 100 or not ocr:
            return native, "pdf"
    if ocr:
        return ocr, "ocr"
    return (native or []), "pdf-low"


def main():
    have = set(json.loads(l)["book_id"] for l in open(LIB / "books.jsonl", encoding="utf-8"))
    books = []
    for line in open(MANIFEST, encoding="utf-8"):
        r = json.loads(line)
        if r.get("batch") == "original" and r["book_id"] not in have:
            books.append(r)
    print("missing books", len(books), flush=True)

    seen = set()
    for line in open(EN / "passages.jsonl", encoding="utf-8"):
        seen.add(norm_hash(json.loads(line)["text"]))
    print("existing hashes", len(seen), flush=True)

    new_recs = []
    st = Counter()
    for r in books:
        pages, src = pages_for(r)
        if not pages:
            st["no_text"] += 1
            continue
        cnt = Counter()
        for _, t in pages:
            for ln in set(m100.clean_lines(t)):
                if len(ln) <= 100:
                    cnt[ln] += 1
        hf = {ln for ln, c in cnt.items() if len(pages) >= 10 and c / len(pages) > 0.3
              and not re.search(r"[。！？.!?；;]$", ln)}
        n = 0
        for pi, (pl, t) in enumerate(pages, 1):
            body = "\n".join(ln for ln in m100.clean_lines(t) if ln not in hf)
            for k, piece in enumerate(m100.split_text(body)):
                h = norm_hash(piece)
                if h in seen:
                    st["dup"] += 1
                    continue
                seen.add(h)
                c = len(CJK.findall(piece))
                lang = "zh" if (c >= 30 or c / max(1, len(piece)) >= 0.10) else "en"
                new_recs.append((json.dumps({
                    "id": f"{r['book_id']}#{pl}#{k}", "text": piece,
                    "book_id": r["book_id"], "page": pl, "chars": len(piece),
                    "title": r.get("title") or "", "lang": lang,
                    "source": "enlib", "extract": src}, ensure_ascii=False), lang))
                n += 1
        st["books"] += 1
        st[f"recs_{src}"] += n
        print(f"{src} {len(pages)}p {n}rec {r.get('title','')[:50]}", flush=True)

    with (EN / "passages.jsonl").open("a", encoding="utf-8") as f:
        for rec, _ in new_recs:
            f.write(rec + "\n")
    print(json.dumps({"added": len(new_recs), "added_zh": sum(1 for _, l in new_recs if l == "zh"),
                      **dict(st)}), flush=True)

    import bm25s
    texts = [json.loads(l)["text"] for l in open(EN / "passages.jsonl", encoding="utf-8")]
    with Pool(32) as pool:
        tokens = list(pool.imap(tokenize, texts, chunksize=2000))
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=True)
    retriever.save(str(EN / "bm25"))
    stats = json.loads((EN / "stats.json").read_text())
    stats["added_missing_books"] = len(new_recs)
    stats["kept"] = len(texts)
    (EN / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
