#!/usr/bin/env python3
"""书级路由评测：先按书名+开头段落选 top-K 书，再在书内检索 passage。

同时报：gold 书是否在 top-K、页级 recall（routed vs 全库基线）。
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def tokenize(text):
    t = text.lower()
    latin = re.findall(r"[a-z0-9_./%+\-]{2,}", t)
    chars = re.findall(r"[一-鿿]", t)
    return latin + chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def rrf(lists, k=60):
    s = {}
    for lst in lists:
        for rank, idx in enumerate(lst):
            s[int(idx)] = s.get(int(idx), 0.0) + 1.0 / (k + rank + 1)
    return sorted(s, key=s.get, reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/ai4e-hermes/ai4ellm/data/rag-cn-all")
    ap.add_argument("--qa", default="/home/ai4e-hermes/ai4ellm/data/rag-qa-paraphrase/qa-mapped-cnall.jsonl")
    ap.add_argument("--ks", default="10,20,50")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    d = Path(args.dir)

    import bm25s
    import faiss
    from sentence_transformers import CrossEncoder, SentenceTransformer

    rows = [json.loads(l) for l in open(d / "passages.jsonl", encoding="utf-8")]
    index = faiss.read_index(str(d / "index.faiss"))
    bm25 = bm25s.BM25.load(str(d / "bm25"))
    enc = SentenceTransformer("/data/models/llm/bge-m3", device=args.device)
    cross = CrossEncoder("/data/models/llm/bge-reranker-v2-m3", device=args.device)
    qa = [json.loads(l) for l in open(args.qa, encoding="utf-8")]

    titles = {}
    man = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
    for line in open(man, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        titles[r.get("book_id")] = r.get("title") or ""

    books, profiles = [], {}
    for i, r in enumerate(rows):
        b = r["book_id"]
        if b not in profiles:
            profiles[b] = []
            books.append(b)
        if len(profiles[b]) < 8:
            profiles[b].append(r["text"])
    book_ids = books
    prof_texts = [(titles.get(b, "") + "\n" + "\n".join(profiles[b]))[:1500] for b in book_ids]
    book_emb = enc.encode(prof_texts, batch_size=32, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False)
    print(f"books={len(book_ids)} passages={len(rows)}", flush=True)

    ks = [int(x) for x in args.ks.split(",")]
    book_hit = {k: 0 for k in ks}
    page_hit = {k: {1: 0, 5: 0, 10: 0} for k in ks}
    base = {1: 0, 5: 0, 10: 0}

    def page_ok(ranking, gold, k):
        g = rows[gold]
        return any(rows[i]["book_id"] == g["book_id"] and rows[i]["page"] == g["page"]
                   for i in ranking[:k])

    for n, r in enumerate(qa, 1):
        q, gold = r["q"], int(r["gold_idx"])
        gb = rows[gold]["book_id"]
        qv = np.asarray(enc.encode([q], normalize_embeddings=True,
                                   convert_to_numpy=True), dtype=np.float32)
        bs = book_emb @ qv[0]
        order = np.argsort(-bs)
        for k in ks:
            if gb in [book_ids[j] for j in order[:k]]:
                book_hit[k] += 1
            allowed = {book_ids[j] for j in order[:k]}
            _, di = index.search(qv, 800)
            dense = [int(i) for i in di[0] if rows[int(i)]["book_id"] in allowed][:100]
            bi, _ = bm25.retrieve([tokenize(q)], k=800, show_progress=False)
            bm = [int(i) for i in bi[0] if rows[int(i)]["book_id"] in allowed][:100]
            cand = rrf([dense, bm])[:50]
            if not cand:
                continue
            sc = cross.predict([(q, rows[i]["text"]) for i in cand],
                               batch_size=32, show_progress_bar=False)
            ranked = [cand[j] for j in np.argsort(-np.asarray(sc))]
            for kk in (1, 5, 10):
                if page_ok(ranked, gold, kk):
                    page_hit[k][kk] += 1
        # baseline unrestricted
        _, di = index.search(qv, 50)
        dense = [int(i) for i in di[0]]
        bi, _ = bm25.retrieve([tokenize(q)], k=50, show_progress=False)
        bm = [int(i) for i in bi[0]]
        cand = rrf([dense, bm])[:50]
        sc = cross.predict([(q, rows[i]["text"]) for i in cand],
                           batch_size=32, show_progress_bar=False)
        ranked = [cand[j] for j in np.argsort(-np.asarray(sc))]
        for kk in (1, 5, 10):
            if page_ok(ranked, gold, kk):
                base[kk] += 1
        if n % 10 == 0:
            print(f"[{n}/{len(qa)}]", flush=True)

    n = len(qa)
    print("\nbook recall:", {k: f"{book_hit[k]/n:.1%}" for k in ks})
    print("K    页级R@1  R@5    R@10")
    for k in ks:
        print(f"{k:<4} {page_hit[k][1]/n:7.2%} {page_hit[k][5]/n:6.2%} {page_hit[k][10]/n:6.2%}")
    print(f"base {base[1]/n:7.2%} {base[5]/n:6.2%} {base[10]/n:6.2%}")


if __name__ == "__main__":
    main()
