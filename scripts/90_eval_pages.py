#!/usr/bin/env python3
"""按“页”评测：rerank 后先按 (书,页) 去重，再算页级 recall@k（更贴近实际返回）。"""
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
    ap.add_argument("--dir", required=True)
    ap.add_argument("--qa", required=True)
    ap.add_argument("--embed-model", default="/data/models/llm/qwen3-embedding-0.6b")
    ap.add_argument("--embed-dtype", default="", choices=["", "bf16", "fp16"])
    ap.add_argument("--query-prefix", default="")
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import bm25s
    import faiss
    from sentence_transformers import CrossEncoder, SentenceTransformer

    d = Path(args.dir)
    rows = [json.loads(l) for l in open(d / "passages.jsonl", encoding="utf-8")]
    index = faiss.read_index(str(d / "index.faiss"))
    bm25 = bm25s.BM25.load(str(d / "bm25"))
    kw = {}
    if args.embed_dtype == "bf16":
        import torch
        kw["model_kwargs"] = {"torch_dtype": torch.bfloat16}
    enc = SentenceTransformer(args.embed_model, device=args.device, **kw)
    cross = CrossEncoder("/data/models/llm/bge-reranker-v2-m3", device=args.device)
    qa = [json.loads(l) for l in open(args.qa, encoding="utf-8")]

    page_hit = {1: 0, 5: 0, 10: 0}
    group_hit = {}
    for n, r in enumerate(qa, 1):
        q, gold = r["q"], int(r["gold_idx"])
        g = rows[gold]
        grp = r.get("stratum") or r.get("category") or ""
        qv = np.asarray(enc.encode([args.query_prefix + q], normalize_embeddings=True,
                                   convert_to_numpy=True), dtype=np.float32)
        _, di = index.search(qv, args.topk)
        dense = [int(i) for i in di[0]]
        bi, _ = bm25.retrieve([tokenize(q)], k=args.topk, show_progress=False)
        bm = [int(i) for i in bi[0]]
        cand = rrf([dense, bm])[:50]
        sc = cross.predict([(q, rows[i]["text"]) for i in cand],
                           batch_size=32, show_progress_bar=False)
        ranked = [cand[j] for j in np.argsort(-np.asarray(sc))]
        pages, seen = [], set()
        for i in ranked:
            key = (rows[i]["book_id"], rows[i]["page"])
            if key in seen:
                continue
            seen.add(key)
            pages.append(key)
        for k in (1, 5, 10):
            if (g["book_id"], g["page"]) in pages[:k]:
                page_hit[k] += 1
                if grp:
                    group_hit.setdefault(grp, {1: 0, 5: 0, 10: 0})[k] += 1
        if grp:
            group_hit.setdefault(grp, {1: 0, 5: 0, 10: 0})
            group_hit[grp]["n"] = group_hit[grp].get("n", 0) + 1
        if n % 20 == 0:
            print(f"[{n}/{len(qa)}]", flush=True)

    n = len(qa)
    print("\n页级(dedup)  R@1    R@5    R@10")
    print(f"             {page_hit[1]/n:6.2%} {page_hit[5]/n:6.2%} {page_hit[10]/n:6.2%}")
    for g, h in sorted(group_hit.items()):
        m = h.get("n", 0) or 1
        print(f"  {g:10s} {h[1]/m:6.2%} {h[5]/m:6.2%} {h[10]/m:6.2%}  (n={h.get('n',0)})")


if __name__ == "__main__":
    main()
