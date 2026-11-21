#!/usr/bin/env python3
"""RAG 检索评测：dense / BM25 / hybrid RRF / hybrid+rerank / MMR。

指标：gold passage 的 recall@1/5/10。
"""
import argparse
import json
from pathlib import Path

import numpy as np


def tokenize(text: str) -> list[str]:
    import re
    t = text.lower()
    latin = re.findall(r"[a-z0-9_./%+\-]{2,}", t)
    chars = re.findall(r"[一-鿿]", t)
    bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return latin + chars + bigrams


def rrf(rank_lists, k: int = 60):
    scores = {}
    for lst in rank_lists:
        for rank, idx in enumerate(lst):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def mmr(qv, cand, emb, lam: float, k: int):
    chosen = []
    cand = list(cand)
    while cand and len(chosen) < k:
        best, best_score = None, -1e9
        for i in cand:
            rel = float(np.dot(qv, emb[i]))
            sim = max((float(np.dot(emb[i], emb[j])) for j in chosen), default=0.0)
            score = lam * rel - (1 - lam) * sim
            if score > best_score:
                best, best_score = i, score
        chosen.append(best)
        cand.remove(best)
    return chosen


def recall_at(ranking, gold, ks=(1, 5, 10)):
    out = {}
    for k in ks:
        out[k] = 1 if gold in ranking[:k] else 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/ai4e-hermes/ai4ellm/data/rag-scale")
    ap.add_argument("--qa", default="/home/ai4e-hermes/ai4ellm/data/rag-qa/qa.jsonl")
    ap.add_argument("--embed-model", default="/data/models/llm/bge-m3")
    ap.add_argument("--embed-dtype", default="", choices=["", "bf16", "fp16"])
    ap.add_argument("--rerank-model", default="/data/models/llm/bge-reranker-v2-m3")
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--query-prefix", default="",
                    help="query 侧指令前缀（Qwen3-Embedding 用）")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    d = Path(args.dir)

    import bm25s
    import faiss
    from sentence_transformers import CrossEncoder, SentenceTransformer

    rows = [json.loads(l) for l in open(d / "passages.jsonl", encoding="utf-8")]
    emb = np.load(d / "emb.npy")
    index = faiss.read_index(str(d / "index.faiss"))
    bm25 = bm25s.BM25.load(str(d / "bm25"))
    kw = {}
    if args.embed_dtype == "bf16":
        import torch
        kw["model_kwargs"] = {"torch_dtype": torch.bfloat16}
    enc = SentenceTransformer(args.embed_model, device=args.device, **kw)
    cross = CrossEncoder(args.rerank_model, device=args.device)

    qa = [json.loads(l) for l in open(args.qa, encoding="utf-8")]
    print(f"passages={len(rows)} questions={len(qa)}", flush=True)

    methods = ["dense", "bm25", "hybrid", "hybrid_rerank", "hybrid_rerank_mmr"]
    agg = {m: {k: 0 for k in (1, 5, 10)} for m in methods}
    agg_page = {m: {k: 0 for k in (1, 5, 10)} for m in methods}

    for n, r in enumerate(qa, 1):
        q = r["q"]
        gold = int(r["gold_idx"])
        qv = np.asarray(enc.encode([args.query_prefix + q], normalize_embeddings=True,
                                   convert_to_numpy=True), dtype=np.float32)[0]
        dense_s, dense_i = index.search(qv.reshape(1, -1), args.topk)
        dense = [int(i) for i in dense_i[0]]
        # 注意 bm25s.retrieve 返回 (indices, scores)，顺序和常见 API 相反
        bm_i, bm_s = bm25.retrieve([tokenize(q)], k=args.topk, show_progress=False)
        bm = [int(i) for i in bm_i[0]]
        hybrid = rrf([dense, bm])[: args.topk]
        # rerank
        pairs = [(q, rows[i]["text"]) for i in hybrid]
        rs = cross.predict(pairs, batch_size=32, show_progress_bar=False)
        reranked = [hybrid[j] for j in np.argsort(-np.asarray(rs))]
        mmr_rank = mmr(qv, reranked[:20], emb, 0.7, 5)
        rankings = {"dense": dense, "bm25": bm, "hybrid": hybrid,
                    "hybrid_rerank": reranked, "hybrid_rerank_mmr": mmr_rank}
        g = rows[gold]
        for m, rk in rankings.items():
            hit = recall_at(rk, gold)
            for k, v in hit.items():
                agg[m][k] += v
            for k in (1, 5, 10):
                if any(rows[i]["book_id"] == g["book_id"] and rows[i]["page"] == g["page"]
                       for i in rk[:k]):
                    agg_page[m][k] += 1
        if n % 10 == 0:
            print(f"[{n}/{len(qa)}]", flush=True)

    print("\nmethod            R@1    R@5    R@10   | 页级 R@1  R@5    R@10")
    for m in methods:
        n = len(qa)
        print(f"{m:18s} {agg[m][1]/n:5.2%} {agg[m][5]/n:5.2%} {agg[m][10]/n:5.2%}"
              f"   |  {agg_page[m][1]/n:6.2%} {agg_page[m][5]/n:5.2%} {agg_page[m][10]/n:5.2%}")
    out = {m: {str(k): v / len(qa) for k, v in agg[m].items()} for m in methods}
    (Path(args.qa).parent / "retrieval_eval.json").write_text(
        json.dumps({"questions": len(qa), "recall": out}, ensure_ascii=False, indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    main()
