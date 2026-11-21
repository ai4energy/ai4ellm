#!/usr/bin/env python3
"""多查询改写 + 检索评测（页级 recall）。"""
import argparse
import json
import re
import urllib.request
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


def expand(port, model, q, n=2):
    key_path = Path.home() / ".config" / "vllm.key"
    key = key_path.read_text().strip() if key_path.exists() else "not-needed"
    prompt = (f"把下面的问题改写成 {n} 个不同的问法，保持含义不变，"
              "每行一个，不要编号、不要解释：\n" + q)
    body = json.dumps({"model": model, "temperature": 0.3, "max_tokens": 200,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body, headers={
                                     "Content-Type": "application/json",
                                     "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=120) as r:
        text = json.loads(r.read())["choices"][0]["message"]["content"]
    out = [x.strip(" -*0123456789.、") for x in text.splitlines() if len(x.strip()) > 6]
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/ai4e-hermes/ai4ellm/data/rag-cn-all")
    ap.add_argument("--qa", default="/home/ai4e-hermes/ai4ellm/data/rag-qa-paraphrase/qa-mapped-cnall.jsonl")
    ap.add_argument("--port", type=int, default=18110)
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--n-expand", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import bm25s
    import faiss
    from sentence_transformers import CrossEncoder, SentenceTransformer

    d = Path(args.dir)
    rows = [json.loads(l) for l in open(d / "passages.jsonl", encoding="utf-8")]
    index = faiss.read_index(str(d / "index.faiss"))
    bm25 = bm25s.BM25.load(str(d / "bm25"))
    enc = SentenceTransformer("/data/models/llm/bge-m3", device=args.device)
    cross = CrossEncoder("/data/models/llm/bge-reranker-v2-m3", device=args.device)
    qa = [json.loads(l) for l in open(args.qa, encoding="utf-8")]

    def page_hit(ranking, gold, k):
        g = rows[gold]
        return any(rows[i]["book_id"] == g["book_id"] and rows[i]["page"] == g["page"]
                   for i in ranking[:k])

    agg = {"expand": {1: 0, 5: 0, 10: 0}, "expand_rerank": {1: 0, 5: 0, 10: 0}}
    for n, r in enumerate(qa, 1):
        q = r["q"]
        gold = int(r["gold_idx"])
        queries = [q] + expand(args.port, args.model, q, args.n_expand)
        lists = []
        for qq in queries:
            qv = np.asarray(enc.encode([qq], normalize_embeddings=True,
                                       convert_to_numpy=True), dtype=np.float32)
            _, di = index.search(qv, 100)
            lists.append([int(i) for i in di[0]])
            bi, _ = bm25.retrieve([tokenize(qq)], k=100, show_progress=False)
            lists.append([int(i) for i in bi[0]])
        cand = rrf(lists)[: args.topk]
        scores = cross.predict([(q, rows[i]["text"]) for i in cand],
                               batch_size=32, show_progress_bar=False)
        ranked = [cand[j] for j in np.argsort(-np.asarray(scores))]
        for name, rk in (("expand", cand), ("expand_rerank", ranked)):
            for k in (1, 5, 10):
                if page_hit(rk, gold, k):
                    agg[name][k] += 1
        if n % 10 == 0:
            print(f"[{n}/{len(qa)}]", flush=True)

    n = len(qa)
    print("\nmethod           页级R@1  R@5    R@10")
    for m in ("expand", "expand_rerank"):
        print(f"{m:15s} {agg[m][1]/n:7.2%} {agg[m][5]/n:6.2%} {agg[m][10]/n:6.2%}")


if __name__ == "__main__":
    main()
