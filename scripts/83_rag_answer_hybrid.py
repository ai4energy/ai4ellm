#!/usr/bin/env python3
"""现代 RAG demo：dense + BM25 → RRF → rerank → 去重 → 带引用回答。"""
import argparse
import json
import re
import urllib.request
from pathlib import Path

import numpy as np

SYSTEM = ("你是能源领域资料助手。只根据给定的检索资料回答；"
          "每条结论后用 [编号] 标注出处；资料不足时明确说“资料中没有找到”。"
          "不要编造资料以外的事实。")


def tokenize(text: str) -> list[str]:
    t = text.lower()
    latin = re.findall(r"[a-z0-9_./%+\-]{2,}", t)
    chars = re.findall(r"[一-鿿]", t)
    return latin + chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def rrf(rank_lists, k: int = 60):
    scores = {}
    for lst in rank_lists:
        for rank, idx in enumerate(lst):
            scores[int(idx)] = scores.get(int(idx), 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def chat(port: int, model: str, messages, max_tokens=1024):
    key_path = Path.home() / ".config" / "vllm.key"
    key = key_path.read_text().strip() if key_path.exists() else "not-needed"
    body = json.dumps({"model": model, "temperature": 0,
                       "max_tokens": max_tokens, "messages": messages}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body, headers={
                                     "Content-Type": "application/json",
                                     "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/ai4e-hermes/ai4ellm/data/rag-scale")
    ap.add_argument("--embed-model", default="/data/models/llm/bge-m3")
    ap.add_argument("--rerank-model", default="/data/models/llm/bge-reranker-v2-m3")
    ap.add_argument("--port", type=int, default=18110)
    ap.add_argument("--api-model", default="qwen3.8-27b")
    ap.add_argument("--query", action="append", default=[])
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if not args.query:
        args.query = ["锅炉排烟温度一般控制在多少", "锂离子电池热失控的原因"]

    import bm25s
    import faiss
    from sentence_transformers import CrossEncoder, SentenceTransformer

    d = Path(args.dir)
    rows = [json.loads(l) for l in open(d / "passages.jsonl", encoding="utf-8")]
    index = faiss.read_index(str(d / "index.faiss"))
    bm25 = bm25s.BM25.load(str(d / "bm25"))
    enc = SentenceTransformer(args.embed_model, device=args.device)
    cross = CrossEncoder(args.rerank_model, device=args.device)

    for q in args.query:
        qv = np.asarray(enc.encode([q], normalize_embeddings=True,
                                   convert_to_numpy=True), dtype=np.float32)
        _, di = index.search(qv, 30)
        dense = [int(i) for i in di[0]]
        bi, _ = bm25.retrieve([tokenize(q)], k=30, show_progress=False)
        bm = [int(i) for i in bi[0]]
        cand = rrf([dense, bm])[:24]
        scores = cross.predict([(q, rows[i]["text"]) for i in cand],
                               batch_size=32, show_progress_bar=False)
        ranked = [cand[j] for j in np.argsort(-np.asarray(scores))]
        picked, per_book = [], {}
        for i in ranked:
            b = rows[i]["book_id"]
            if per_book.get(b, 0) >= 2:      # 每本书最多 2 条，防同页刷屏
                continue
            if any(rows[i]["text"][:80] == rows[j]["text"][:80] for j in picked):
                continue
            per_book[b] = per_book.get(b, 0) + 1
            picked.append(i)
            if len(picked) >= args.topk:
                break
        blocks = [f"[{n}] 《{rows[i]['book_id']}》 p{rows[i]['page']}\n{rows[i]['text']}"
                  for n, i in enumerate(picked, 1)]
        prompt = ("检索资料：\n\n" + "\n\n".join(blocks) +
                  f"\n\n问题：{q}\n请给出简洁回答，并用 [编号] 标注引用。")
        ans = chat(args.port, args.api_model,
                   [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt}])
        print("=" * 30, q)
        print(ans.strip())
        print("--- 引用来源:")
        for n, i in enumerate(picked, 1):
            print(f"  [{n}] {rows[i]['book_id'][:70]} p{rows[i]['page']}")
        print()


if __name__ == "__main__":
    main()
