#!/usr/bin/env python3
"""RAG 问答 demo：检索 passage → 调本地 vLLM → 带引用回答。"""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

SYSTEM = ("你是能源领域资料助手。只根据给定的检索资料回答；"
          "每条结论后用 [编号] 标注出处；资料不足时明确说“资料中没有找到”。"
          "不要编造资料以外的事实。")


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
    ap.add_argument("--dir", default="/home/ai4e-hermes/ai4ellm/data/rag-pilot")
    ap.add_argument("--model-path", default="/data/models/llm/bge-m3")
    ap.add_argument("--port", type=int, default=18110)
    ap.add_argument("--api-model", default="qwen3.8-27b")
    ap.add_argument("--query", action="append", default=[])
    ap.add_argument("--topk", type=int, default=6)
    args = ap.parse_args()
    if not args.query:
        args.query = ["锅炉排烟温度一般控制在多少", "锂离子电池热失控的原因"]

    import faiss
    from sentence_transformers import SentenceTransformer

    rows = [json.loads(l) for l in open(Path(args.dir) / "passages.jsonl", encoding="utf-8")]
    index = faiss.read_index(str(Path(args.dir) / "index.faiss"))
    model = SentenceTransformer(args.model_path, device="cuda:0")

    for q in args.query:
        v = np.asarray(model.encode([q], normalize_embeddings=True, convert_to_numpy=True),
                       dtype=np.float32)
        scores, ids = index.search(v, args.topk)
        ctx = []
        seen = set()
        for i, s in zip(ids[0], scores[0]):
            r = rows[int(i)]
            dedup_key = r["text"][:80]
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            ctx.append((r, float(s)))
        blocks = []
        for n, (r, s) in enumerate(ctx, 1):
            blocks.append(f"[{n}] 《{r['book_id']}》 p{r['page']}（score {s:.3f}）\n{r['text']}")
        prompt = ("检索资料：\n\n" + "\n\n".join(blocks) +
                  f"\n\n问题：{q}\n请给出简洁回答，并用 [编号] 标注引用。")
        ans = chat(args.port, args.api_model,
                   [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt}])
        print("=" * 30, q)
        print(ans.strip())
        print("--- 引用来源:")
        for n, (r, s) in enumerate(ctx, 1):
            print(f"  [{n}] {r['book_id'][:70]} p{r['page']}")
        print()


if __name__ == "__main__":
    main()
