#!/usr/bin/env python3
"""RAG 检索测试：查询 → top-k passage（书名/页码/片段）。"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/ai4e-hermes/ai4ellm/data/rag-pilot")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--query", action="append", default=[])
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if not args.query:
        args.query = ["锅炉排烟温度一般控制在多少", "风力发电机地基基础设计有哪些要求"]

    import faiss
    from sentence_transformers import SentenceTransformer

    index = faiss.read_index(str(Path(args.dir) / "index.faiss"))
    rows = [json.loads(l) for l in open(Path(args.dir) / "passages.jsonl", encoding="utf-8")]
    model = SentenceTransformer(args.model, device=args.device)
    model.max_seq_length = 1024

    for q in args.query:
        v = model.encode([q], normalize_embeddings=True, convert_to_numpy=True)
        v = np.asarray(v, dtype=np.float32)
        scores, ids = index.search(v, args.topk)
        print("=" * 30, q)
        for s, i in zip(scores[0], ids[0]):
            r = rows[int(i)]
            print(f"  [{s:.3f}] {r['book_id'][:60]} p{r['page']}")
            print("   ", r["text"][:180].replace("\n", " "))
        print()


if __name__ == "__main__":
    main()
