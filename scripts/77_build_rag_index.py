#!/usr/bin/env python3
"""用 BGE-M3 给 RAG passage 建 FAISS 索引。

输入：data/rag-pilot/passages.jsonl
输出：data/rag-pilot/{emb.npy,index.faiss,passages.jsonl}

用法：
  CUDA_VISIBLE_DEVICES=1 .venv-rag/bin/python scripts/77_build_rag_index.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", default="/home/ai4e-hermes/ai4ellm/data/rag-pilot/passages.jsonl")
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/data/rag-pilot")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dtype", default="", choices=["", "bf16", "fp16"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import faiss
    import torch
    from sentence_transformers import SentenceTransformer

    rows = []
    with open(args.passages, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if args.limit and len(rows) >= args.limit:
                break
    print(f"passages: {len(rows)}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev} {torch.cuda.get_device_name(0) if dev=='cuda' else ''}", flush=True)
    kw = {}
    if args.dtype == "bf16":
        kw["model_kwargs"] = {"torch_dtype": torch.bfloat16}
    elif args.dtype == "fp16":
        kw["model_kwargs"] = {"torch_dtype": torch.float16}
    model = SentenceTransformer(args.model, device=dev, **kw)
    model.max_seq_length = 1024

    t0 = time.perf_counter()
    emb = model.encode([r["text"] for r in rows], batch_size=args.batch,
                       normalize_embeddings=True, show_progress_bar=True,
                       convert_to_numpy=True)
    emb = np.asarray(emb, dtype=np.float32)
    print(f"embed {emb.shape} in {time.perf_counter()-t0:.1f}s", flush=True)

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    out = Path(args.out)
    np.save(out / "emb.npy", emb)
    faiss.write_index(index, str(out / "index.faiss"))
    with (out / "passages.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"passages": len(rows), "dim": int(emb.shape[1]),
                      "index": str(out / "index.faiss")}), flush=True)


if __name__ == "__main__":
    main()
