#!/usr/bin/env python3
"""把新书 passage 并入现有 RAG 索引：只嵌入新增部分，拼接后重建 FAISS/BM25。

输入：--old data/rag-cn-all-qwen06（passages.jsonl + emb.npy）
      --new data/rag-new-20261115/passages.jsonl
输出：--out data/rag-cn-all2-qwen06（passages.jsonl/emb.npy/index.faiss/bm25/stats.json）
"""
import argparse
import json
import re
import time
from pathlib import Path

CJK = re.compile(r"[一-鿿]")
LATIN = re.compile(r"[a-z0-9_./%+\-]{2,}")


def tokenize(text):
    t = text.lower()
    latin = LATIN.findall(t)
    chars = CJK.findall(t)
    return latin + chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="/home/ai4e-hermes/ai4ellm/data/rag-cn-all-qwen06")
    ap.add_argument("--new", default="/home/ai4e-hermes/ai4ellm/data/rag-new-20261115")
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/data/rag-cn-all2-qwen06")
    ap.add_argument("--model", default="/data/models/llm/qwen3-embedding-0.6b")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    old = Path(args.old)
    new = Path(args.new)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n_old = 0
    with open(old / "passages.jsonl", "rb") as f:
        for _ in f:
            n_old += 1
    emb_old = np.load(old / "emb.npy", mmap_mode="r")
    assert emb_old.shape[0] == n_old, (emb_old.shape, n_old)
    new_rows = list(read_jsonl(new / "passages.jsonl"))
    print(json.dumps({"old": n_old, "new": len(new_rows),
                      "dim": int(emb_old.shape[1])}), flush=True)

    model = SentenceTransformer(args.model, device=args.device)
    model.max_seq_length = 1024
    t0 = time.perf_counter()
    emb_new = model.encode([r["text"] for r in new_rows], batch_size=args.batch,
                           normalize_embeddings=True, convert_to_numpy=True,
                           show_progress_bar=True)
    emb_new = np.asarray(emb_new, dtype=np.float32)
    print(f"embed {emb_new.shape} in {time.perf_counter()-t0:.1f}s "
          f"({len(new_rows)/(time.perf_counter()-t0):.0f}/s)", flush=True)
    del model
    torch.cuda.empty_cache()

    emb = np.concatenate([np.asarray(emb_old, dtype=np.float32), emb_new], axis=0)
    np.save(out / "emb.npy", emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(out / "index.faiss"))
    print(f"faiss rows={index.ntotal}", flush=True)

    with (out / "passages.jsonl").open("w", encoding="utf-8") as fo:
        with open(old / "passages.jsonl", encoding="utf-8") as f:
            for line in f:
                fo.write(line)
        for r in new_rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")

    import bm25s
    from multiprocessing import Pool
    texts = [r["text"] for r in read_jsonl(out / "passages.jsonl")]
    print(f"bm25 tokenizing {len(texts)}", flush=True)
    t0 = time.perf_counter()
    with Pool(32) as pool:
        tokens = list(pool.imap(tokenize, texts, chunksize=2000))
    print(f"tokenize {time.perf_counter()-t0:.1f}s", flush=True)
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=True)
    retriever.save(str(out / "bm25"))
    stats = {"old": n_old, "new": len(new_rows), "total": n_old + len(new_rows),
             "dim": int(emb.shape[1]), "out": str(out)}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
