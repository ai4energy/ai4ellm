#!/usr/bin/env python3
"""嵌入英文扩充 passage（断点续跑）+ 英文大库中文页，最终建英文 FAISS。

- base-emb.npy 已覆盖前 N 行；只嵌 N 之后
- 每 50,000 条一个 shard，已存在则跳过
- 结束拼 emb.npy + IndexFlatIP
- 同时嵌 zh-extra-dedup.jsonl → zh 索引的 extra-emb.npy
输出 data/rag-en-dedup-20261116/{emb.npy,index.faiss,stats.json}
"""
import argparse
import json
import time
from pathlib import Path

EN = Path("/home/ai4e-hermes/ai4ellm/data/rag-en-dedup-20261116")
ZH = Path("/home/ai4e-hermes/ai4ellm/data/rag-zh-20261116")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en", default=str(EN))
    ap.add_argument("--zh", default=str(ZH))
    ap.add_argument("--model", default="/data/models/llm/qwen3-embedding-0.6b")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--shard", type=int, default=50000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-zh", action="store_true")
    args = ap.parse_args()
    en, zh = Path(args.en), Path(args.zh)
    shards_dir = en / "emb-shards"
    shards_dir.mkdir(exist_ok=True)

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    base = np.load(en / "base-emb.npy", mmap_mode="r")
    start = base.shape[0]
    texts = []
    with open(en / "passages.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            texts.append(json.loads(line)["text"])
    n = len(texts)
    print(json.dumps({"base": int(start), "to_embed": n}), flush=True)

    model = SentenceTransformer(args.model, device=args.device)
    model.max_seq_length = 1024
    t_all = time.perf_counter()
    for s in range(0, n, args.shard):
        out = shards_dir / f"{start + s:08d}.npy"
        k = min(args.shard, n - s)
        if out.exists():
            try:
                old = np.load(out, mmap_mode="r")
                if old.shape[0] == k:
                    print(f"skip {out.name}", flush=True)
                    continue
            except Exception:
                pass
        t0 = time.perf_counter()
        e = model.encode(texts[s:s + k], batch_size=args.batch,
                         normalize_embeddings=True, convert_to_numpy=True,
                         show_progress_bar=False)
        np.save(out, np.asarray(e, dtype=np.float32))
        print(f"shard {out.name} {k} in {time.perf_counter()-t0:.0f}s "
              f"({k/max(1e-9,time.perf_counter()-t0):.0f}/s)", flush=True)
    del model
    torch.cuda.empty_cache()

    shard_files = sorted(shards_dir.glob("*.npy"))
    parts = [np.asarray(base, dtype=np.float32)]
    total = int(base.shape[0])
    for p in shard_files:
        a = np.load(p)
        parts.append(a)
        total += a.shape[0]
    emb = np.concatenate(parts, axis=0)
    n_lines = sum(1 for _ in open(en / "passages.jsonl", encoding="utf-8"))
    assert total == n_lines, (total, n_lines)
    np.save(en / "emb.npy", emb)
    import faiss
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(en / "index.faiss"))
    print(f"en index {index.ntotal} in {time.perf_counter()-t_all:.0f}s", flush=True)

    if not args.skip_zh:
        zpath = zh / "zh-extra-dedup.jsonl"
        if zpath.exists():
            ztexts = [json.loads(l)["text"] for l in open(zpath, encoding="utf-8")]
            model = SentenceTransformer(args.model, device=args.device)
            model.max_seq_length = 1024
            ze = model.encode(ztexts, batch_size=args.batch, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
            np.save(zh / "extra-emb.npy", np.asarray(ze, dtype=np.float32))
            print(f"zh extra emb {ze.shape}", flush=True)
    stats = {"en_total": int(index.ntotal), "base": int(start), "new": int(total - start)}
    (en / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
