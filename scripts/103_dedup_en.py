#!/usr/bin/env python3
"""英文语料精确去重并重建 BM25（保留 base 向量对齐）。

- 规范化空白/大小写后 blake2b 哈希，保留首次出现（base 优先于 enlib）
- base 段保留行索引用于切 emb.npy；输出 base-emb.npy
输出 data/rag-en-dedup-20261116/{passages.jsonl,base-emb.npy,bm25,stats.json}
"""
import argparse
import hashlib
import json
import re
from multiprocessing import Pool
from pathlib import Path

CJK = re.compile(r"[一-鿿]")
LATIN = re.compile(r"[a-z0-9_./%+\-]{2,}")


def tokenize(text):
    t = text.lower()
    latin = LATIN.findall(t)
    chars = CJK.findall(t)
    return latin + chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def h(text):
    t = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.blake2b(t.encode(), digest_size=8).digest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/home/ai4e-hermes/ai4ellm/data/rag-en-base-20261116")
    ap.add_argument("--src", default="/home/ai4e-hermes/ai4ellm/data/rag-en-20261116")
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/data/rag-en-dedup-20261116")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    base, src, out = Path(args.base), Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    seen = set()
    kept_base = []
    n_base = n_base_dup = 0
    with (out / "passages.jsonl").open("w", encoding="utf-8") as fo:
        with open(base / "passages.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                n_base += 1
                k = h(r["text"])
                if k in seen:
                    n_base_dup += 1
                    continue
                seen.add(k)
                kept_base.append(i)
                fo.write(line)
        n_lib = n_lib_dup = 0
        for i, line in enumerate(open(src / "passages.jsonl", encoding="utf-8")):
            if i < n_base:
                continue  # 前 n_base 行已处理
            r = json.loads(line)
            n_lib += 1
            k = h(r["text"])
            if k in seen:
                n_lib_dup += 1
                continue
            seen.add(k)
            fo.write(line)
    print(json.dumps({"base": n_base, "base_dups": n_base_dup,
                      "enlib": n_lib, "enlib_dups": n_lib_dup}), flush=True)

    emb = np.load(base / "emb.npy", mmap_mode="r")
    e = np.empty((len(kept_base), emb.shape[1]), dtype=np.float32)
    for k, i in enumerate(kept_base):
        e[k] = emb[i]
    np.save(out / "base-emb.npy", e)
    print(f"base-emb {e.shape}", flush=True)

    import bm25s
    texts = [json.loads(l)["text"] for l in open(out / "passages.jsonl", encoding="utf-8")]
    print(f"bm25 texts {len(texts)}", flush=True)
    with Pool(args.workers) as pool:
        tokens = list(pool.imap(tokenize, texts, chunksize=2000))
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=True)
    retriever.save(str(out / "bm25"))
    stats = {"base": n_base, "base_dups": n_base_dup,
             "enlib": n_lib, "enlib_dups": n_lib_dup,
             "kept": n_base - n_base_dup + n_lib - n_lib_dup}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
