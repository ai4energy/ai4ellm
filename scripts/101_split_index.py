#!/usr/bin/env python3
"""把合并索引按 passage 语言拆成中文/英文两套（复用已有向量）。

中文：CJK 字数 >=30 或占比 >=10%；其余为英文。
输出：
  data/rag-zh-20261116     passages/emb/index.faiss/bm25
  data/rag-en-base-20261116 passages_en/emb_en.npy（待并入英文大库后再建 FAISS/BM25）
"""
import argparse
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


def is_zh(text):
    c = len(CJK.findall(text))
    return c >= 30 or c / max(1, len(text)) >= 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/ai4e-hermes/ai4ellm/data/rag-cn-all2-qwen06")
    ap.add_argument("--zh", default="/home/ai4e-hermes/ai4ellm/data/rag-zh-20261116")
    ap.add_argument("--en", default="/home/ai4e-hermes/ai4ellm/data/rag-en-base-20261116")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    src, zh, en = Path(args.src), Path(args.zh), Path(args.en)
    zh.mkdir(parents=True, exist_ok=True)
    en.mkdir(parents=True, exist_ok=True)

    import faiss
    import numpy as np

    rows = []
    idx_zh, idx_en = [], []
    with open(src / "passages.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if is_zh(r["text"]):
                idx_zh.append(i)
            else:
                idx_en.append(i)
    print(json.dumps({"total": len(idx_zh) + len(idx_en), "zh": len(idx_zh),
                      "en": len(idx_en)}), flush=True)

    emb = np.load(src / "emb.npy", mmap_mode="r")
    dim = emb.shape[1]

    # 向量切片
    e = np.empty((len(idx_zh), dim), dtype=np.float32)
    for k, i in enumerate(idx_zh):
        e[k] = emb[i]
    ee = np.empty((len(idx_en), dim), dtype=np.float32)
    for k, i in enumerate(idx_en):
        ee[k] = emb[i]

    # 一遍遍历同时写中文/英文 passage
    with open(src / "passages.jsonl", encoding="utf-8") as f, \
            (zh / "passages.jsonl").open("w", encoding="utf-8") as fz, \
            (en / "passages.jsonl").open("w", encoding="utf-8") as fe:
        jz = je = 0
        for i, line in enumerate(f):
            if jz < len(idx_zh) and i == idx_zh[jz]:
                fz.write(line)
                jz += 1
            elif je < len(idx_en) and i == idx_en[je]:
                fe.write(line)
                je += 1
    assert jz == len(idx_zh) and je == len(idx_en), (jz, je)

    np.save(zh / "emb.npy", e)
    index = faiss.IndexFlatIP(dim)
    index.add(e)
    faiss.write_index(index, str(zh / "index.faiss"))
    print(f"zh faiss {index.ntotal}", flush=True)
    np.save(en / "emb.npy", ee)
    print(f"en base saved {len(idx_en)}", flush=True)

    # BM25（中文）
    import bm25s
    texts = [json.loads(l)["text"] for l in open(zh / "passages.jsonl", encoding="utf-8")]
    with Pool(args.workers) as pool:
        tokens = list(pool.imap(tokenize, texts, chunksize=2000))
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=True)
    retriever.save(str(zh / "bm25"))
    stats = {"zh_passages": len(idx_zh), "en_base_passages": len(idx_en),
             "dim": dim, "src": str(src)}
    (zh / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
