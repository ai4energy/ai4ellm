#!/usr/bin/env python3
"""对比 Qwen3-Reranker 与 bge-reranker-v2-m3（同一候选集，页级 recall）。"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch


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


PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on "
          "the Query and the Instruct provided. Note that the answer can only be \"yes\" or "
          "\"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
INSTRUCT = "Given a Chinese energy-domain question, retrieve passages that answer it"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/ai4e-hermes/ai4ellm/data/rag-cn-all-qwen06")
    ap.add_argument("--qa", default="/home/ai4e-hermes/ai4ellm/data/rag-qa-paraphrase/qa-full-sameN.jsonl")
    ap.add_argument("--embed-model", default="/data/models/llm/qwen3-embedding-0.6b")
    ap.add_argument("--qwen-rerank", default="/data/models/llm/qwen3-reranker-0.6b")
    ap.add_argument("--bge-rerank", default="/data/models/llm/bge-reranker-v2-m3")
    ap.add_argument("--instruct", default=INSTRUCT)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import bm25s
    import faiss
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    d = Path(args.dir)
    rows = [json.loads(l) for l in open(d / "passages.jsonl", encoding="utf-8")]
    index = faiss.read_index(str(d / "index.faiss"))
    bm25 = bm25s.BM25.load(str(d / "bm25"))
    enc = SentenceTransformer(args.embed_model, device=args.device)
    bge = CrossEncoder(args.bge_rerank, device=args.device)
    qtok = AutoTokenizer.from_pretrained(args.qwen_rerank, padding_side="left")
    qmodel = AutoModelForCausalLM.from_pretrained(
        args.qwen_rerank, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
    yes_id = qtok.convert_tokens_to_ids("yes")
    no_id = qtok.convert_tokens_to_ids("no")
    qa = [json.loads(l) for l in open(args.qa, encoding="utf-8")]

    def qwen_scores(query, docs, batch=8):
        texts = [PREFIX + f"<Instruct>: {args.instruct}\n<Query>: {query}\n<Document>: {x}"
                 + SUFFIX for x in docs]
        out = []
        for i in range(0, len(texts), batch):
            encd = qtok(texts[i:i + batch], padding=True, truncation=True, max_length=1024,
                        return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = qmodel(**encd, logits_to_keep=1).logits[:, -1, :]
            out.append((logits[:, yes_id] - logits[:, no_id]).float().cpu().numpy())
        return np.concatenate(out)

    hit = {"qwen": {1: 0, 5: 0, 10: 0}, "bge": {1: 0, 5: 0, 10: 0}}
    for n, r in enumerate(qa, 1):
        q, gold = r["q"], int(r["gold_idx"])
        g = rows[gold]
        qv = np.asarray(enc.encode(["Instruct: " + INSTRUCT + "\nQuery: " + q],
                                   normalize_embeddings=True, convert_to_numpy=True),
                        dtype=np.float32)
        _, di = index.search(qv, args.topk)
        dense = [int(i) for i in di[0]]
        bi, _ = bm25.retrieve([tokenize(q)], k=args.topk, show_progress=False)
        bm = [int(i) for i in bi[0]]
        cand = rrf([dense, bm])[:50]
        docs = [rows[i]["text"] for i in cand]
        qs = qwen_scores(q, docs)
        bs = bge.predict([(q, x) for x in docs], batch_size=32, show_progress_bar=False)
        for name, sc in (("qwen", qs), ("bge", np.asarray(bs))):
            ranked = [cand[j] for j in np.argsort(-sc)]
            pages, seen = [], set()
            for i in ranked:
                key = (rows[i]["book_id"], rows[i]["page"])
                if key in seen:
                    continue
                seen.add(key)
                pages.append(key)
            for k in (1, 5, 10):
                if (g["book_id"], g["page"]) in pages[:k]:
                    hit[name][k] += 1
        if n % 10 == 0:
            print(f"[{n}/{len(qa)}]", flush=True)

    n = len(qa)
    print("\nreranker   页级R@1  R@5    R@10")
    for m in ("qwen", "bge"):
        print(f"{m:9s} {hit[m][1]/n:7.2%} {hit[m][5]/n:6.2%} {hit[m][10]/n:6.2%}")


if __name__ == "__main__":
    main()
