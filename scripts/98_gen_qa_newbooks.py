#!/usr/bin/env python3
"""从新书 passage 随机抽页，用本地 27B 生成“可由该页回答”的中文问题。

输出 data/rag-qa-newbooks/qa.jsonl，gold_idx 为合并索引中的绝对下标（旧库 707268 起）。
"""
import argparse
import json
import random
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

NEW = Path("/home/ai4e-hermes/ai4ellm/data/rag-new-20261115/passages.jsonl")
OUT = Path("/home/ai4e-hermes/ai4ellm/data/rag-qa-newbooks")
OFFSET = 707268
KEYFILE = Path.home() / ".config" / "vllm.key"

SYS = ("你是能源与动力工程领域的出题老师。阅读用户给出的书页原文，出一道具体的、"
       "必须依赖该原文才能回答的中文问题。问题要像真实用户提问，例如“某设备的作用是什么”"
       "“某参数取值是多少”“某种方法的原理是什么”。不要出现“原文”“这段文字”“本文”"
       "“上述材料”等词。只输出问题本身，不要解释。")
BAD = re.compile(r"原文|上述|这段|本文|该段|材料|请根据|根据书页")


def chat(port, model, key, prompt, max_tokens=100):
    body = json.dumps({"model": model, "temperature": 0.3, "max_tokens": max_tokens,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--port", type=int, default=18110)
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    key = KEYFILE.read_text().strip()

    by_book = defaultdict(list)
    idx = 0
    for line in open(NEW, encoding="utf-8"):
        r = json.loads(line)
        if 200 <= len(r["text"]) <= 1200 and not r["text"].lstrip().startswith(
                ("目录", "目 录", "前言", "序言")):
            by_book[r["book_id"]].append((idx, r))
        idx += 1
    random.seed(args.seed)
    books = random.sample(sorted(by_book), min(args.n, len(by_book)))
    out = []
    for bi, b in enumerate(books, 1):
        i, r = random.choice(by_book[b])
        prompt = f"书名：{r.get('title','')}\n页码：{r.get('page','')}\n原文：\n{r['text'][:1200]}"
        try:
            q = chat(args.port, args.model, key, prompt)
        except Exception as e:
            print("ERR", b, repr(e)[:100], flush=True)
            continue
        q = re.sub(r"^[\s\"“”'‘’]+|[\s\"“”'‘’]+$", "", q)
        q = q.splitlines()[0].strip() if q else ""
        if not (8 <= len(q) <= 120) or BAD.search(q):
            print("SKIP", q[:60], flush=True)
            continue
        out.append({"q": q, "gold_idx": OFFSET + i, "gold_idx_new": i,
                    "book_id": b, "page": r["page"], "title": r.get("title", "")})
        if bi % 10 == 0:
            print(f"[{bi}/{len(books)}] kept={len(out)}", flush=True)
    with (OUT / "qa.jsonl").open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"books": len(books), "questions": len(out)}))


if __name__ == "__main__":
    main()
