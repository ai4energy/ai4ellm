#!/usr/bin/env python3
"""从合并语料（旧库+新书）按书分层抽样，用本地 27B 生成 300+ 道中文检索题。

- 每本书最多抽 1 个 passage（250–1200 字符，避开目录/前言/参考文献）
- gold_idx 为合并索引绝对下标；stratum 标记 old/new、lang
输出 data/rag-qa-newbooks/qa-full-300.jsonl
"""
import argparse
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

COMBINED = Path("/home/ai4e-hermes/ai4ellm/data/rag-cn-all2-qwen06/passages.jsonl")
OUT = Path("/home/ai4e-hermes/ai4ellm/data/rag-qa-newbooks")
KEYFILE = Path.home() / ".config" / "vllm.key"
OFFSET = 707268
SKIP_START = ("目录", "目 录", "前言", "序言", "参考文献", "索引", "附录", "后记")
SYS = ("你是能源与动力工程领域的出题老师。阅读用户给出的书页原文，出一道具体的、"
       "必须依赖该原文才能回答的中文问题。问题要像真实用户提问，例如“某设备的作用是什么”"
       "“某参数取值是多少”“某种方法的原理是什么”。不要出现“原文”“这段文字”“本文”"
       "“上述材料”“请根据”等词。只输出问题本身，不要解释。")
BAD = re.compile(r"原文|上述|这段|本文|该段|材料|请根据|根据书页|书中|页面")


def chat(port, model, key, prompt, max_tokens=100):
    body = json.dumps({"model": model, "temperature": 0.4, "max_tokens": max_tokens,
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
    ap.add_argument("--n", type=int, default=330)
    ap.add_argument("--per-book", type=int, default=3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=str(OUT / "qa-full-300.jsonl"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    key = KEYFILE.read_text().strip()

    seen = Counter()
    res = defaultdict(list)  # book -> [(idx, text, page)]
    n_lines = 0
    for idx, line in enumerate(open(COMBINED, encoding="utf-8")):
        n_lines += 1
        r = json.loads(line)
        t = r["text"]
        if not (250 <= len(t) <= 1200) or t.lstrip().startswith(SKIP_START):
            continue
        b = r["book_id"]
        seen[b] += 1
        item = (idx, t, r.get("page", ""), r.get("lang", ""))
        if len(res[b]) < args.per_book:
            res[b].append(item)
        else:
            j = rng.randrange(seen[b])
            if j < args.per_book:
                res[b][j] = item
    print(json.dumps({"lines": n_lines, "books": len(res)}), flush=True)

    books = [b for b in res if seen[b] >= args.per_book]
    rng.shuffle(books)
    books = books[: args.n]
    out = []
    for bi, b in enumerate(books, 1):
        idx, text, page, lang0 = rng.choice(res[b])
        port = 18110 if bi % 2 else 18111
        prompt = f"页面：{page}\n原文：\n{text[:1200]}"
        try:
            q = chat(port, "qwen3.8-27b", key, prompt)
        except Exception as e:
            print("ERR", b, repr(e)[:80], flush=True)
            continue
        q = re.sub(r"^[\s\"“”'‘’]+|[\s\"“”'‘’]+$", "", q)
        q = q.splitlines()[0].strip() if q else ""
        if not (8 <= len(q) <= 120) or BAD.search(q):
            continue
        out.append({"q": q, "gold_idx": idx, "book_id": b, "page": page,
                    "stratum": "old" if idx < OFFSET else "new",
                    "lang": lang0})
        if bi % 25 == 0:
            print(f"[{bi}/{len(books)}] kept={len(out)}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"books": len(books), "questions": len(out),
                      "old": sum(1 for r in out if r["stratum"] == "old"),
                      "new": sum(1 for r in out if r["stratum"] == "new")}))


if __name__ == "__main__":
    main()
