#!/usr/bin/env python3
"""RAG 语料提纯：版次去重 + 内容去重 + 短碎片过滤。

- 版次去重：同一 (书名, 作者) 只保留最新版（无年份取字符最多）
- 内容去重：MinHash(5-gram/32 hash) Jaccard>0.8 视为同一本书
- 片段过滤：<120 字符、纯页码、`[图]`
输出 data/rag-cn-curated/{passages.jsonl,stats.json}
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

SRC = Path("/home/ai4e-hermes/ai4ellm/data/rag-cn-all")
MANIFEST = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
OUT = Path("/home/ai4e-hermes/ai4ellm/data/rag-cn-curated")
PAGE_ONLY = re.compile(r"^\s*[-—–]?\s*\d{1,4}\s*[-—–]?\s*$")


def norm(s):
    s = (s or "").lower()
    s = re.sub(r"第[一二三四五六七八九十0-9]+版", "", s)
    s = re.sub(r"[（(]\s*第?[一二三四五六七八九十0-9]+版\s*[)）]", "", s)
    s = re.sub(r"(修订版|影印本|影印版|新编|教材|课件|上册|下册|上卷|下卷|_第\d版)", "", s)
    return re.sub(r"[^\w一-鿿]", "", s)


def minhash(text, seeds=32, n=5, cap=4000):
    t = re.sub(r"\s+", "", text)[:cap]
    sh = {t[i:i + n] for i in range(max(0, len(t) - n + 1))}
    if not sh:
        return tuple([0] * seeds)
    sig = []
    for s in range(seeds):
        sig.append(min(hashlib.blake2b((x + str(s)).encode(), digest_size=8).digest()
                       for x in sh))
    return tuple(sig)


def jac(a, b):
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--jac", type=float, default=0.8)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    man = {}
    for line in open(MANIFEST, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        man[r["book_id"]] = r

    books = defaultdict(list)
    for line in open(src / "passages.jsonl", encoding="utf-8"):
        r = json.loads(line)
        books[r["book_id"]].append(r)

    # 1) 版次去重
    groups = defaultdict(list)
    for b in books:
        m = man.get(b, {})
        groups[(norm(m.get("title") or b), norm(m.get("author") or ""))].append(b)
    keep = []
    dropped_edition = []
    for key, bs in groups.items():
        if len(bs) == 1:
            keep.append(bs[0])
            continue
        def score(b):
            m = man.get(b, {})
            try:
                y = int(m.get("year") or 0)
            except Exception:
                y = 0
            return (y, sum(len(r["text"]) for r in books[b]))
        bs_sorted = sorted(bs, key=score, reverse=True)
        keep.append(bs_sorted[0])
        dropped_edition.extend(bs_sorted[1:])
    print(f"edition dedup: keep {len(keep)}, drop {len(dropped_edition)}", flush=True)

    # 2) 内容去重（MinHash）
    sigs = {}
    for b in keep:
        sample = "\n".join(r["text"] for r in books[b][:6])
        sigs[b] = minhash(sample)
    keep2, dropped_dup = [], []
    for i, b in enumerate(sorted(keep, key=lambda x: -sum(len(r["text"]) for r in books[x]))):
        dup = False
        for c in keep2:
            if jac(sigs[b], sigs[c]) >= args.jac:
                dup = True
                break
        (dropped_dup if dup else keep2).append(b)
    print(f"content dedup: keep {len(keep2)}, drop {len(dropped_dup)}", flush=True)

    # 3) passage 过滤
    kept_ids = set(keep2)
    n_in = n_out = 0
    with (out / "passages.jsonl").open("w", encoding="utf-8") as f:
        for b in keep2:
            for r in books[b]:
                n_in += 1
                t = r["text"].strip()
                if len(t) < 120 or t in ("[图]", "") or PAGE_ONLY.match(t):
                    continue
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_out += 1
    stats = {"books_in": len(books), "books_out": len(keep2),
             "dropped_edition": len(dropped_edition), "dropped_dup": len(dropped_dup),
             "passages_in": n_in, "passages_out": n_out,
             "dropped_edition_books": dropped_edition[:50],
             "dropped_dup_books": dropped_dup[:50]}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("books_in", "books_out", "dropped_edition",
                                            "dropped_dup", "passages_in", "passages_out")}),
          flush=True)


if __name__ == "__main__":
    main()
