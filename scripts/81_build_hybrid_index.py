#!/usr/bin/env python3
"""为 RAG passage 建 BM25 索引（中文按字 bigram + 英文/数字词）。"""
import argparse
import json
import re
from pathlib import Path

CJK = re.compile(r"[一-鿿]")
LATIN = re.compile(r"[a-z0-9_./%+\-]{2,}")


def tokenize(text: str) -> list[str]:
    t = text.lower()
    latin = LATIN.findall(t)
    chars = CJK.findall(t)
    bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return latin + chars + bigrams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/ai4e-hermes/ai4ellm/data/rag-scale")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    d = Path(args.dir)

    import bm25s
    rows = []
    with (d / "passages.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if args.limit and len(rows) >= args.limit:
                break
    print(f"passages: {len(rows)}", flush=True)

    tokens = [tokenize(r["text"]) for r in rows]
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=True)
    out = d / "bm25"
    out.mkdir(exist_ok=True)
    retriever.save(str(out))
    print(json.dumps({"passages": len(rows), "bm25": str(out)}), flush=True)


if __name__ == "__main__":
    main()
