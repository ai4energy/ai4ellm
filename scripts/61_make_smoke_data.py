#!/usr/bin/env python3
"""从合并语料抽样做 A800 QLoRA 冒烟数据（纯文本 causal LM）。"""
import argparse
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/home/ai4e-hermes/corpus/merged-20261105/pretrain.minhash-dedup.jsonl")
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/data/a800-smoke/smoke_text.jsonl")
    ap.add_argument("--num", type=int, default=5000)
    ap.add_argument("--stride", type=int, default=800)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    n = 0
    with open(args.input, encoding="utf-8") as f, out.open("w", encoding="utf-8") as g:
        for i, line in enumerate(f):
            if i % args.stride:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = (rec.get("text") or "").strip()
            if not (300 <= len(text) <= 4000):
                continue
            g.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            n += 1
            if n >= args.num:
                break
    print(json.dumps({"out": str(out), "records": n}))


if __name__ == "__main__":
    main()
