#!/usr/bin/env python3
"""统计合并语料 token：精确字符数 + 抽样 Qwen tokenizer，按 source_batch 分组。"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

TOK = "/data/models/llm/Qwen3.8-27B-AWQ-INT4/tokenizer.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/home/ai4e-hermes/corpus/merged-20261105/pretrain.jsonl")
    ap.add_argument("--sample-every", type=int, default=200)
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/runs/2026-11-05-token-count-merged.json")
    args = ap.parse_args()
    tok = Tokenizer.from_file(TOK)
    chars = defaultdict(int)
    records = defaultdict(int)
    s_chars = defaultdict(int)
    s_tokens = defaultdict(int)
    t0 = time.perf_counter()
    n = 0
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = rec.get("text") or ""
            if not text:
                continue
            src = (rec.get("meta") or {}).get("source_batch") or "unknown"
            chars[src] += len(text)
            records[src] += 1
            n += 1
            if n % args.sample_every == 0:
                s_tokens[src] += len(tok.encode(text, add_special_tokens=False).ids)
                s_chars[src] += len(text)
    out = {"input": args.input, "scan_s": round(time.perf_counter() - t0, 1),
           "total_records": sum(records.values()), "total_chars": sum(chars.values()),
           "sources": {}}
    total_tokens = 0
    for src in sorted(chars):
        ratio = s_tokens[src] / s_chars[src] if s_chars[src] else 0.0
        est = round(chars[src] * ratio)
        total_tokens += est
        out["sources"][src] = {
            "records": records[src], "chars": chars[src],
            "sampled_chars": s_chars[src], "sampled_tokens": s_tokens[src],
            "tokens_per_char": round(ratio, 4), "est_tokens": est,
        }
    out["est_tokens_total"] = total_tokens
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
