#!/usr/bin/env python3
"""统计语料 token 数：精确字符数 + 抽样 Qwen tokenizer 外推。

来源：
  - corpus/full-20261102-renamed/pretrain.jsonl
  - corpus/imported-20261103/pretrain.jsonl
  - corpus/ocr-20261102/gpu{2,3}/*.jsonl        （逐页 text）
  - corpus/ocr-imported-20261103/**/*.jsonl     （逐页 text）
输出：runs/<日期>-token-count.json
"""
import argparse
import json
import time
from pathlib import Path

from tokenizers import Tokenizer

TOK = "/data/models/llm/Qwen3.8-27B-AWQ-INT4/tokenizer.json"


def scan(paths, sample_every, tok, text_field="text"):
    chars = 0
    records = 0
    s_chars = 0
    s_tokens = 0
    t0 = time.perf_counter()
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = rec.get(text_field) or rec.get("content") or ""
                if not text:
                    continue
                chars += len(text)
                records += 1
                if records % sample_every == 0:
                    s_tokens += len(tok.encode(text, add_special_tokens=False).ids)
                    s_chars += len(text)
    ratio = s_tokens / s_chars if s_chars else 0.0
    return {
        "files": len(paths),
        "records": records,
        "chars": chars,
        "sampled_chars": s_chars,
        "sampled_tokens": s_tokens,
        "tokens_per_char": round(ratio, 4),
        "est_tokens": round(chars * ratio),
        "scan_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tok = Tokenizer.from_file(TOK)
    root = Path("/home/ai4e-hermes")
    ocr_old = sorted((root / "corpus/ocr-20261102").glob("gpu*/*.jsonl"))
    ocr_new = sorted((root / "corpus/ocr-imported-20261103").glob("**/*.jsonl"))
    sources = {
        "full_pretrain": ([root / "corpus/full-20261102-renamed/pretrain.jsonl"], 200, "text"),
        "imported_pretrain": ([root / "corpus/imported-20261103/pretrain.jsonl"], 200, "text"),
        "ocr_old": (ocr_old, 100, "text"),
        "ocr_imported": (ocr_new, 100, "text"),
    }
    out = {}
    for name, (paths, every, field) in sources.items():
        out[name] = scan(paths, every, tok, field)
        print(name, json.dumps(out[name], ensure_ascii=False), flush=True)
    dest = Path(args.out) if args.out else root / "ai4ellm/runs/2026-11-03-token-count.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
