#!/usr/bin/env python3
"""用任意 tokenizer 重算 release 包的 token 数——换 Qwen4 后跑这个。

设计前提：发布包里只有 `text`，没有任何 token id。所以换模型只需换 tokenizer：

  python tools/tokenize_corpus.py --tokenizer /path/to/Qwen4/tokenizer.json \
      --input text/cpt-v1/pretrain.structure.jsonl --sample-every 200

输出：总字符、抽样 token、tok/char、估算全量 token，以及按来源（meta.source_batch）
分层的字符数。
"""
import argparse
import json
import time
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True,
                    help="tokenizers.Tokenizer.from_file 可读的路径")
    ap.add_argument("--input", required=True)
    ap.add_argument("--sample-every", type=int, default=200)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)

    chars = tokens = n = total_chars = total_n = 0
    per_src_chars = defaultdict(int)
    per_src_n = defaultdict(int)
    t0 = time.perf_counter()
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            total_n += 1
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = r.get("text") or ""
            total_chars += len(text)
            meta = r.get("meta") or {}
            src = meta.get("source_batch") or meta.get("source_type") or "unknown"
            per_src_chars[src] += len(text)
            per_src_n[src] += 1
            if total_n % args.sample_every == 0:
                chars += len(text)
                tokens += len(tok.encode(text).ids)
                n += 1

    if not n:
        raise SystemExit("no sample taken; lower --sample-every")
    ratio = tokens / chars
    est = ratio * total_chars
    result = {
        "tokenizer": args.tokenizer,
        "input": args.input,
        "records": total_n,
        "chars": total_chars,
        "sampled_records": n,
        "sampled_chars": chars,
        "sampled_tokens": tokens,
        "tokens_per_char": round(ratio, 4),
        "estimated_tokens": int(est),
        "estimated_tokens_m": round(est / 1e6, 1),
        "by_source_chars": {k: v for k, v in sorted(per_src_chars.items(),
                                                    key=lambda kv: -kv[1])},
        "by_source_est_tokens_m": {
            k: round(ratio * v / 1e6, 1)
            for k, v in sorted(per_src_chars.items(), key=lambda kv: -kv[1])},
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "note": ("by_source_est_tokens_m 用全局 tok/char 近似；若某来源占比大，"
                 "可单独跑该来源的子文件。"),
    }
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
