#!/usr/bin/env python3
"""构建 CPT pilot 数据：从 HQ 语料抽中文为主的 100M token。"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

CJK = re.compile(r"[一-鿿]")
SRC = Path("/home/ai4e-hermes/corpus/cpt-hq-20261113/pretrain.structure.jsonl")
OUT = Path("/home/ai4e-hermes/ai4ellm/data/cpt-pilot-100m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=100_000_000)
    ap.add_argument("--min-cjk", type=float, default=0.3)
    ap.add_argument("--chunk-chars", type=int, default=2400)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--tokenizer", default="/data/models/llm/Qwen3.8-27B-bf16/tokenizer.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)

    st = Counter()
    total_tokens = 0
    buf = []
    buf_chars = 0
    buf_meta = {"book_id": None, "pages": []}
    f_train = (out / "train.jsonl").open("w", encoding="utf-8")
    f_val = (out / "val.jsonl").open("w", encoding="utf-8")

    def flush():
        nonlocal buf, buf_chars, buf_meta, total_tokens
        if not buf:
            return
        text = "\n\n".join(buf).strip()
        if len(text) < 200:
            buf, buf_chars = [], 0
            return
        n = len(tok.encode(text).ids)
        rec = {"text": text, "meta": {"book_id": buf_meta["book_id"],
                                      "pages": buf_meta["pages"][:50]}}
        st["records"] += 1
        st["tokens"] += n
        total_tokens += n
        (f_val if st["records"] % 100 == 0 else f_train).write(
            json.dumps(rec, ensure_ascii=False) + "\n")
        buf, buf_chars = [], 0
        buf_meta = {"book_id": buf_meta["book_id"], "pages": []}

    with SRC.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = r.get("text") or ""
            cj = len(CJK.findall(t)) / max(1, len(t))
            if cj < args.min_cjk:
                st["skip_lang"] += 1
                continue
            m = r.get("meta") or {}
            b = m.get("book_id")
            if buf and b != buf_meta["book_id"]:
                flush()
            buf_meta["book_id"] = b
            buf.append(t)
            buf_chars += len(t)
            buf_meta["pages"].extend(m.get("pages") or [])
            st["chunks"] += 1
            if buf_chars >= args.chunk_chars:
                flush()
                if total_tokens >= args.target_tokens:
                    break
    flush()
    f_train.close()
    f_val.close()
    stats = {"records": st["records"], "chunks": st["chunks"],
             "tokens": total_tokens, "target": args.target_tokens,
             "skip_lang": st["skip_lang"], "min_cjk": args.min_cjk}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
