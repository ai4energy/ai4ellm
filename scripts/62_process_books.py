#!/usr/bin/env python3
"""书稿 chunk 加工：token 统计、章节标签、代码/正文分类、质量过滤。"""
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

IN = Path("/home/ai4e-hermes/corpus/verified-20261107/books/books.jsonl")
OUT = IN.parent
TOK = "/data/models/llm/Qwen3.8-27B-AWQ-INT4/tokenizer.json"
MIN_TOKENS = 20
MIN_CHARS = 80
HEAD = re.compile(r"^\s{0,3}#{1,6}\s+(.+)$", re.M)
FENCE = re.compile(r"```(?:[^\n]*)\n(.*?)```", re.S)


def section_of(text, meta):
    m = HEAD.search(text)
    if m:
        return m.group(1).strip()[:120]
    return (meta.get("part") or "body") + ":" + Path(meta.get("file", "")).stem[:80]


def repeated_ratio(text):
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if len(lines) < 5:
        return 0.0
    return Counter(lines).most_common(1)[0][1] / len(lines)


def main():
    tok = Tokenizer.from_file(TOK)
    clean = (OUT / "books-clean.jsonl").open("w", encoding="utf-8")
    codef = (OUT / "books-code.jsonl").open("w", encoding="utf-8")
    stats = Counter()
    tokens_all = []
    books = Counter()
    kinds = Counter()
    dropped = Counter()
    seen = set()
    with open(IN, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                stats["bad_json"] += 1
                continue
            text = r.get("text") or ""
            meta = r.get("meta") or {}
            stats["seen"] += 1
            ntok = len(tok.encode(text, add_special_tokens=False).ids)
            if ntok < MIN_TOKENS or len(text) < MIN_CHARS:
                dropped["too_short"] += 1
                continue
            rr = repeated_ratio(text)
            if rr > 0.5:
                dropped["repeated_lines"] += 1
                continue
            code_chars = sum(len(b) for b in FENCE.findall(text))
            code_ratio = code_chars / max(1, len(text))
            kind = "code" if code_ratio >= 0.5 else ("mixed" if code_ratio > 0 else "text")
            sha = meta.get("sha1")
            if sha in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(sha)
            rec = {"text": text, "meta": {
                "source_type": "book", "source": "esml-books",
                "book": meta.get("book"), "part": meta.get("part"),
                "file": meta.get("file"), "chunk_index": meta.get("chunk_index"),
                "section": section_of(text, meta), "kind": kind,
                "code_ratio": round(code_ratio, 4), "tokens": ntok,
                "chars": len(text), "license": meta.get("license", "owned/internal"),
                "sha1": sha}}
            clean.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if kind in ("code", "mixed"):
                codef.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["kept"] += 1
            tokens_all.append(ntok)
            books[meta.get("book")] += ntok
            kinds[kind] += 1
    clean.close(); codef.close()
    tokens_all.sort()
    def pct(q):
        return tokens_all[min(len(tokens_all) - 1, int(len(tokens_all) * q))] if tokens_all else 0
    out = {"input": str(IN), "seen": stats["seen"], "kept": stats["kept"],
           "dropped": dict(dropped), "tokens_total": sum(tokens_all),
           "tokens_p50": pct(.5), "tokens_p90": pct(.9), "tokens_max": tokens_all[-1] if tokens_all else 0,
           "kinds": dict(kinds), "books": len(books),
           "top_books": books.most_common(10),
           "clean": str(OUT / "books-clean.jsonl"),
           "code": str(OUT / "books-code.jsonl")}
    (OUT / "books-process-stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
