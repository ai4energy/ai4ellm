#!/usr/bin/env python3
"""把 esml-books 的章节 Markdown 抽成 verified book chunks（只读原仓库）。"""
import hashlib
import json
import re
from pathlib import Path

SRC = Path("/home/ai4e-hermes/esml-repos/esml-books")
OUT = Path("/home/ai4e-hermes/corpus/verified-20261107/books")
CHUNK = 1600
SKIP_PARTS = {"test_results", "results", "_archive", ".pdf-build", "figures"}
IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
BADGE = re.compile(r"^\s*\[!\[.*$", re.M)


def clean_md(s: str) -> str:
    s = IMG.sub("", s)
    s = BADGE.sub("", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def chunks_of(text: str):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    buf = ""
    for p in paras:
        if len(p) > CHUNK:
            if buf:
                yield buf
                buf = ""
            for i in range(0, len(p), CHUNK):
                yield p[i:i + CHUNK]
            continue
        if len(buf) + len(p) + 2 > CHUNK and buf:
            yield buf
            buf = p
        else:
            buf = (buf + "\n\n" + p).strip() if buf else p
    if buf:
        yield buf


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for book in sorted(p for p in SRC.iterdir() if p.is_dir()):
        for part in ("chapters", "frontmatter", "backmatter"):
            root = book / part
            if not root.is_dir():
                continue
            for p in sorted(root.rglob("*.md")):
                if any(x in p.parts for x in SKIP_PARTS):
                    continue
                files.append((book.name, part, p))
    out = OUT / "books.jsonl"
    stats = {"books": len({b for b, _, _ in files}), "files": len(files),
             "chunks": 0, "chars": 0, "skipped_empty": 0}
    seen = set()
    with out.open("w", encoding="utf-8") as f:
        for book, part, p in files:
            try:
                text = clean_md(p.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
            if len(text) < 40:
                stats["skipped_empty"] += 1
                continue
            rel = str(p.relative_to(SRC))
            for i, ch in enumerate(chunks_of(text)):
                key = hashlib.sha1(ch.encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                rec = {"text": ch, "meta": {
                    "source_type": "book", "source": "esml-books",
                    "book": book, "part": part, "file": rel, "chunk_index": i,
                    "license": "owned/internal", "sha1": key,
                    "chars": len(ch)}}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["chunks"] += 1
                stats["chars"] += len(ch)
    (OUT / "books-stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
