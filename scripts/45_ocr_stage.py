#!/usr/bin/env python3
"""把 OCR 输出的 .md 预处理成可回灌语料流水线的 .md。

- 去掉 <!-- page N --> 页标记（按页处理）
- 删除跨页重复的页眉/页脚、纯页码、URL/版权行
- 断行重排（行末无标点时与下一行拼接）
- 输出 corpus/ocr-staging-20261105/{original,imported}/<stem>.md
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

PAGE_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.I)
NOISE_RE = re.compile(r"^(https?://|www\.|[\w.+-]+@[\w.-]+\.\w+|ISBN|定价|版权所有|copyright)", re.I)
PAGENUM_RE = re.compile(r"^(第\s*\d+\s*页|\d{1,4}|[ivxlcdm]{1,6})$", re.I)
END_PUNCT = tuple("。！？；：.!?;:”’)]）】》")
HEADING_RE = re.compile(r"^(#|\d+(\.\d+)*[、.．\s]|[（(]?[一二三四五六七八九十]+[、.．])")


def split_pages(text: str) -> list[str]:
    parts = PAGE_RE.split(text)
    if len(parts) <= 1:
        return [text]
    # parts: [pre, num, body, num, body, ...]
    pages = []
    for i in range(1, len(parts), 2):
        pages.append(parts[i + 1] if i + 1 < len(parts) else "")
    return pages or [text]


def repeat_headers(pages: list[str]) -> set[str]:
    if len(pages) < 5:
        return set()
    counts = Counter()
    for pg in pages:
        for line in {l.strip() for l in pg.splitlines() if l.strip()}:
            counts[line] += 1
    threshold = max(5, int(len(pages) * 0.3))
    out = set()
    for line, n in counts.items():
        if n < threshold or len(line) > 80:
            continue
        # 只删不像正文的重复行：短、无句末标点
        if line.endswith(END_PUNCT) or len(line) > 40:
            continue
        out.add(line)
    return out


def reflow(lines: list[str]) -> list[str]:
    out: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if out:
            prev = out[-1]
            joinable = (
                not prev.endswith(END_PUNCT)
                and not HEADING_RE.match(line)
                and not prev.startswith("#")
                and len(prev) > 15
            )
            if joinable:
                sep = "" if re.search(r"[一-鿿]$", prev) and re.match(r"[一-鿿]", line) else " "
                out[-1] = prev + sep + line
                continue
        out.append(line)
    return out


def clean_page(pg: str, headers: set[str]) -> list[str]:
    lines = []
    for raw in pg.splitlines():
        line = raw.strip()
        if not line or line in headers:
            continue
        if NOISE_RE.match(line) or PAGENUM_RE.match(line):
            continue
        if PAGE_RE.fullmatch(line):
            continue
        lines.append(line)
    return reflow(lines)


def process(src: Path, dst_root: Path, batch: str) -> dict:
    text = src.read_text(encoding="utf-8", errors="replace")
    pages = split_pages(text)
    headers = repeat_headers(pages)
    cleaned_pages = []
    for pg in pages:
        lines = clean_page(pg, headers)
        if lines:
            cleaned_pages.append("\n".join(lines))
    body = "\n\n".join(cleaned_pages)
    title = src.stem
    out = dst_root / batch / f"{src.stem}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    return {"batch": batch, "stem": src.stem, "source": str(src), "out": str(out),
            "pages": len(pages), "chars_in": len(text), "chars_out": len(body),
            "headers_removed": len(headers)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="/home/ai4e-hermes/corpus/ocr-staging-20261105")
    ap.add_argument("--manifest", default="/home/ai4e-hermes/ai4ellm/runs/2026-11-05-ocr-staging.jsonl")
    args = ap.parse_args()
    out_root = Path(args.out_root)
    sources = {
        "original": sorted(Path("/home/ai4e-hermes/corpus/ocr-20261102").glob("gpu*/*.md")),
        "imported": sorted(Path("/home/ai4e-hermes/corpus/ocr-imported-20261103").glob("*.md")) +
                    sorted(Path("/home/ai4e-hermes/corpus/ocr-imported-20261103").glob("shard*/*.md")),
    }
    rows = []
    for batch, files in sources.items():
        for p in files:
            try:
                rows.append(process(p, out_root, batch))
            except Exception as exc:  # noqa: BLE001
                rows.append({"batch": batch, "stem": p.stem, "source": str(p),
                             "error": f"{type(exc).__name__}: {exc}"})
    with open(args.manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in rows if "error" not in r]
    print(json.dumps({
        "books": len(rows), "ok": len(ok), "errors": len(rows) - len(ok),
        "pages": sum(r.get("pages", 0) for r in ok),
        "chars_in": sum(r.get("chars_in", 0) for r in ok),
        "chars_out": sum(r.get("chars_out", 0) for r in ok),
        "out": str(out_root), "manifest": args.manifest,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
