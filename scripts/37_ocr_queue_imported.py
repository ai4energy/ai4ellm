#!/usr/bin/env python3
"""为重新提取后的导入语料生成 OCR 队列（准确页数）。

判据：无 extracted_text 输出 / 文本<50字符 / 字符/页<100 / 编码异常。
对失败/低质量 PDF 用 PyMuPDF 读取 page_count；输出 needs_ocr.jsonl。
"""
import argparse
import json
import re
from pathlib import Path

import pymupdf

CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
MOJI_RE = re.compile(r"[ÃÂÐÑâ€�\u0080-ÿ]{2,}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="/home/ai4e-hermes/imported-processed-20261103")
    ap.add_argument("--output-dir", default="/home/ai4e-hermes/corpus/imported-20261103")
    ap.add_argument("--min-chars-per-page", type=float, default=100.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    inp, outdir = Path(args.input_dir), Path(args.output_dir)
    text_dir = outdir / "extracted_text"
    rows = []
    for pdf in sorted(inp.glob("*.pdf")):
        stem = pdf.stem
        txt = text_dir / f"{stem}.txt"
        text = txt.read_text(encoding="utf-8", errors="replace") if txt.exists() else ""
        chars = len(text)
        try:
            doc = pymupdf.open(pdf)
            pages = doc.page_count
            doc.close()
        except Exception:
            pages = 0
        cpp = chars / pages if pages else 0.0
        ctrl_ratio = len(CTRL_RE.findall(text)) / chars if chars else 0.0
        moji_ratio = len(MOJI_RE.findall(text)) / chars if chars else 0.0
        reasons = []
        if not txt.exists():
            reasons.append("no_text_file")
        elif chars < 50:
            reasons.append("text_too_short")
        if pages and cpp < args.min_chars_per_page:
            reasons.append(f"chars_per_page<{args.min_chars_per_page:g}")
        if ctrl_ratio > 0.02 or moji_ratio > 0.005:
            reasons.append("broken_encoding")
        if reasons:
            rows.append({"path": str(pdf), "name": pdf.name, "pages": pages,
                         "text_chars": chars, "chars_per_page": round(cpp, 1),
                         "ctrl_ratio": round(ctrl_ratio, 4),
                         "moji_ratio": round(moji_ratio, 4),
                         "reasons": reasons})
    rows.sort(key=lambda r: (-r["pages"], r["name"]))
    out = Path(args.out) if args.out else outdir / "needs_ocr.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({
        "output": str(out), "flagged_books": len(rows),
        "flagged_pages": sum(r["pages"] for r in rows),
        "all_pdfs": len(list(inp.glob("*.pdf"))),
        "reasons": {k: sum(1 for r in rows if any(x.startswith(k) for x in r["reasons"]))
                    for k in ("no_text_file", "text_too_short", "chars_per_page", "broken_encoding")},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
