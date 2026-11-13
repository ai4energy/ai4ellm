#!/usr/bin/env python3
"""把两个批次的源书统一到一个目录（硬链接，不移动原文件）+ manifest。

输出：
  ~/corpus/books-merged/pdf/<batch>__<stem>.<ext>
  ~/corpus/books-merged/extracted/<batch>__<stem>.{md,txt}
  ~/corpus/books-merged/ocr/<batch>__<stem>.md
  ~/corpus/books-merged/metadata/<book_id>.json
  ~/corpus/books-merged/manifest.jsonl
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pymupdf

BATCHES = {
    "original": {
        "prefix": "orig",
        "src": Path("/home/ai4e-hermes/books-processed"),
        "plan": Path("/home/ai4e-hermes/ai4ellm/data/corpus-index/rename_plan.jsonl"),
        "text_dir": Path("/home/ai4e-hermes/corpus/full-20261102-renamed/extracted_text"),
        "queue": Path("/home/ai4e-hermes/corpus/full-20261102-renamed/needs_ocr.jsonl"),
        "ocr_dirs": [Path("/home/ai4e-hermes/corpus/ocr-20261102/gpu2"),
                     Path("/home/ai4e-hermes/corpus/ocr-20261102/gpu3")],
        "num_shards": 2,
    },
    "imported": {
        "prefix": "imp",
        "src": Path("/home/ai4e-hermes/imported-processed-20261103"),
        "plan": Path("/home/ai4e-hermes/corpus/imported-20261103/rename_plan.jsonl"),
        "text_dir": Path("/home/ai4e-hermes/corpus/imported-20261103/extracted_text"),
        "queue": Path("/home/ai4e-hermes/corpus/imported-20261103/needs_ocr.jsonl"),
        "ocr_dirs": [Path("/home/ai4e-hermes/corpus/ocr-imported-20261103")] +
                    [Path(f"/home/ai4e-hermes/corpus/ocr-imported-20261103/shard{i}")
                     for i in range(1, 6)],
        "num_shards": 6,
    },
}


def load_plan(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    for line in path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        name = r.get("new_name")
        if name:
            out[name] = r
    return out


def load_queue(path: Path, num_shards: int) -> dict:
    """stem -> {shard, pages, reasons}"""
    out = {}
    if not path.exists():
        return out
    for i, line in enumerate(path.open(encoding="utf-8")):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[Path(r["path"]).stem] = {"shard": i % num_shards, "pages": r.get("pages"),
                                     "reasons": r.get("reasons", [])}
    return out


def page_count(path: Path) -> int | None:
    try:
        doc = pymupdf.open(path)
        n = doc.page_count
        doc.close()
        return n
    except Exception:
        return None


def safe_name(book_id: str, suffix: str) -> str:
    """文件名超过 ext4 NAME_MAX 时截断并加 hash。"""
    name = f"{book_id}{suffix}"
    if len(name.encode("utf-8")) <= 240:
        return name
    h = hashlib.md5(book_id.encode("utf-8")).hexdigest()[:8]
    head = book_id.encode("utf-8")[:180].decode("utf-8", "ignore")
    return f"{head}-{h}{suffix}"


def link_or_copy(src: Path, dst: Path) -> str:
    if dst.exists():
        return "exists"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        try:
            os.symlink(src, dst)
            return "symlink"
        except OSError:
            return "failed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ai4e-hermes/corpus/books-merged")
    args = ap.parse_args()
    out = Path(args.out)
    for sub in ("pdf", "extracted", "ocr", "metadata"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    manifest = []
    stats = {}
    for batch, cfg in BATCHES.items():
        plan = load_plan(cfg["plan"])
        queue = load_queue(cfg["queue"], cfg["num_shards"])
        files = sorted(p for p in cfg["src"].iterdir() if p.is_file())
        bs = {"files": len(files), "has_text": 0, "has_ocr": 0,
              "ocr_pages": 0, "with_plan": 0, "link_failed": 0}
        for src in files:
            stem = src.stem
            book_id = f"{cfg['prefix']}__{stem}"
            rec = plan.get(src.name, {})
            if rec:
                bs["with_plan"] += 1

            # pdf hardlink
            dst_pdf = out / "pdf" / safe_name(book_id, src.suffix.lower())
            st = link_or_copy(src, dst_pdf)
            if st == "failed":
                bs["link_failed"] += 1

            # extracted text
            text_path = None
            for ext in (".md", ".txt"):
                cand = cfg["text_dir"] / f"{stem}{ext}"
                if cand.exists():
                    text_path = cand
                    break
            has_text = text_path is not None
            if has_text:
                bs["has_text"] += 1
                link_or_copy(text_path, out / "extracted" / safe_name(book_id, text_path.suffix.lower()))

            # OCR
            has_ocr = False
            ocr_pages = None
            if stem in queue:
                q = queue[stem]
                od = cfg["ocr_dirs"][q["shard"]]
                md = od / f"{stem}.md"
                jl = od / f"{stem}.jsonl"
                if md.exists():
                    has_ocr = True
                    bs["has_ocr"] += 1
                    link_or_copy(md, out / "ocr" / safe_name(book_id, ".md"))
                if jl.exists():
                    ocr_pages = sum(1 for _ in jl.open("rb"))
                elif q.get("pages"):
                    ocr_pages = 0
                bs["ocr_pages"] += ocr_pages or 0

            pages = page_count(src) if src.suffix.lower() == ".pdf" else None
            meta = {
                "book_id": book_id,
                "batch": batch,
                "source_path": str(src),
                "ext": src.suffix.lower(),
                "size": src.stat().st_size,
                "sha256": rec.get("sha256"),
                "year": rec.get("year"),
                "author": rec.get("author"),
                "title": rec.get("title") or stem,
                "publisher": rec.get("publisher"),
                "category": rec.get("category") or ("origin-books" if batch == "original" else ""),
                "source_type": rec.get("source_type"),
                "pages": pages,
                "has_text": has_text,
                "text_path": str(text_path) if text_path else None,
                "has_ocr": has_ocr,
                "ocr_pages": ocr_pages,
                "ocr_queued": stem in queue,
                "ocr_reasons": queue.get(stem, {}).get("reasons"),
            }
            (out / "metadata" / safe_name(book_id, ".json")).write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest.append(meta)

        stats[batch] = bs

    with (out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "out": str(out),
        "books": len(manifest),
        "batches": stats,
        "categories": {},
        "pdf_links": sum(1 for p in (out / "pdf").iterdir()),
        "extracted_links": sum(1 for p in (out / "extracted").iterdir()),
        "ocr_links": sum(1 for p in (out / "ocr").iterdir()),
        "metadata_files": sum(1 for p in (out / "metadata").iterdir()),
    }
    cats = {}
    for m in manifest:
        cats[m["category"] or ""] = cats.get(m["category"] or "", 0) + 1
    summary["categories"] = dict(sorted(cats.items(), key=lambda kv: -kv[1]))
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
