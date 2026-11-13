#!/usr/bin/env python3
"""合并三批语料：full / imported / OCR。

规则：
- OCR 文本优先：有 OCR 记录的书，丢弃 full/imported 里的直接提取记录；
- OCR 记录去掉每 chunk 开头的 `# <文件名>` 标题；
- 补 meta.source_batch / ocr / book_id / category；
- 全局精确 hash 去重（空白归一化 + 小写）。
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/home/ai4e-hermes")
FULL = ROOT / "corpus/full-20261102-renamed/pretrain.jsonl"
IMPORTED = ROOT / "corpus/imported-20261103/pretrain.jsonl"
OCR = ROOT / "corpus/ocr-20261105/pretrain.jsonl"
STAGING = ROOT / "ai4ellm/runs/2026-11-05-ocr-staging.jsonl"
PLAN_ORIG = ROOT / "ai4ellm/data/corpus-index/rename_plan.jsonl"
PLAN_IMP = ROOT / "corpus/imported-20261103/rename_plan.jsonl"
OUT = ROOT / "corpus/merged-20261105"


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def h(text: str) -> str:
    return hashlib.md5(norm(text).encode("utf-8")).hexdigest()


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
            out[Path(name).stem] = r.get("category") or ""
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "manifests").mkdir(parents=True, exist_ok=True)

    # OCR 书的 batch / category
    ocr_batch = {}
    for line in STAGING.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" not in r:
            ocr_batch[r["stem"]] = r["batch"]
    plan_orig = load_plan(PLAN_ORIG)
    plan_imp = load_plan(PLAN_IMP)

    def category_for(stem: str, batch: str) -> str:
        if batch == "imported":
            return plan_imp.get(stem) or ""
        return plan_orig.get(stem) or "origin-books"

    seen = set()
    stats = {}
    dup_samples = []
    total_chars = 0
    total_out = 0

    with (out / "pretrain.jsonl").open("w", encoding="utf-8") as fout:

        def emit(rec, source, stem, batch, is_ocr):
            nonlocal total_chars, total_out
            text = rec.get("text") or ""
            if not text.strip():
                return False
            key = h(text)
            if key in seen:
                stats[source]["dup_removed"] += 1
                if len(dup_samples) < 1000:
                    dup_samples.append({"source": source, "source_file": rec.get("meta", {}).get("source_file"),
                                        "text": text[:200]})
                return False
            seen.add(key)
            meta = dict(rec.get("meta") or {})
            meta["source_batch"] = source
            meta["ocr"] = is_ocr
            meta["book_id"] = f"{'orig' if batch == 'original' else 'imp'}__{stem}"
            meta["book_batch"] = batch
            meta["category"] = category_for(stem, batch)
            fout.write(json.dumps({"text": text, "meta": meta}, ensure_ascii=False) + "\n")
            stats[source]["kept"] += 1
            total_chars += len(text)
            total_out += 1
            return True

        # 1) OCR 优先
        stats["ocr"] = Counter(input=0, dropped_for_ocr=0, kept=0, dup_removed=0)
        with OCR.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                stats["ocr"]["input"] += 1
                meta = rec.get("meta") or {}
                stem = Path(meta.get("source_file", "")).stem
                batch = ocr_batch.get(stem, "original")
                text = rec.get("text") or ""
                prefix = f"# {Path(meta.get('source_file', '')).stem}\n\n"
                if text.startswith(prefix):
                    text = text[len(prefix):]
                else:
                    # 去掉第一条 heading 行
                    lines = text.split("\n", 2)
                    if lines and lines[0].startswith("# "):
                        text = lines[2] if len(lines) > 2 else ""
                rec["text"] = text
                emit(rec, "ocr", stem, batch, True)

        # 2) 原批次：有 OCR 的书丢弃提取记录
        stats["original"] = Counter(input=0, dropped_for_ocr=0, kept=0, dup_removed=0)
        with FULL.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                stats["original"]["input"] += 1
                stem = Path((rec.get("meta") or {}).get("source_file", "")).stem
                if stem in ocr_batch:
                    stats["original"]["dropped_for_ocr"] += 1
                    continue
                emit(rec, "original", stem, "original", False)

        # 3) 导入批次
        stats["imported"] = Counter(input=0, dropped_for_ocr=0, kept=0, dup_removed=0)
        with IMPORTED.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                stats["imported"]["input"] += 1
                stem = Path((rec.get("meta") or {}).get("source_file", "")).stem
                if stem in ocr_batch:
                    stats["imported"]["dropped_for_ocr"] += 1
                    continue
                emit(rec, "imported", stem, "imported", False)

    summary = {
        "out": str(out / "pretrain.jsonl"),
        "sources": {k: dict(v) for k, v in stats.items()},
        "total_out": total_out,
        "total_chars": total_chars,
        "ocr_books": len(ocr_batch),
    }
    (out / "manifests" / "merge-stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if dup_samples:
        (out / "manifests" / "duplicates-sample.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dup_samples),
            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
