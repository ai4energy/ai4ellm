#!/usr/bin/env python3
"""W3 语料 P0 清洗（不覆盖原文件）。

过滤：
  1) OCR 低质：meta.ocr=true 且 quality_score < --ocr-quality
  2) 空/过短：len(text) < --min-chars
  3) 目录/索引：连续点线 + 页码
  4) 版权/封面页：版权关键词且文本较短
  5) 纯页码块：去掉页码行后剩余过短

输出：清洗后 JSONL + 统计 JSON（含各原因样本）。
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

TOC_DOT = re.compile(r"\.{3,}\s*\d+\s*$", re.M)
PAGE_LINE = re.compile(
    r"^\s*(?:[-–—]?\s*\d{1,4}\s*[-–—]?|第\s*\d+\s*页|page\s*\d+)\s*$",
    re.I | re.M)
# 只认行首的版权页强特征；避免参考文献里出现 Copyright/ISBN 被误伤
COPY_LINE = re.compile(
    r"^\s*(版权所有|图书在版编目|ISBN\b|定价\b|Copyright\b|All rights reserved)",
    re.I | re.M)
REF_LINE = re.compile(r"(\(\s*(19|20)\d{2}\s*\)|pp?\.\s*\d+|doi:|https?://)", re.I)


def classify(text: str, meta: dict, ocr_q: float, min_chars: int):
    if not text or len(text) < min_chars:
        return "short"
    if meta.get("ocr") and isinstance(meta.get("quality_score"), (int, float)) \
            and float(meta["quality_score"]) < ocr_q:
        return "ocr_low_quality"

    no_page = PAGE_LINE.sub("", text).strip()
    if len(no_page) < 30:
        return "page_only"

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        # 目录：点线后必须跟页码，普通省略号不算
        dot = sum(1 for ln in lines if TOC_DOT.search(ln))
        if dot >= 3 and dot / len(lines) >= 0.25:
            return "toc_index"
        ref = sum(1 for ln in lines if REF_LINE.search(ln))
        # 版权页：行首强特征、短页、非 # 章节、非参考文献堆
        m = COPY_LINE.search(text)
        if (m and m.start() < 120 and len(text) < 600
                and ref / max(1, len(lines)) < 0.2
                and not re.search(r"^\s*#", text, re.M)):
            return "copyright_cover"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/home/ai4e-hermes/corpus/merged-20261105/pretrain.minhash-dedup.jsonl")
    ap.add_argument("--out", default="/home/ai4e-hermes/corpus/merged-20261105/pretrain.clean.jsonl")
    ap.add_argument("--stats", default="/home/ai4e-hermes/corpus/merged-20261105/manifests/clean-stats.json")
    ap.add_argument("--limit", type=int, default=0, help="0=全量；>0 只处理前 N 条，用于 dry-run")
    ap.add_argument("--ocr-quality", type=float, default=0.40)
    ap.add_argument("--min-chars", type=int, default=80)
    ap.add_argument("--sample-drops", type=int, default=3)
    args = ap.parse_args()

    out_path = Path(args.out)
    stats_path = Path(args.stats)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    reasons = Counter()
    by_source = defaultdict(lambda: Counter())
    samples = defaultdict(list)
    kept = 0
    seen = 0
    kept_chars = 0
    dropped_chars = 0

    with open(args.input, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            if args.limit and seen >= args.limit:
                break
            seen += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                reasons["bad_json"] += 1
                dropped_chars += len(line)
                continue
            text = rec.get("text") or ""
            meta = rec.get("meta") or {}
            src = meta.get("source_batch") or "unknown"
            reason = classify(text, meta, args.ocr_quality, args.min_chars)
            if reason:
                reasons[reason] += 1
                by_source[src][reason] += 1
                dropped_chars += len(text)
                if len(samples[reason]) < args.sample_drops:
                    samples[reason].append({
                        "source_file": meta.get("source_file"),
                        "book_id": meta.get("book_id"),
                        "quality_score": meta.get("quality_score"),
                        "ocr": meta.get("ocr"),
                        "chars": len(text),
                        "text": text[:300].replace("\n", " "),
                    })
                continue
            kept += 1
            kept_chars += len(text)
            rec.setdefault("meta", {})["clean_version"] = "20261107-w3"
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if seen % 500000 == 0:
                print(f"progress seen={seen} kept={kept}", file=sys.stderr, flush=True)

    stats = {
        "input": args.input,
        "out": str(out_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "params": {"ocr_quality": args.ocr_quality, "min_chars": args.min_chars},
        "seen": seen,
        "kept": kept,
        "dropped": seen - kept,
        "drop_rate": round((seen - kept) / max(1, seen), 6),
        "kept_chars": kept_chars,
        "dropped_chars": dropped_chars,
        "reasons": reasons.most_common(),
        "by_source": {k: dict(v) for k, v in by_source.items()},
        "samples": dict(samples),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in
                      ("seen", "kept", "dropped", "drop_rate", "kept_chars", "reasons")},
                     ensure_ascii=False, indent=1))
    print("wrote", out_path, "stats", stats_path)


if __name__ == "__main__":
    main()
