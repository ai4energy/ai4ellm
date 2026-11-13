#!/usr/bin/env python3
"""校验 OCR 完整性：每本书 jsonl 的页集合 vs PDF 实际页数。

按 queue 索引 % num_shards 映射到输出目录（shard0 为根目录）。
输出缺页清单 JSON，退出码 0；有缺页时打印前 10 本。
"""
import argparse
import json
from pathlib import Path

import pymupdf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default="/home/ai4e-hermes/corpus/imported-20261103/needs_ocr.jsonl")
    ap.add_argument("--out-root", default="/home/ai4e-hermes/corpus/ocr-imported-20261103")
    ap.add_argument("--num-shards", type=int, default=6)
    ap.add_argument("--dirs", default=None,
                    help="逗号分隔的 shard 目录，覆盖默认 root/shardN")
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/runs/2026-11-05-ocr-verify.json")
    args = ap.parse_args()

    books = [json.loads(l) for l in open(args.list, encoding="utf-8")]
    root = Path(args.out_root)
    shard_dirs = [Path(x) for x in args.dirs.split(",")] if args.dirs else None
    missing = []
    no_jsonl = []
    total_missing = 0
    for i, b in enumerate(books):
        shard = i % args.num_shards
        d = shard_dirs[shard] if shard_dirs else (root if shard == 0 else root / f"shard{shard}")
        stem = Path(b["path"]).stem
        j = d / f"{stem}.jsonl"
        if not j.exists():
            no_jsonl.append(str(j))
            continue
        done = set()
        for line in j.open(encoding="utf-8", errors="replace"):
            try:
                done.add(int(json.loads(line)["page"]))
            except Exception:
                pass
        try:
            doc = pymupdf.open(b["path"])
            n = doc.page_count
            doc.close()
        except Exception as exc:  # noqa: BLE001
            missing.append({"book": stem, "pages": None, "missing": None,
                            "error": f"{type(exc).__name__}: {exc}"})
            continue
        miss = [p for p in range(n) if p not in done]
        if miss:
            total_missing += len(miss)
            missing.append({"book": stem, "pages": n, "missing": len(miss),
                            "sample": miss[:10]})
    res = {
        "books": len(books),
        "no_jsonl": len(no_jsonl),
        "books_with_missing": len(missing),
        "total_missing_pages": total_missing,
        "missing": missing,
        "no_jsonl_files": no_jsonl,
    }
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(json.dumps({k: res[k] for k in
                      ("books", "no_jsonl", "books_with_missing", "total_missing_pages")},
                     ensure_ascii=False))
    for m in missing[:10]:
        print(json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
