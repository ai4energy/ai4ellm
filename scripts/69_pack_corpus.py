#!/usr/bin/env python3
"""把语料库打成可外发的 release 包（实体拷贝 + 校验和 + 分层清单）。

设计要点：
- **只存文本**：所有 JSONL 只含 `text` + `meta`，没有 token id / packed bin。
  Qwen4 换了 tokenizer 直接重新编码即可。
- **字符数是权威口径**：token 数只作参考，且必须在 MANIFEST 里标注 tokenizer 版本。
- **分两档**：
    tier=public   —— 元数据、统计、结构索引、自有 ESML 数据、bench、脚本；
                     不含书正文（教材版权，外发需授权）
    tier=internal —— 加上全部正文（cpt-v1 / 结构 chunk）
- **实体拷贝**，不硬链接：发布包必须不可变、可独立校验、能跨文件系统传输。

用法：
  .venv/bin/python scripts/69_pack_corpus.py --tier public   --out ~/corpus/release-20261113
  .venv/bin/python scripts/69_pack_corpus.py --tier internal --out ~/corpus/release-20261113
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

C = Path("/home/ai4e-hermes/corpus")
A = Path("/home/ai4e-hermes/ai4ellm")
TOKENIZER = "/data/models/llm/Qwen3.8-27B-AWQ-INT4/tokenizer.json"

# (源路径, 包内相对路径, 许可档位)
SOURCES = [
    # --- 元数据 / 清单（可外发）---
    (C / "books-merged/manifest.jsonl", "source/books-manifest.jsonl", "public"),
    (C / "books-merged/summary.json", "source/books-summary.json", "public"),
    # --- CPT 语料正文（内部）---
    (C / "cpt-hq-20261113/pretrain.structure.jsonl", "text/cpt-v1/pretrain.structure.jsonl", "internal"),
    (C / "cpt-hq-20261113/merge-stats.json", "text/cpt-v1/merge-stats.json", "public"),
    # --- 结构语料（内部：正文；public 只给 stats）---
    (C / "structured-corpus-hq-20261113/stats.json", "structure/chunks-stats.json", "public"),
    # --- 结构索引 ---
    # pages.jsonl 只有块计数，不含正文 → public
    (C / "structured-index-20261112/pages.jsonl", "structure/index/pages.jsonl", "public"),
    (C / "structured-index-20261112/qc-summary.json", "structure/index/qc-summary.json", "public"),
    # formulas/tables/figures 里是书里的公式原文、表格 HTML、图题 → internal
    (C / "structured-index-20261112/formulas.jsonl", "structure/index/formulas.jsonl", "internal"),
    (C / "structured-index-20261112/tables.jsonl", "structure/index/tables.jsonl", "internal"),
    (C / "structured-index-20261112/figures.jsonl", "structure/index/figures.jsonl", "internal"),
    # --- 表格语义 QC / 配对（可外发）---
    (C / "structured-table-qc-20261112/qc-summary.json", "structure/qc/table-qc-summary.json", "public"),
    (C / "structured-table-qc-20261112/top-books.json", "structure/qc/table-qc-top-books.json", "public"),
    (C / "structured-pairs-20261113/pair-summary.json", "structure/qc/pair-summary.json", "public"),
    (C / "structured-repair-qc-20261113/report.json", "structure/qc/repair-qc-report.json", "public"),
    # --- 语料质量体检（纯统计，无正文）---
    (C / "quality-20261113/report.json", "quality/corpus-quality-report.json", "public"),
    # --- SFT（自有数据，可外发）---
    (A / "data/sft-20261111/train.jsonl", "sft/sft-v1/train.jsonl", "public"),
    (A / "data/sft-20261111/val.jsonl", "sft/sft-v1/val.jsonl", "public"),
    (A / "data/sft-20261111/stats.json", "sft/sft-v1/stats.json", "public"),
]

DIR_SOURCES = [
    # (源目录, 包内相对路径, 许可档位, 通配)
    (C / "structured-corpus-hq-20261113", "structure/chunks", "internal", "*.jsonl"),
    (A / "eval/esml-bench-v0", "eval/esml-bench-v0", "public", "**/*"),
]


def sha256_file(p: Path, chunk=8 << 20):
    h = hashlib.sha256()
    n = 0
    with p.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def count_jsonl(p: Path, want_chars=True):
    """返回 (行数, 字符数)。只统计 text 字段。"""
    n = chars = 0
    with p.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            n += 1
            if want_chars:
                i = line.find('"text": "')
                if i >= 0:
                    # 粗估：从 text 开头到下一个 meta 字段
                    j = line.find('", "meta"', i)
                    if j > i:
                        chars += j - (i + 9)
    return n, chars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["public", "internal"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-copy", action="store_true", help="只算清单不复制（试跑）")
    args = ap.parse_args()
    out = Path(args.out)
    internal = args.tier == "internal"

    t0 = time.perf_counter()
    entries = []

    def add(src: Path, rel: str, tier: str):
        if not src.exists():
            print(f"  ! missing {src}", flush=True)
            return
        if tier == "internal" and not internal:
            return
        dst = out / rel
        if not args.no_copy:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        sha, size = sha256_file(src)
        e = {"path": rel, "bytes": size, "sha256": sha, "license_tier": tier}
        if src.suffix == ".jsonl":
            n, chars = count_jsonl(src)
            e.update({"records": n, "chars_in_text_field": chars})
        entries.append(e)
        print(f"  + {rel}  {size/1e6:.1f}MB", flush=True)

    for src, rel, tier in SOURCES:
        add(src, rel, tier)

    for src_dir, rel_dir, tier, pattern in DIR_SOURCES:
        if tier == "internal" and not internal:
            continue
        if not src_dir.exists():
            print(f"  ! missing dir {src_dir}", flush=True)
            continue
        for p in sorted(src_dir.glob(pattern)):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(src_dir).parts
            if "__pycache__" in rel_parts or p.suffix == ".pyc":
                continue
            if p.name.startswith(("per-book-stats", "stats")):
                continue  # 侧车统计，不是书本正文
            add(p, str(Path(rel_dir) / p.relative_to(src_dir)), tier)

    # 工具与文档
    tools_dir = out / "tools"
    tools_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_copy:
        for name in ("tokenize_corpus.py",):
            s = A / "scripts" / name
            if s.exists():
                shutil.copy2(s, tools_dir / name)
        for name in ("corpus-release-README.md", "corpus-release-LICENSE.md"):
            s = A / "notes" / name
            if s.exists():
                shutil.copy2(s, out / name.replace("corpus-release-", ""))

    total_bytes = sum(e["bytes"] for e in entries)
    total_records = sum(e.get("records", 0) for e in entries)
    total_chars = sum(e.get("chars_in_text_field", 0) for e in entries)

    manifest = {
        "release": "corpus-20261113-hq",
        "tier": args.tier,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generator": "ai4ellm/scripts/69_pack_corpus.py",
        "git_repo": "https://github.com/ai4energy/ai4ellm",
        "git_commit": subprocess.run(["git", "-C", str(A.parent / "ai4ellm-remote"),
                                      "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip(),
        "stats": {
            "files": len(entries),
            "bytes": total_bytes,
            "records": total_records,
            "chars_in_text_field": total_chars,
            "token_estimate": {
                "tokens": 1051000000 if internal else None,
                "tokenizer": "Qwen3.8-27B (Qwen/Qwen3.8-27B tokenizer.json)",
                "method": ("1/100 抽样：整体 0.3161 tok/char；分层口径：保留文本 0.2653 tok/char、"
                           "结构 chunk 0.4938 tok/char；中文纯文本约 196M token（18.7%）"),
                "note": "换 tokenizer（如 Qwen4）后必须用 tools/tokenize_corpus.py 重算",
            },
        },
        "provenance": {
            "books_total": 6640,
            "books_with_text": 6586,
            "books_ocr": 1872,
            "pages_structure": 555466,
            "pipeline": [
                "scripts/44_build_merged_books.py  # 统一书目",
                "scripts/25_ocr_batch.py           # OCR",
                "scripts/46_merge_corpora.py       # 语料合并 + 精确去重",
                "scripts/49_minhash_dedup.py       # MinHash 5-gram/64sig/0.8",
                "scripts/53_clean_corpus.py        # OCR<0.40 过滤",
                "scripts/51_structure_full.py      # PP-StructureV3 @200dpi",
                "scripts/64_build_structure_corpus.py",
                "scripts/65_structure_index_full.py",
                "scripts/66_table_qc.py",
                "scripts/67_pair_blocks.py",
                "scripts/68_merge_structure_corpus.py",
                "scripts/71_rebuild_corpus_hq.py  # 掩 severe 表 + 回填公式编号",
                "scripts/68_merge_structure_corpus.py --src-struct structured-corpus-hq-20261113",
                "scripts/72_table_repair.py       # 300 DPI 返修（未并回）",
                "scripts/73_corpus_quality_report.py",
            ],
        },
        "files": sorted(entries, key=lambda e: e["path"]),
    }
    (out / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nmanifest: {len(entries)} files, {total_bytes/1e9:.2f}GB, "
          f"{total_records} records, {total_chars/1e9:.2f}B chars "
          f"({time.perf_counter()-t0:.0f}s)", flush=True)
    print(f"out: {out}", flush=True)


if __name__ == "__main__":
    main()
