#!/usr/bin/env python3
"""构建高纯度领域 CPT v2 语料（2048-token 满长打包，修复 CPT pilot 顺序截断与脏词缺陷）。

组成（默认总计 ~25M 高价值 tokens，约 12,200 条满长 2048 序列）：
1. 自有 75 本 ESML / 能源系统建模核心书稿（books-clean + books-code，~6.75M tokens，×2 过采样 ≈ 13.5M tokens）
2. HQ 结构化教材精选（cpt-hq-20261113 全库分层抽样，清洗中文字间空格、剔除英文丢空格坏书与课件）：
   - 中文专业教材 + 公式推导块：~8.5M tokens
   - 英文经典能源动力教材核心公式/理论块：~3.0M tokens
3. 验证集 val.jsonl 严格控制在 ~100k tokens（50 条满长块，单卡评估仅需 ~12 秒）。
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])")
LONG_ENG_WORD_RE = re.compile(r"[A-Za-z]{22,}")
ENG_WORD_RE = re.compile(r"[A-Za-z]{3,}")


def clean_chunk_text(t: str) -> str:
    t = CJK_SPACE_RE.sub("", t or "")
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t


def has_ocr_spacedrop(t: str) -> bool:
    words = ENG_WORD_RE.findall(t)
    if len(words) < 20:
        return False
    long_w = LONG_ENG_WORD_RE.findall(t)
    return (len(long_w) / len(words)) > 0.03


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/data/cpt-v2-20261121")
    ap.add_argument("--zh-tokens", type=int, default=8_500_000)
    ap.add_argument("--en-tokens", type=int, default=3_000_000)
    ap.add_argument("--esml-repeat", type=int, default=2)
    ap.add_argument("--seq-tokens", type=int, default=2000)
    ap.add_argument("--tokenizer", default="/data/models/llm/Qwen3.8-27B-bf16/tokenizer.json")
    ap.add_argument("--seed", type=int, default=20261121)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)

    # 按 book 聚合连续文本后再切满长 ~2000 token 块
    esml_by_book = defaultdict(list)
    for p in (
        Path("/home/ai4e-hermes/corpus/verified-20261107/books/books-clean.jsonl"),
        Path("/home/ai4e-hermes/corpus/verified-20261107/books/books-code.jsonl"),
    ):
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                t = clean_chunk_text(r.get("text") or "")
                if len(t) < 120:
                    continue
                m = r.get("meta") or {}
                b = f"esml__{m.get('book', 'book')}__{p.stem}"
                esml_by_book[b].append((int(m.get("chunk_index") or 0), t))

    for b in esml_by_book:
        esml_by_book[b].sort(key=lambda x: x[0])

    # 全库分层扫描 cpt-hq（水塘/步进抽样覆盖全部 6,490 本书，而非只取文件头部）
    hq_path = Path("/home/ai4e-hermes/corpus/cpt-hq-20261113/pretrain.structure.jsonl")
    zh_cands_by_book = defaultdict(list)
    en_cands_by_book = defaultdict(list)
    stats = Counter()

    with hq_path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            # 步进 4 遍历全文件 398.9 万条 -> 均匀扫描 ~100 万条覆盖全书目，耗时 <15s
            if idx % 4 != 0:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            raw_t = r.get("text") or ""
            if len(raw_t) < 220:
                continue
            m = r.get("meta") or {}
            bid = str(m.get("book_id") or m.get("source_file") or "")
            if "课件" in bid or "笔记-" in bid:
                stats["skip_courseware"] += 1
                continue
            if "[表格：结构识别质量不足" in raw_t and len(raw_t) < 500:
                continue
            if has_ocr_spacedrop(raw_t):
                stats["skip_spacedrop"] += 1
                continue
            qscore = float(m.get("quality_score") or 0.7)
            if qscore < 0.50:
                continue
            t = clean_chunk_text(raw_t)
            cjk = len(CJK_RE.findall(t)) / max(1, len(t))
            has_eq = ("$$" in t) or ("\\frac" in t)
            cidx = int(m.get("chunk_index") or idx)
            if cjk >= 0.25:
                if len(zh_cands_by_book[bid]) < 30:
                    zh_cands_by_book[bid].append((0 if has_eq else 1, cidx, t))
            elif cjk < 0.05 and has_eq:
                if len(en_cands_by_book[bid]) < 15:
                    en_cands_by_book[bid].append((0, cidx, t))

    def pack_books(book_map, target_toks, group_name, repeat=1):
        books = list(book_map.keys())
        rng.shuffle(books)
        packed = []
        used_toks = 0
        for rep in range(repeat):
            if target_toks and used_toks >= target_toks:
                break
            rng.shuffle(books)
            for b in books:
                if target_toks and used_toks >= target_toks:
                    break
                entries = book_map[b]
                if entries and len(entries[0]) == 3:
                    # 先按是否含公式优先，再恢复块序拼接
                    chosen = sorted(entries, key=lambda x: (x[0], x[1]))[:16]
                    chosen.sort(key=lambda x: x[1])
                    texts = [x[2] for x in chosen]
                else:
                    texts = [x[1] for x in entries]
                buf = []
                buf_toks = 0
                for t in texts:
                    nt = len(tok.encode(t).ids)
                    if nt > args.seq_tokens:
                        # 超长单块按字符安全切两半
                        mid = len(t) // 2
                        parts = [t[:mid], t[mid:]]
                    else:
                        parts = [t]
                    for pt in parts:
                        pnt = len(tok.encode(pt).ids)
                        if buf and buf_toks + pnt + 2 > args.seq_tokens:
                            joined = "\n\n".join(buf)
                            packed.append({
                                "text": joined,
                                "meta": {"book_id": b, "group": group_name, "tokens": buf_toks, "rep": rep},
                            })
                            used_toks += buf_toks
                            buf, buf_toks = [], 0
                            if target_toks and used_toks >= target_toks:
                                break
                        buf.append(pt)
                        buf_toks += pnt + 2
                    if target_toks and used_toks >= target_toks:
                        break
                if buf and buf_toks >= 350 and (not target_toks or used_toks < target_toks):
                    joined = "\n\n".join(buf)
                    packed.append({
                        "text": joined,
                        "meta": {"book_id": b, "group": group_name, "tokens": buf_toks, "rep": rep},
                    })
                    used_toks += buf_toks
        return packed, used_toks

    esml_packs, esml_toks = pack_books(esml_by_book, 0, "esml_books", repeat=args.esml_repeat)
    zh_packs, zh_toks = pack_books(zh_cands_by_book, args.zh_tokens, "zh_hq", repeat=1)
    en_packs, en_toks = pack_books(en_cands_by_book, args.en_tokens, "en_hq", repeat=1)

    all_packs = esml_packs + zh_packs + en_packs
    # 按 book_id 切出 ~100k tokens 的轻量验证集（仅取 rep==0 防止过采样书泄漏到 val）
    train_rows, val_rows = [], []
    val_toks = 0
    rng.shuffle(all_packs)
    val_books = set()
    for r in all_packs:
        b = r["meta"]["book_id"]
        bh = int(hashlib.md5(b.encode()).hexdigest()[:8], 16)
        if bh % 50 == 0 and val_toks < 100_000:
            val_books.add(b)
            if r["meta"]["rep"] == 0:
                val_rows.append(r)
                val_toks += r["meta"]["tokens"]

    for r in all_packs:
        if r["meta"]["book_id"] in val_books:
            continue
        train_rows.append(r)
    rng.shuffle(train_rows)

    for fn, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with (out_dir / fn).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_records": len(train_rows),
        "val_records": len(val_rows),
        "train_tokens": sum(r["meta"]["tokens"] for r in train_rows),
        "val_tokens": val_toks,
        "by_group_tokens": {
            "esml_books": esml_toks,
            "zh_hq": zh_toks,
            "en_hq": en_toks,
        },
        "distinct_books": {
            "esml": len(esml_by_book),
            "zh_candidates": len(zh_cands_by_book),
            "en_candidates": len(en_cands_by_book),
        },
        "filter_stats": dict(stats),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
