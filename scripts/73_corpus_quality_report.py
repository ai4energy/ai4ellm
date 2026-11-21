#!/usr/bin/env python3
"""对最终 CPT 语料做质量体检。

全量流式统计 + 分层抽样做文本级指标。

指标：
- 来源分布、chunk 长度、每本书 chunk 数分布
- 字符构成：CJK / ASCII 字母 / 数字 / 标点 / 空白 / 其他（含 PUA、U+FFFD）
- 结构标记：[图]、[表格：...已过滤]、<table>、$$ / $ 公式
- 噪声：替换符、控制字符、同一字符长串、纯页码/纯标点行占比、行重复率
- 语言判定：zh / en / mixed
- original 记录的 quality_score 分布
- 抽样输出每来源 8 条原文供人工看

用法：
  .venv/bin/python scripts/73_corpus_quality_report.py \
      --input corpus/cpt-hq-20261113/pretrain.structure.jsonl \
      --out corpus/quality-20261113
"""
import argparse
import json
import random
import re
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

CJK = re.compile(r"[一-鿿]")
ASCII_ALPHA = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"[0-9]")
WS = re.compile(r"\s")
PUA = re.compile(r"[-]")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
RUN = re.compile(r"(.)\1{9,}")          # 同一字符连续 >=10
PAGE_LINE = re.compile(r"^\s*[-—–]?\s*\d{1,4}\s*[-—–]?\s*$")
PUNCT_ONLY = re.compile(r"^[\W_]+$", re.U)


def pct(x, n):
    return round(100.0 * x / max(1, n), 2)


def lang_of(text, cjk, alpha):
    zh, en = cjk + 0.04 * len(re.findall(r"[　-〿＀-￯]", text)), alpha
    if zh <= 0 and en <= 0:
        return "none"
    if zh > en * 1.5:
        return "zh"
    if en > zh * 1.5:
        return "en"
    return "mixed"


def analyze(text, st, hist):
    st["n"] += 1
    n = len(text)
    st["chars"] += n
    cjk = len(CJK.findall(text))
    alpha = len(ASCII_ALPHA.findall(text))
    st["cjk"] += cjk
    st["alpha"] += alpha
    st["digit"] += len(DIGIT.findall(text))
    st["ws"] += len(WS.findall(text))
    st["pua"] += len(PUA.findall(text))
    st["ctrl"] += len(CTRL.findall(text))
    st["repl"] += text.count("�")
    st["cjk_thin"] += 1 if cjk / max(1, n) < 0.10 else 0
    st["img_ph"] += text.count("[图]")
    st["table_masked"] += text.count("[表格：结构识别质量不足，已过滤]")
    st["table_html"] += len(re.findall(r"<table\b", text, re.I))
    st["display_math"] += text.count("$$") // 2
    st["inline_math"] += text.count("$") - 2 * (text.count("$$") // 2) * 2
    st["html_residue"] += len(re.findall(r"<(div|img|td|tr|th|span)\b", text, re.I))
    st["bad_run"] += 1 if RUN.search(text) else 0
    st["lang_" + lang_of(text, cjk, alpha)] += 1
    # 行级
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    st["lines"] += len(lines)
    st["page_lines"] += sum(1 for ln in lines if PAGE_LINE.match(ln))
    st["punct_lines"] += sum(1 for ln in lines if PUNCT_ONLY.match(ln))
    if lines:
        st["line_dup"] += len(lines) - len(set(lines))
    hist[min(6000, n) // 500 * 500] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/home/ai4e-hermes/corpus/cpt-hq-20261113/pretrain.structure.jsonl")
    ap.add_argument("--out", default="/home/ai4e-hermes/corpus/quality-20261113")
    ap.add_argument("--sample-every", type=int, default=20,
                    help="每 N 条抽 1 条做文本级分析")
    ap.add_argument("--samples-per-source", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    src_stats = defaultdict(Counter)
    src_len_hist = defaultdict(Counter)
    total = Counter()          # 全量计数（records/chars/...）
    sample_total = Counter()   # 抽样文本级统计
    sample_len_hist = Counter()
    book_chunks = Counter()
    book_chars = Counter()
    exact_hashes = Counter()
    quality_scores = []
    samples = defaultdict(list)
    rng = random.Random(20261113)
    t0 = time.perf_counter()

    with open(args.input, encoding="utf-8") as f:
        for i, line in enumerate(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                total["bad_json"] += 1
                continue
            text = r.get("text") or ""
            m = r.get("meta") or {}
            src = m.get("source_batch") or "unknown"
            total["records"] += 1
            total["chars"] += len(text)
            book = m.get("book_id") or m.get("source_file") or "?"
            book_chunks[book] += 1
            book_chars[book] += len(text)
            if not text.strip():
                total["empty"] += 1
            h = hash(text)
            exact_hashes[h] += 1
            qs = m.get("quality_score")
            if isinstance(qs, (int, float)):
                quality_scores.append(qs)
            if i % args.sample_every == 0:
                analyze(text, src_stats[src], src_len_hist[src])
                analyze(text, sample_total, sample_len_hist)
                if len(samples[src]) < args.samples_per_source:
                    pick = len(samples[src])
                    reservoir = rng.random() < 0.5
                    if pick < args.samples_per_source and reservoir:
                        samples[src].append({"book": book, "chars": len(text),
                                             "text": text[:1800]})

    elapsed = time.perf_counter() - t0
    n_books = len(book_chunks)
    chunk_counts = sorted(book_chunks.values())
    dup_groups = sum(1 for c in exact_hashes.values() if c > 1)
    dup_records = sum(c for c in exact_hashes.values() if c > 1)

    report = {
        "input": args.input,
        "elapsed_s": round(elapsed, 1),
        "records": total["records"],
        "chars": total["chars"],
        "avg_chunk_chars": round(total["chars"] / max(1, total["records"]), 1),
        "empty_chunks": total["empty"],
        "books": n_books,
        "chunks_per_book": {
            "min": chunk_counts[0] if chunk_counts else 0,
            "p25": chunk_counts[len(chunk_counts) // 4] if chunk_counts else 0,
            "median": statistics.median(chunk_counts) if chunk_counts else 0,
            "p75": chunk_counts[3 * len(chunk_counts) // 4] if chunk_counts else 0,
            "p95": chunk_counts[int(len(chunk_counts) * 0.95)] if chunk_counts else 0,
            "max": chunk_counts[-1] if chunk_counts else 0,
        },
        "books_under_10_chunks": sum(1 for c in chunk_counts if c < 10),
        "exact_dup_groups": dup_groups,
        "exact_dup_records": dup_records,
        "quality_score": {
            "n": len(quality_scores),
            "min": round(min(quality_scores), 3) if quality_scores else None,
            "p10": round(sorted(quality_scores)[len(quality_scores) // 10], 3) if quality_scores else None,
            "median": round(statistics.median(quality_scores), 3) if quality_scores else None,
            "max": round(max(quality_scores), 3) if quality_scores else None,
        },
        "sampled": {},
        "by_source": {},
    }
    items = [("ALL", sample_total, sample_len_hist)] + [
        (k, v, src_len_hist[k]) for k, v in src_stats.items()]
    for label, st, hist in items:
        n = st["n"]
        if not n:
            continue
        d = {
            "records_sampled": n,
            "avg_chars": round(st["chars"] / n, 1),
            "cjk_pct": pct(st["cjk"], st["chars"]),
            "alpha_pct": pct(st["alpha"], st["chars"]),
            "digit_pct": pct(st["digit"], st["chars"]),
            "pua_pct": pct(st["pua"], st["chars"]),
            "replacement_pct": pct(st["repl"], st["chars"]),
            "ctrl_pct": pct(st["ctrl"], st["chars"]),
            "cjk_thin_chunks_pct": pct(st["cjk_thin"], n),
            "img_placeholder_per_chunk": round(st["img_ph"] / n, 2),
            "table_masked_per_chunk": round(st["table_masked"] / n, 2),
            "table_html_per_chunk": round(st["table_html"] / n, 2),
            "display_math_per_chunk": round(st["display_math"] / n, 2),
            "html_residue_per_chunk": round(st["html_residue"] / n, 2),
            "bad_run_chunks_pct": pct(st["bad_run"], n),
            "page_number_lines_pct": pct(st["page_lines"], st["lines"]),
            "punct_only_lines_pct": pct(st["punct_lines"], st["lines"]),
            "line_dup_pct": pct(st["line_dup"], st["lines"]),
            "lang": {k[5:]: ST for k in ("lang_zh", "lang_en", "lang_mixed", "lang_none")
                     if (ST := st[k])},
            "len_hist": {str(k): v for k, v in sorted(hist.items())},
        }
        if label == "ALL":
            report["sampled"] = d
        else:
            report["by_source"][label] = d

    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    with (out / "samples.jsonl").open("w", encoding="utf-8") as f:
        for src, rows in samples.items():
            for r in rows:
                f.write(json.dumps({"source": src, **r}, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "by_source"},
                     ensure_ascii=False, indent=1))
    for src, d in report["by_source"].items():
        print(f"\n[{src}] chunks={d['records_sampled']} avg_chars={d['avg_chars']} "
              f"cjk={d['cjk_pct']}% alpha={d['alpha_pct']}% repl={d['replacement_pct']}% "
              f"pua={d['pua_pct']}% thin={d['cjk_thin_chunks_pct']}% "
              f"img={d['img_placeholder_per_chunk']} table_masked={d['table_masked_per_chunk']} "
              f"math={d['display_math_per_chunk']} lang={d['lang']}")


if __name__ == "__main__":
    main()
