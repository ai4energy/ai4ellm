#!/usr/bin/env python3
"""合并语料质量抽检：按来源统计质量分/长度/噪声，并抽样展示。"""
import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def pct(vals, q):
    if not vals:
        return None
    vals = sorted(vals)
    i = min(len(vals) - 1, max(0, int(len(vals) * q) - 1))
    return round(vals[i], 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/home/ai4e-hermes/corpus/merged-20261105/pretrain.jsonl")
    ap.add_argument("--sample-per-source", type=int, default=6)
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/runs/2026-11-05-corpus-audit.json")
    args = ap.parse_args()
    random.seed(42)
    stats = defaultdict(lambda: {
        "records": 0, "chars": 0, "scores": [], "lengths": [], "noise": [],
        "low_035": 0, "low_040": 0, "cats": Counter(), "samples": [],
    })
    seen = 0
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = rec.get("text") or ""
            meta = rec.get("meta") or {}
            src = meta.get("source_batch") or "unknown"
            s = stats[src]
            s["records"] += 1
            s["chars"] += len(text)
            s["lengths"].append(len(text))
            q = meta.get("quality_score")
            if isinstance(q, (int, float)):
                s["scores"].append(float(q))
                if q < 0.35:
                    s["low_035"] += 1
                if q < 0.40:
                    s["low_040"] += 1
            nz = (meta.get("quality") or {}).get("noise_ratio")
            if isinstance(nz, (int, float)):
                s["noise"].append(float(nz))
            s["cats"][meta.get("category") or ""] += 1
            seen += 1
            if len(s["samples"]) < args.sample_per_source and random.random() < 0.002:
                s["samples"].append({"text": text[:400], "meta": {
                    k: meta.get(k) for k in ("source_file", "category", "quality_score", "quality")
                }})
    out = {"input": args.input, "records": seen, "sources": {}}
    for src, s in stats.items():
        out["sources"][src] = {
            "records": s["records"],
            "chars": s["chars"],
            "score_p10": pct(s["scores"], 0.10),
            "score_p50": pct(s["scores"], 0.50),
            "score_p90": pct(s["scores"], 0.90),
            "score_mean": round(statistics.mean(s["scores"]), 4) if s["scores"] else None,
            "low_0.35": s["low_035"],
            "low_0.40": s["low_040"],
            "len_p50": pct(s["lengths"], 0.50),
            "len_p90": pct(s["lengths"], 0.90),
            "noise_mean": round(statistics.mean(s["noise"]), 4) if s["noise"] else None,
            "categories": s["cats"].most_common(8),
            "samples": s["samples"],
        }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for src, s in out["sources"].items():
        print(f"== {src}: records={s['records']} chars={s['chars']} "
              f"score p10/p50/p90={s['score_p10']}/{s['score_p50']}/{s['score_p90']} "
              f"low<0.35={s['low_0.35']} low<0.40={s['low_0.40']} "
              f"len p50/p90={s['len_p50']}/{s['len_p90']} noise={s['noise_mean']}")
        for sm in s["samples"][:3]:
            print("  -", sm["meta"].get("source_file", "")[:50], "| q=", sm["meta"].get("quality_score"))
            print("   ", sm["text"][:180].replace("\n", " "))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
