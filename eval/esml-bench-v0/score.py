#!/usr/bin/env python3
"""聚合 ESML-Bench v0 results.jsonl → report.md。"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/home/ai4e-hermes/ai4ellm/eval/esml-bench-v0/runs/reference")
    args = ap.parse_args()
    d = Path(args.results)
    rows = [json.loads(l) for l in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_cat = defaultdict(lambda: [0, 0])
    by_hidden = defaultdict(lambda: [0, 0])
    all_tests = passed_tests = 0
    tokens = 0
    elapsed = 0.0
    for r in rows:
        key = r["category"]
        by_cat[key][0] += 1
        by_cat[key][1] += int(r["score"])
        hk = "hidden" if r.get("hidden") else "visible"
        by_hidden[hk][0] += 1
        by_hidden[hk][1] += int(r["score"])
        for t in r.get("tests", []):
            all_tests += 1
            passed_tests += int(bool(t.get("passed")))
        tokens += int(r.get("tokens_in", 0)) + int(r.get("tokens_out", 0))
        elapsed += float(r.get("elapsed_s", 0))
    total = len(rows)
    passed = sum(int(r["score"]) for r in rows)
    lines = [
        "# ESML-Bench v0 报告",
        "",
        f"- run: `{d}`",
        f"- tasks: **{total}**",
        f"- pass@1: **{passed}/{total} = {passed/max(1,total):.3f}**",
        f"- tests passed: **{passed_tests}/{all_tests}**",
        f"- tokens: **{tokens}**; wall: **{elapsed:.1f}s**",
        "",
        "## 分类",
        "",
        "| category | pass | total | pass@1 |",
        "|---|---:|---:|---:|",
    ]
    for k in sorted(by_cat):
        n, p = by_cat[k]
        lines.append(f"| {k} | {p} | {n} | {p/max(1,n):.3f} |")
    lines += ["", "## Hidden / visible", "", "| split | pass | total | pass@1 |", "|---|---:|---:|---:|"]
    for k in ("visible", "hidden"):
        n, p = by_hidden[k]
        lines.append(f"| {k} | {p} | {n} | {p/max(1,n):.3f} |")
    (d / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nwrote", d / "report.md")


if __name__ == "__main__":
    main()
