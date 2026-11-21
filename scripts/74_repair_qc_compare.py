#!/usr/bin/env python3
"""对比 300 DPI 返修页与原 200 DPI 页的表格 QC 结果。

输入：
- `corpus/structured-repair-20261113/<book>/p<page>_0/p<page>/p<page>/p<page>_res.json`
  （72 的 save 路径比全量版多一层同名目录）
- `corpus/structured-table-qc-20261112/tables-qc.jsonl`（原 QC 逐表结果）

输出：
- `corpus/structured-repair-qc-20261113/report.json`
- `compare.jsonl`（逐页：old/new 表数、severe 数）
"""
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

REPAIR = Path("/home/ai4e-hermes/corpus/structured-repair-20261113")
QC = Path("/home/ai4e-hermes/corpus/structured-table-qc-20261112/tables-qc.jsonl")
OUT = Path("/home/ai4e-hermes/corpus/structured-repair-qc-20261113")


def import_66():
    spec = importlib.util.spec_from_file_location(
        "qc66", "/home/ai4e-hermes/ai4ellm/scripts/66_table_qc.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    qc66 = import_66()
    OUT.mkdir(parents=True, exist_ok=True)

    old = defaultdict(list)
    with QC.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            old[(r["book_id"], str(r["page"]))].append(r)

    rows = []
    st = Counter()
    per_book = defaultdict(lambda: Counter())
    for book_dir in sorted(p for p in REPAIR.iterdir() if p.is_dir()):
        book = book_dir.name
        for marker in book_dir.glob("p*.done"):
            page = marker.stem                 # pXXX
            pdir = book_dir / f"{page}_0" / page / page
            res = pdir / f"{page}_res.json"
            if not res.exists():
                st["missing_res"] += 1
                continue
            try:
                d = json.loads(res.read_text(encoding="utf-8"))
            except Exception:
                st["bad_json"] += 1
                continue
            payload = d.get("res", d)
            new_tables = []
            for b in payload.get("parsing_res_list") or []:
                if b.get("block_label") != "table":
                    continue
                q = qc66.qc_table(b.get("block_content") or "")
                new_tables.append(q)
            o = old.get((book, page), [])
            row = {
                "book_id": book, "page": page,
                "old_tables": len(o), "old_severe": sum(1 for x in o if x.get("severe")),
                "new_tables": len(new_tables),
                "new_severe": sum(1 for x in new_tables if x["severe"]),
            }
            rows.append(row)
            st["pages"] += 1
            st["old_tables"] += row["old_tables"]
            st["old_severe"] += row["old_severe"]
            st["new_tables"] += row["new_tables"]
            st["new_severe"] += row["new_severe"]
            if row["old_severe"] and not row["new_severe"]:
                st["page_fixed"] += 1
            elif row["new_severe"] < row["old_severe"]:
                st["page_improved"] += 1
            elif row["new_severe"] > row["old_severe"]:
                st["page_worse"] += 1
            else:
                st["page_same"] += 1
            pb = per_book[book]
            pb["pages"] += 1
            pb["old_tables"] += row["old_tables"]
            pb["old_severe"] += row["old_severe"]
            pb["new_tables"] += row["new_tables"]
            pb["new_severe"] += row["new_severe"]

    def rate(a, b):
        return round(100.0 * a / b, 2) if b else None

    report = {
        "pages": st["pages"],
        "old_tables": st["old_tables"],
        "old_severe": st["old_severe"],
        "old_severe_pct": rate(st["old_severe"], st["old_tables"]),
        "new_tables": st["new_tables"],
        "new_severe": st["new_severe"],
        "new_severe_pct": rate(st["new_severe"], st["new_tables"]),
        "page_fixed": st["page_fixed"],
        "page_improved": st["page_improved"],
        "page_same": st["page_same"],
        "page_worse": st["page_worse"],
        "missing_res": st["missing_res"],
        "bad_json": st["bad_json"],
        "per_book": {k: dict(v) for k, v in sorted(per_book.items())},
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    with (OUT / "compare.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
