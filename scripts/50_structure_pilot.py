#!/usr/bin/env python3
"""PP-StructureV3 pilot：对核心教材抽样页做公式/表格/图区结构化。

输出：
  <out>/pages/<book_id>/p<page>.png
  <out>/pages/<book_id>/p<page>.md / .json
  <out>/pilot-manifest.jsonl
用法：
  CUDA_VISIBLE_DEVICES=3 .venv-paddle/bin/python scripts/50_structure_pilot.py \
      --books 10 --pages-per-book 10
"""
import argparse
import json
import time
from pathlib import Path

import pymupdf

DEFAULT_BOOKS = [
    "imp__2019-卢玫主-工程热力学-清华大学出版社",
    "imp__2005-陈爱玲-工程热力学与传热学-大连海事大学出版社",
    "imp__2016-次英-流体力学与传热学基础-科学出版社",
    "imp__2009-张洪流-化工原理流体流动与传热分册学习指导书-国防工业出版社",
    "imp__2011-李玉林-化工热力学简明教程-中国水利水电出版社",
    "imp__2016-王松岑-大规模储能技术及其在电力系统中的应用-中国电力出版社",
    "imp__2017-王艳艳-氢气储能与发电开发-化学工业出版社",
    "imp__2013-朱光明-电站锅炉劣质煤掺混及优化燃烧技术-中国电力出版社",
    "imp__2012-骆纯珊-压水堆核电厂热工水力及工程热力学基础-原子能出版社",
    "imp__2018-谭羽非-高等工程热力学-哈尔滨工业大学出版社",
]


def load_manifest(path: str) -> dict:
    out = {}
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[r["book_id"]] = r
    return out


def pick_pages(n: int, k: int) -> list[int]:
    if n <= 0:
        return []
    lo, hi = max(1, int(n * 0.15)), max(2, int(n * 0.85))
    if hi <= lo:
        lo, hi = 1, n - 1
    if k == 1:
        return [lo]
    step = max(1, (hi - lo) // (k - 1))
    pages = [min(hi, lo + i * step) for i in range(k)]
    return sorted(set(pages))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
    ap.add_argument("--out", default="/home/ai4e-hermes/corpus/structured-pilot-20261105")
    ap.add_argument("--books", type=int, default=10)
    ap.add_argument("--pages-per-book", type=int, default=10)
    ap.add_argument("--book-ids", default="")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--all-pages", action="store_true")
    ap.add_argument("--device", default="gpu")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.manifest)
    ids = [x for x in (args.book_ids.split(",") if args.book_ids else DEFAULT_BOOKS) if x]
    ids = ids[:args.books]

    from paddleocr import PPStructureV3
    pipeline = PPStructureV3(
        device=args.device,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        use_table_recognition=True,
        use_formula_recognition=True,
        use_chart_recognition=False,
        use_seal_recognition=False,
    )

    mf = (out / "pilot-manifest.jsonl").open("w", encoding="utf-8")
    total = 0
    t_start = time.perf_counter()
    for bid in ids:
        rec = manifest.get(bid)
        if not rec:
            print(json.dumps({"skip": bid, "reason": "not in manifest"}, ensure_ascii=False), flush=True)
            continue
        pdf = Path(rec["source_path"])
        try:
            doc = pymupdf.open(pdf)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"skip": bid, "reason": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
            continue
        pages = list(range(doc.page_count)) if args.all_pages else pick_pages(doc.page_count, args.pages_per_book)
        bdir = out / "pages" / bid
        bdir.mkdir(parents=True, exist_ok=True)
        for pno in pages:
            t0 = time.perf_counter()
            png = bdir / f"p{pno}.png"
            try:
                pix = doc.load_page(pno).get_pixmap(matrix=pymupdf.Matrix(args.dpi / 72, args.dpi / 72))
                pix.save(str(png))
                results = pipeline.predict(str(png))
            except Exception as exc:  # noqa: BLE001
                row = {"book_id": bid, "page": pno, "error": f"{type(exc).__name__}: {exc}"}
                mf.write(json.dumps(row, ensure_ascii=False) + "\n"); mf.flush()
                continue
            info = {"book_id": bid, "page": pno, "elapsed_s": round(time.perf_counter() - t0, 1),
                    "formula": 0, "tables": 0, "markdown_chars": 0, "layouts": []}
            for i, r in enumerate(results):
                base = bdir / f"p{pno}_{i}"
                for method in ("save_to_markdown", "save_to_json"):
                    fn = getattr(r, method, None)
                    if callable(fn):
                        try:
                            fn(str(base))
                        except Exception:
                            pass
                d = getattr(r, "json", None)
                if callable(d):
                    d = d()
                if isinstance(d, dict):
                    payload = d.get("res", d)
                    info["formula"] += len(payload.get("formula_res_list") or [])
                    info["tables"] += len(payload.get("table_res_list") or [])
                    info["markdown_chars"] += len(payload.get("markdown", "") or "")
                    lay = payload.get("layout_det_res")
                    if isinstance(lay, dict):
                        info["layouts"] = lay.get("label", []) or []
            mf.write(json.dumps(info, ensure_ascii=False) + "\n"); mf.flush()
            total += 1
            print(json.dumps({**info, "pages_done": total,
                              "elapsed_total_s": round(time.perf_counter() - t_start, 1)},
                             ensure_ascii=False), flush=True)
        doc.close()
    mf.close()
    print(json.dumps({"done_pages": total, "out": str(out),
                      "elapsed_s": round(time.perf_counter() - t_start, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
