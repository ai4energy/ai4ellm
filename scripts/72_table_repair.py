#!/usr/bin/env python3
"""坏表二次 pass：对 QC 判为 severe 的页用 300 DPI 重跑 PP-StructureV3。

选择逻辑：
- 读 `structured-table-qc-20261112/top-books.json` 的 top N 本书；
- 每本书只取 **含 severe 表的页**（来自 `tables-qc.jsonl`），不重跑整本；
- 用 `books-merged/manifest.jsonl` 把 book_id 映射回 PDF，按 300 DPI 渲染；
- 输出 `corpus/structured-repair-20261113/<book_id>/p<page>/`，结构与全量一致。

跑完用 `66_table_qc.py` 的逻辑对新页面重新 QC，和原 200 DPI 结果逐页对比。

用法（GPU3）：
  CUDA_VISIBLE_DEVICES=3 .venv-paddle/bin/python scripts/72_table_repair.py \
      --top-n 20 --dpi 300
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import pymupdf

BOOKS = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
QC = Path("/home/ai4e-hermes/corpus/structured-table-qc-20261112")
OUT = Path("/home/ai4e-hermes/corpus/structured-repair-20261113")


def load_books() -> dict[str, Path]:
    out = {}
    with BOOKS.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            bid = r.get("book_id")
            sp = r.get("source_path")
            if bid and sp and Path(sp).exists():
                out[bid] = Path(sp)
    return out


def severe_pages(top_n: int) -> dict[str, list[int]]:
    top = json.loads((QC / "top-books.json").read_text(encoding="utf-8"))
    chosen = {b["book_id"] for b in top[:top_n]}
    pages = defaultdict(set)
    with (QC / "tables-qc.jsonl").open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["severe"] and r["book_id"] in chosen:
                pg = str(r["page"])
                if pg.startswith("p") and pg[1:].isdigit():
                    pages[r["book_id"]].add(int(pg[1:]))
    return {k: sorted(v) for k, v in pages.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--max-pages", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1,
                    help="按书分片；多卡并行时每个卡一个 shard")
    ap.add_argument("--page-list", default="",
                    help="JSON 文件 {book_id: [pages]}；只跑这些页（多卡细分用）")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    books = load_books()
    if args.page_list:
        sel = json.loads(Path(args.page_list).read_text(encoding="utf-8"))
        plan = []
        for bid, pages in sel.items():
            if bid not in books:
                print(f"  ! no pdf for {bid}", flush=True)
                continue
            plan.append((bid, books[bid], sorted(pages)))
    else:
        targets = severe_pages(args.top_n)
        plan = []
        for bid, pages in targets.items():
            if bid not in books:
                print(f"  ! no pdf for {bid}", flush=True)
                continue
            plan.append((bid, books[bid], pages))
        if args.num_shards > 1:
            plan = [x for i, x in enumerate(plan) if i % args.num_shards == args.shard_index]
    total = sum(len(p) for _, _, p in plan)
    print(json.dumps({"books": len(plan), "pages": total, "dpi": args.dpi,
                      "shard": [args.shard_index, args.num_shards]}), flush=True)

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

    manifest = (out / "manifest.jsonl").open("a", encoding="utf-8")
    done = 0
    t_start = time.perf_counter()
    for bi, (bid, pdf, pages) in enumerate(plan, 1):
        bdir = out / bid
        bdir.mkdir(parents=True, exist_ok=True)
        try:
            doc = pymupdf.open(pdf)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"book": bid, "error": repr(exc)}, ensure_ascii=False), flush=True)
            continue
        for pno in pages:
            marker = bdir / f"p{pno}.done"
            if marker.exists():
                continue
            if args.max_pages and done >= args.max_pages:
                break
            pdir = bdir / f"p{pno}_0" / f"p{pno}"
            pdir.mkdir(parents=True, exist_ok=True)
            png = bdir / f"p{pno}.png"
            t0 = time.perf_counter()
            try:
                doc.load_page(pno).get_pixmap(
                    matrix=pymupdf.Matrix(args.dpi / 72, args.dpi / 72)).save(str(png))
                results = pipeline.predict(str(png))
            except Exception as exc:  # noqa: BLE001
                manifest.write(json.dumps({"book_id": bid, "page": pno,
                                           "error": f"{type(exc).__name__}: {exc}"},
                                          ensure_ascii=False) + "\n")
                manifest.flush()
                png.unlink(missing_ok=True)
                continue
            info = {"book_id": bid, "page": pno, "dpi": args.dpi,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "formula": 0, "tables": 0, "md_chars": 0}
            for r in results:
                base = pdir / f"p{pno}"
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
            md = next(pdir.glob("*.md"), None)
            if md:
                info["md_chars"] = md.stat().st_size
            marker.write_text("1")
            png.unlink(missing_ok=True)
            done += 1
            manifest.write(json.dumps(info, ensure_ascii=False) + "\n")
            manifest.flush()
            if done % 10 == 0:
                el = time.perf_counter() - t_start
                print(json.dumps({"book": bi, "of": len(plan), "book_id": bid[:38],
                                  "page": pno, "done": done, "total": total,
                                  "pages_per_s": round(done / el, 3),
                                  "elapsed_s": round(el, 1)}, ensure_ascii=False), flush=True)
        if args.max_pages and done >= args.max_pages:
            break
    manifest.close()
    print(json.dumps({"done": done, "total": total,
                      "elapsed_s": round(time.perf_counter() - t_start, 1),
                      "out": str(out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
