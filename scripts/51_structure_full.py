#!/usr/bin/env python3
"""全量 PP-StructureV3：按书分片，逐页输出公式 LaTeX / 表格 HTML / 图区。

用法（GPU2/GPU3 各一个 worker）：
  CUDA_VISIBLE_DEVICES=2 .venv-paddle/bin/python scripts/51_structure_full.py \
      --shard-index 0 --num-shards 2
断点：<out>/<book_id>/p<page>.done 存在则跳过。
"""
import argparse
import json
import time
from pathlib import Path

import pymupdf

STAGING = Path("/home/ai4e-hermes/ai4ellm/runs/2026-11-05-ocr-staging.jsonl")
BOOKS = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")


def load_books() -> list[dict]:
    bm = {}
    for line in BOOKS.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        bm[r["book_id"]] = r
    out = []
    for line in STAGING.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "error" in r or not r.get("pages"):
            continue
        prefix = "orig" if r["batch"] == "original" else "imp"
        bid = f"{prefix}__{r['stem']}"
        rec = bm.get(bid)
        if not rec or not Path(rec["source_path"]).exists():
            continue
        out.append({"book_id": bid, "pdf": rec["source_path"], "pages": int(r["pages"])})
    out.sort(key=lambda x: x["book_id"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--out", default="/home/ai4e-hermes/corpus/structured-full-20261105")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--max-pages", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    books = [b for i, b in enumerate(load_books()) if i % args.num_shards == args.shard_index]
    print(json.dumps({"worker": args.shard_index, "books": len(books),
                      "pages": sum(b["pages"] for b in books)}), flush=True)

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

    manifest = (out / f"manifest-s{args.shard_index}.jsonl").open("a", encoding="utf-8")
    done_pages = 0
    t_start = time.perf_counter()
    for bi, b in enumerate(books, 1):
        bid, pdf, pages = b["book_id"], Path(b["pdf"]), b["pages"]
        bdir = out / bid
        bdir.mkdir(parents=True, exist_ok=True)
        try:
            doc = pymupdf.open(pdf)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"worker": args.shard_index, "book": bid,
                              "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
            continue
        n = min(pages, doc.page_count)
        for pno in range(n):
            marker = bdir / f"p{pno}.done"
            if marker.exists():
                continue
            t0 = time.perf_counter()
            pdir = bdir / f"p{pno}_0"
            pdir.mkdir(parents=True, exist_ok=True)
            png = bdir / f"p{pno}.png"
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
            info = {"book_id": bid, "page": pno, "elapsed_s": round(time.perf_counter() - t0, 2),
                    "formula": 0, "tables": 0, "md_chars": 0}
            for i, r in enumerate(results):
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
            md = next(pdir.glob("**/*.md"), None)
            if md:
                info["md_chars"] = md.stat().st_size
            marker.write_text("1")
            png.unlink(missing_ok=True)
            done_pages += 1
            manifest.write(json.dumps(info, ensure_ascii=False) + "\n")
            manifest.flush()
            if done_pages % 10 == 0:
                el = time.perf_counter() - t_start
                print(json.dumps({"worker": args.shard_index, "book": bi, "of": len(books),
                                  "book_id": bid[:40], "page": pno, "done_pages": done_pages,
                                  "pages_per_s": round(done_pages / el, 3),
                                  "elapsed_s": round(el, 1)}, ensure_ascii=False), flush=True)
            if args.max_pages and done_pages >= args.max_pages:
                doc.close()
                manifest.close()
                print(json.dumps({"worker": args.shard_index, "max_pages_reached": done_pages}))
                return
        doc.close()
        print(json.dumps({"worker": args.shard_index, "book_done": bi, "of": len(books),
                          "book_id": bid, "pages": n, "done_pages": done_pages},
                         ensure_ascii=False), flush=True)
    manifest.close()
    print(json.dumps({"worker": args.shard_index, "finished": True, "done_pages": done_pages,
                      "elapsed_s": round(time.perf_counter() - t_start, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
