#!/usr/bin/env python3
"""批量 OCR worker：按 shard 处理 needs_ocr.jsonl，逐页断点续跑。

容器内运行示例见 scripts/26_start_ocr.sh。
输出:
  <out_dir>/<stem>.jsonl   每页 {page,lines,chars,text}
  <out_dir>/<stem>.md
  <out_dir>/progress.json  当前书籍/页/速度
  <out_dir>/failures.jsonl
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pymupdf


def collect_texts(result) -> list[str]:
    texts: list[str] = []
    for r in result:
        d = getattr(r, "json", None)
        if callable(d):
            d = d()
        if d is None and isinstance(r, dict):
            d = r
        if not isinstance(d, dict):
            continue
        payload = d.get("res", d)
        texts.extend(payload.get("rec_texts") or [])
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--max-books", type=int, default=0)
    ap.add_argument("--start-index", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    books = [json.loads(l) for l in open(args.list, encoding="utf-8")]
    books = [b for i, b in enumerate(books) if i % args.num_shards == args.shard_index]
    books = books[args.start_index:]
    if args.max_books:
        books = books[:args.max_books]
    print(json.dumps({"worker_shard": args.shard_index, "books": len(books)}), flush=True)

    from paddleocr import PaddleOCR
    ocr = PaddleOCR(
        lang="ch",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device=args.device,
    )

    progress_path = out / "progress.json"
    failures_path = out / "failures.jsonl"
    t_worker = time.perf_counter()
    pages_done_total = 0
    for bi, book in enumerate(books, 1):
        pdf = Path(book["path"])
        stem = pdf.stem
        jsonl = out / f"{stem}.jsonl"
        md = out / f"{stem}.md"
        done: dict[int, dict] = {}
        if jsonl.exists():
            for line in jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    done[int(r["page"])] = r
        try:
            doc = pymupdf.open(pdf)
        except Exception as exc:  # noqa: BLE001
            with failures_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"path": str(pdf), "error": f"{type(exc).__name__}: {exc}"},
                                   ensure_ascii=False) + "\n")
            continue
        pages = doc.page_count
        todo = [p for p in range(pages) if p not in done]
        if not todo:
            doc.close()
            print(f"[{bi}/{len(books)}] skip complete {stem}", flush=True)
            continue
        print(f"[{bi}/{len(books)}] OCR {stem} pages={pages} todo={len(todo)}", flush=True)
        t0 = time.perf_counter()
        n = 0
        with jsonl.open("a", encoding="utf-8") as jf:
            for pno in todo:
                try:
                    page = doc.load_page(pno)
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(args.dpi / 72, args.dpi / 72))
                    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                        pix.height, pix.width, pix.n)
                    if pix.n == 3:
                        arr = arr[:, :, ::-1]
                except Exception as exc:  # noqa: BLE001
                    with failures_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"path": str(pdf), "page": pno,
                                            "error": f"{type(exc).__name__}: {exc}"},
                                           ensure_ascii=False) + "\n")
                    continue
                try:
                    result = ocr.predict(arr)
                except Exception as exc:  # noqa: BLE001
                    with failures_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"path": str(pdf), "page": pno,
                                            "error": f"{type(exc).__name__}: {exc}"},
                                           ensure_ascii=False) + "\n")
                    continue
                texts = collect_texts(result)
                rec = {"page": pno, "lines": len(texts),
                       "chars": sum(len(t) for t in texts), "text": "\n".join(texts)}
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jf.flush()
                done[pno] = rec
                n += 1
                pages_done_total += 1
                if n % 20 == 0:
                    el = time.perf_counter() - t0
                    progress_path.write_text(json.dumps({
                        "shard": args.shard_index, "book": bi, "book_name": stem,
                        "book_pages_done": n, "book_pages_total": len(todo),
                        "pages_per_s": round(n / el, 3),
                        "pages_done_total": pages_done_total,
                        "elapsed_s": round(time.perf_counter() - t_worker, 1),
                    }, ensure_ascii=False), encoding="utf-8")
        doc.close()
        ordered = [done[p] for p in sorted(done)]
        md.write_text("\n\n".join(
            f"<!-- page {r['page'] + 1} -->\n{r['text']}" for r in ordered),
            encoding="utf-8")
        el = time.perf_counter() - t0
        print(json.dumps({"book": stem, "pages": n, "elapsed_s": round(el, 1),
                          "pages_per_s": round(n / el, 3) if el else 0}), flush=True)

    progress_path.write_text(json.dumps({
        "shard": args.shard_index, "done": True, "books": len(books),
        "pages_done_total": pages_done_total,
        "elapsed_s": round(time.perf_counter() - t_worker, 1),
    }, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
