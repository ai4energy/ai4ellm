#!/usr/bin/env python3
"""对暂存书做文本层体检：页数、有字页、字符数，判定 text/mixed/scan。"""
import argparse
import csv
import json
from pathlib import Path

MAP = Path("/data/home/ai4e-hermes/books-inbox-20261115/mapping.tsv")
OUT = Path("/home/ai4e-hermes/ai4ellm/data/new-books-20261115")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", default=str(MAP))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import fitz
    rows = list(csv.DictReader(open(args.mapping, encoding="utf-8"), delimiter="\t"))
    pdfs = [r for r in rows if r["new_name"].lower().endswith(".pdf")]
    if args.limit:
        pdfs = pdfs[:args.limit]
    with (out / "textlayer.tsv").open("w", encoding="utf-8") as f:
        f.write("category\tnew_name\tpages\ttext_pages\tchars\tchars_per_page\t"
                "text_frac\tverdict\terror\n")
        for i, r in enumerate(pdfs, 1):
            path = Path("/data/home/ai4e-hermes/books-inbox-20261115") / r["category"] / r["new_name"]
            pages = text_pages = chars = 0
            err = ""
            try:
                d = fitz.open(path)
                pages = len(d)
                for p in d:
                    t = p.get_text().strip()
                    chars += len(t)
                    if len(t) >= 50:
                        text_pages += 1
                d.close()
            except Exception as e:
                err = repr(e)[:80]
            cpp = chars / max(1, pages)
            frac = text_pages / max(1, pages)
            if err:
                verdict = "error"
            elif frac >= 0.6 and cpp >= 150:
                verdict = "text"
            elif frac >= 0.2:
                verdict = "mixed"
            else:
                verdict = "scan"
            f.write(f"{r['category']}\t{r['new_name']}\t{pages}\t{text_pages}\t{chars}\t"
                    f"{cpp:.1f}\t{frac:.3f}\t{verdict}\t{err}\n")
            f.flush()
            if i % 100 == 0:
                print(f"[{i}/{len(pdfs)}]", flush=True)
    print(json.dumps({"pdfs": len(pdfs), "out": str(out / "textlayer.tsv")}))


if __name__ == "__main__":
    main()
