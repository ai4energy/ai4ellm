#!/usr/bin/env python3
"""合并英文语料：现有英文 passage + 英文大库 passage（排除已入库书的重复），建 BM25。

输入：data/rag-en-base-20261116/{passages.jsonl,emb.npy}
      data/rag-en-lib-20261116/passages.jsonl（lang 字段）
输出：data/rag-en-20261116/{passages.jsonl,bm25,stats.json}
      另出 zh-extra.jsonl（英文大库中判定为中文、且未入库的 passage，待 GPU 嵌入）
"""
import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path

CJK = re.compile(r"[一-鿿]")
LATIN = re.compile(r"[a-z0-9_./%+\-]{2,}")


def tokenize(text):
    t = text.lower()
    latin = LATIN.findall(t)
    chars = CJK.findall(t)
    return latin + chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/home/ai4e-hermes/ai4ellm/data/rag-en-base-20261116")
    ap.add_argument("--enlib", default="/home/ai4e-hermes/ai4ellm/data/rag-en-lib-20261116")
    ap.add_argument("--zh", default="/home/ai4e-hermes/ai4ellm/data/rag-zh-20261116")
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/data/rag-en-20261116")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    base, enlib, zh, out = Path(args.base), Path(args.enlib), Path(args.zh), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    known = set()
    for p in (zh / "passages.jsonl", base / "passages.jsonl"):
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            known.add(json.loads(line)["book_id"])
    print(f"known books {len(known)}", flush=True)

    n_base = n_en = n_zh_extra = n_dup_book = 0
    with (out / "passages.jsonl").open("w", encoding="utf-8") as fo:
        for line in open(base / "passages.jsonl", encoding="utf-8"):
            fo.write(line)
            n_base += 1
        with (out / "zh-extra.jsonl").open("w", encoding="utf-8") as fz:
            for line in open(enlib / "passages.jsonl", encoding="utf-8"):
                r = json.loads(line)
                if r["book_id"] in known:
                    n_dup_book += 1
                    continue
                if r.get("lang") == "zh":
                    fz.write(line)
                    n_zh_extra += 1
                else:
                    fo.write(line)
                    n_en += 1
    print(json.dumps({"base": n_base, "enlib_en": n_en, "zh_extra": n_zh_extra,
                      "skipped_dup_book_passages": n_dup_book}), flush=True)

    import bm25s
    texts = [json.loads(l)["text"] for l in open(out / "passages.jsonl", encoding="utf-8")]
    print(f"bm25 texts {len(texts)}", flush=True)
    with Pool(args.workers) as pool:
        tokens = list(pool.imap(tokenize, texts, chunksize=2000))
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=True)
    retriever.save(str(out / "bm25"))
    stats = {"base": n_base, "enlib_en": n_en, "zh_extra": n_zh_extra,
             "dup_book_passages": n_dup_book, "total": n_base + n_en}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
