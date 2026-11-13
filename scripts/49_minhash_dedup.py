#!/usr/bin/env python3
"""chunk 级 MinHash + LSH 近重复检测。

默认只报告重复对；--write-filtered 时另写去掉重复后的语料。
pilot: --limit N --stride K 取混合样本。
"""
import argparse
import json
import multiprocessing as mp
import re
import time
from pathlib import Path

import numpy as np
from datasketch import MinHash, MinHashLSH


def shingles(text: str, n: int = 5) -> list[bytes]:
    s = re.sub(r"\s+", "", text.lower())
    return [s[i:i + n].encode("utf-8", "ignore") for i in range(max(0, len(s) - n + 1))]


def compute_batch(batch):
    out = []
    for i, text in batch:
        m = MinHash(num_perm=PERMS)
        sh = shingles(text)
        if sh:
            m.update_batch(sh)
        out.append((i, m.hashvalues.copy()))
    return out


PERMS = 64


def main() -> None:
    global PERMS
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/home/ai4e-hermes/corpus/merged-20261105/pretrain.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--num-perm", type=int, default=64)
    ap.add_argument("--write-filtered", action="store_true")
    ap.add_argument("--out-dir", default="/home/ai4e-hermes/corpus/merged-20261105/manifests")
    args = ap.parse_args()
    PERMS = args.num_perm
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lsh = MinHashLSH(threshold=args.threshold, num_perm=args.num_perm)
    sigs: dict[int, np.ndarray] = {}
    dup_ids: set[int] = set()
    dup_of: dict[int, int] = {}
    pairs = []
    BATCH = 1000

    def batches():
        buf = []
        i = 0
        selected = 0
        with open(args.input, encoding="utf-8") as f:
            for line in f:
                if args.limit and selected >= args.limit:
                    break
                if i % args.stride != 0:
                    i += 1
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    i += 1
                    continue
                buf.append((i, rec.get("text") or ""))
                if len(buf) >= BATCH:
                    yield buf
                    buf = []
                i += 1
        if buf:
            yield buf

    t0 = time.perf_counter()
    processed = 0
    with mp.Pool(args.workers) as pool:
        for result in pool.imap(compute_batch, batches(), chunksize=1):
            for i, arr in result:
                processed += 1
                m = MinHash(num_perm=args.num_perm)
                m.hashvalues = arr
                hit = None
                for key in lsh.query(m):
                    j = int(key)
                    score = float(np.mean(sigs[j] == arr))
                    if score >= args.threshold:
                        hit = (j, score)
                        break
                if hit:
                    dup_ids.add(i)
                    dup_of[i] = hit[0]
                    if len(pairs) < 200000:
                        pairs.append((i, hit[0], round(hit[1], 4)))
                else:
                    lsh.insert(str(i), m)
                    sigs[i] = arr
            if processed % 100000 < BATCH:
                print(json.dumps({"processed": processed, "unique": len(sigs),
                                  "dups": len(dup_ids),
                                  "elapsed_s": round(time.perf_counter() - t0, 1)}), flush=True)

    stats = {
        "input": args.input, "limit": args.limit, "stride": args.stride,
        "processed": processed, "unique": len(sigs), "duplicates": len(dup_ids),
        "threshold": args.threshold, "num_perm": args.num_perm,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "minhash-stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    with (out_dir / "minhash-dups.jsonl").open("w", encoding="utf-8") as f:
        for i, j, s in pairs:
            f.write(json.dumps({"id": i, "duplicate_of": j, "score": s},
                               ensure_ascii=False) + "\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    if args.write_filtered:
        out = out_dir.parent / "pretrain.minhash-dedup.jsonl"
        kept = 0
        with open(args.input, encoding="utf-8") as fin, out.open("w", encoding="utf-8") as fout:
            for i, line in enumerate(fin):
                if i in dup_ids:
                    continue
                fout.write(line)
                kept += 1
        print(json.dumps({"filtered_out": str(out), "kept": kept}, ensure_ascii=False))


if __name__ == "__main__":
    main()
