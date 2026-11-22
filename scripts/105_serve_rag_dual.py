#!/usr/bin/env python3
"""中英双索引混合检索服务（支持 495 万级 passage 低内存秒级启动与页上下文微秒定位）。

- 中文查询：中文库各取 top100，英文库各取 top60
- 英文查询：英文库 top100，中文库 top40
- RRF 融合 → bge-reranker-v2-m3 (bf16) → 按 (书,页) 去重
- 采用 line_offsets.npy 字节偏移随机读取 JSONL，省去 ~15GB Python dict 常驻内存，
  并通过邻近窗口聚合整页文本（无需全表 O(N) 扫描）。
POST /search {"query","topk","page_context"}
GET /health
"""
import argparse
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

STATE = {"lock": threading.Lock()}
MANIFEST = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
TITLE_FILES = [
    Path("/home/ai4e-hermes/ai4ellm/data/rag-new-20261115/books.jsonl"),
    Path("/home/ai4e-hermes/ai4ellm/data/rag-en-lib-20261116/books.jsonl"),
]

CJK = re.compile(r"[一-鿿]")
LATIN = re.compile(r"[a-z0-9_./%+\-]{2,}")


def tokenize(text):
    t = text.lower()
    latin = LATIN.findall(t)
    chars = CJK.findall(t)
    return latin + chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def build_or_load_offsets(jsonl_path: Path, off_path: Path) -> np.ndarray:
    if off_path.exists() and off_path.stat().st_mtime >= jsonl_path.stat().st_mtime:
        return np.load(off_path)
    offs = [0]
    pos = 0
    with open(jsonl_path, "rb") as f:
        for line in f:
            pos += len(line)
            offs.append(pos)
    arr = np.asarray(offs, dtype=np.int64)
    tmp = off_path.with_name(off_path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, off_path)
    return arr


def load_store(d, lang, enc, cross):
    import bm25s
    import faiss

    pdir = Path(d)
    jpath = pdir / "passages.jsonl"
    offsets = build_or_load_offsets(jpath, pdir / "line_offsets.npy")
    n_rows = len(offsets) - 1
    fh = open(jpath, "rb")
    index = faiss.read_index(str(pdir / "index.faiss"))
    bm25 = bm25s.BM25.load(str(pdir / "bm25"))
    print(json.dumps({"loaded": lang, "passages": n_rows, "faiss": int(index.ntotal)}), flush=True)
    return {
        "fh": fh,
        "offsets": offsets,
        "n_rows": n_rows,
        "index": index,
        "bm25": bm25,
        "lang": lang,
        "enc": enc,
        "cross": cross,
    }


def read_row(st: dict, idx: int) -> dict:
    fh = st["fh"]
    fh.seek(int(st["offsets"][idx]))
    return json.loads(fh.readline().decode("utf-8"))


def gather_page_context(st: dict, center_idx: int, book_id: str, page: str) -> str:
    n = st["n_rows"]
    lo = center_idx
    while lo > 0:
        r = read_row(st, lo - 1)
        if r["book_id"] == book_id and r["page"] == page:
            lo -= 1
        else:
            break
    hi = center_idx
    while hi + 1 < n:
        r = read_row(st, hi + 1)
        if r["book_id"] == book_id and r["page"] == page:
            hi += 1
        else:
            break
    parts = [read_row(st, i)["text"] for i in range(lo, hi + 1)]
    return "\n".join(parts)[:4000]


QPREFIX_ZH = ("Instruct: Given a Chinese energy-domain question, "
              "retrieve passages that answer it\nQuery: ")
QPREFIX_EN = ("Instruct: Given an energy-domain question, "
              "retrieve passages that answer it\nQuery: ")


def search(query, topk, page_context):
    zh = STATE["zh"]
    en = STATE["en"]
    qcjk = len(CJK.findall(query))
    qlatin = len(LATIN.findall(query.lower()))
    qpref = QPREFIX_ZH if qcjk >= 2 else QPREFIX_EN
    qv = np.asarray(
        zh["enc"].encode([qpref + query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False),
        dtype=np.float32,
    )
    qtok = [tokenize(query)]

    def store_rrf(st, k_dense: int, use_bm25: bool, quota: int):
        lists = []
        _, di = st["index"].search(qv, k_dense)
        lists.append([int(i) for i in di[0] if 0 <= int(i) < st["n_rows"]])
        if use_bm25 and qtok[0]:
            bi, _ = st["bm25"].retrieve(qtok, k=k_dense, show_progress=False)
            lists.append([int(i) for i in bi[0] if 0 <= int(i) < st["n_rows"]])
        sc = {}
        for lst in lists:
            for r, idx in enumerate(lst):
                sc[idx] = sc.get(idx, 0.0) + 1.0 / (60 + r + 1)
        top_idx = sorted(sc, key=sc.get, reverse=True)[:quota]
        return [(st, idx, read_row(st, idx)) for idx in top_idx]

    if qcjk >= 2:
        # 中文提问：中文库（Dense+BM25）保底 36 席 + 英文大库（Dense + 仅当含英文词时启用 BM25）保底 28 席
        zh_cands = store_rrf(zh, k_dense=120, use_bm25=True, quota=36)
        en_cands = store_rrf(en, k_dense=120, use_bm25=(qlatin >= 1), quota=28)
        merged_rows = zh_cands + en_cands
    else:
        # 英文提问：英文大库保底 44 席 + 中文库保底 20 席
        en_cands = store_rrf(en, k_dense=120, use_bm25=(qlatin >= 1), quota=44)
        zh_cands = store_rrf(zh, k_dense=80, use_bm25=(qcjk >= 1), quota=20)
        merged_rows = en_cands + zh_cands

    scores = STATE["cross"].predict(
        [(query, r["text"]) for _, _, r in merged_rows],
        batch_size=32,
        show_progress_bar=False,
    )
    ranked = [merged_rows[j] for j in np.argsort(-np.asarray(scores))]
    picked, seen = [], set()
    for st, idx, r in ranked:
        key = (r["book_id"], r["page"])
        if key in seen:
            continue
        seen.add(key)
        picked.append((st, idx, r))
        if len(picked) >= topk:
            break
    out = []
    for st, idx, r in picked:
        item = {
            "book_id": r["book_id"],
            "title": STATE["titles"].get(r["book_id"], r.get("title") or r["book_id"]),
            "page": r["page"],
            "text": r["text"],
            "lang": st["lang"],
            "source": r.get("source", "base"),
        }
        if page_context:
            item["page_text"] = gather_page_context(st, idx, r["book_id"], r["page"])
        out.append(item)
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", "/v1/models"):
            self._send(200, {
                "ok": True,
                "zh": STATE["zh"]["n_rows"],
                "en": STATE["en"]["n_rows"],
                "passages": STATE["zh"]["n_rows"] + STATE["en"]["n_rows"],
            })
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/search":
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        t0 = time.perf_counter()
        try:
            with STATE["lock"]:
                res = search(req.get("query", ""), int(req.get("topk", 5)),
                             bool(req.get("page_context", False)))
            self._send(200, {
                "query": req.get("query", ""),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                "results": res,
            })
        except Exception as e:
            self._send(500, {"error": repr(e)})

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18113)
    ap.add_argument("--zh", default="/home/ai4e-hermes/ai4ellm/data/rag-zh-20261116")
    ap.add_argument("--en", default="/home/ai4e-hermes/ai4ellm/data/rag-en-dedup-20261116")
    ap.add_argument("--embed-model", default="/data/models/llm/qwen3-embedding-0.6b")
    ap.add_argument("--rerank-model", default="/data/models/llm/bge-reranker-v2-m3")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    t0 = time.perf_counter()
    enc = SentenceTransformer(args.embed_model, device=args.device, model_kwargs={"torch_dtype": torch.bfloat16})
    enc.max_seq_length = 1024
    cross = CrossEncoder(args.rerank_model, device=args.device, model_kwargs={"torch_dtype": torch.bfloat16})
    titles = {}
    if MANIFEST.exists():
        for line in open(MANIFEST, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            titles[r.get("book_id")] = r.get("title") or ""
    for tf in TITLE_FILES:
        if tf.exists():
            for line in open(tf, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                titles[r.get("book_id")] = r.get("title") or r.get("new_name") or ""
    STATE["titles"] = titles
    STATE["enc"] = enc
    STATE["cross"] = cross
    STATE["zh"] = load_store(args.zh, "zh", enc, cross)
    STATE["en"] = load_store(args.en, "en", enc, cross)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(json.dumps({
        "listening": args.port,
        "startup_s": round(time.perf_counter() - t0, 1),
        "total_passages": STATE["zh"]["n_rows"] + STATE["en"]["n_rows"],
    }), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
