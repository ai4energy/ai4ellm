#!/usr/bin/env python3
"""中英双索引 RAG 服务（暂不部署）。

- 中文查询：中文库各取 top100，英文库各取 top60
- 英文查询：英文库 top100，中文库 top40
- RRF 融合 → bge rerank → 按 (书,页) 去重
POST /search {"query","topk","page_context"}
GET /health
"""
import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

STATE = {"lock": threading.Lock()}
MANIFEST = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
TITLE_FILES = [
    Path("/home/ai4e-hermes/ai4ellm/data/rag-new-20261115/books.jsonl"),
    Path("/home/ai4e-hermes/ai4ellm/data/rag-en-lib-20261116/books.jsonl"),
]


def tokenize(text):
    t = text.lower()
    latin = re.findall(r"[a-z0-9_./%+\-]{2,}", t)
    chars = re.findall(r"[一-鿿]", t)
    return latin + chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def rrf(lists, k=60):
    s = {}
    for lst in lists:
        for r, i in enumerate(lst):
            s[int(i)] = s.get(int(i), 0.0) + 1.0 / (k + r + 1)
    return sorted(s, key=s.get, reverse=True)


def load_store(d, lang, enc, cross):
    import bm25s
    import faiss
    rows = [json.loads(l) for l in open(Path(d) / "passages.jsonl", encoding="utf-8")]
    index = faiss.read_index(str(Path(d) / "index.faiss"))
    bm25 = bm25s.BM25.load(str(Path(d) / "bm25"))
    print(json.dumps({"loaded": lang, "passages": len(rows)}), flush=True)
    return {"rows": rows, "index": index, "bm25": bm25, "lang": lang, "enc": enc,
            "cross": cross}


def search(query, topk, page_context):
    zh = STATE["zh"]
    en = STATE["en"]
    qcjk = sum(1 for c in query if "一" <= c <= "鿿")
    primary, secondary = (zh, en) if qcjk >= 2 else (en, zh)
    qv = np.asarray(primary["enc"].encode([query], normalize_embeddings=True,
                                          convert_to_numpy=True), dtype=np.float32)
    cands = []
    for st, k in ((primary, 100), (secondary, 60 if qcjk >= 2 else 40)):
        _, di = st["index"].search(qv, k)
        bi, _ = st["bm25"].retrieve([tokenize(query)], k=k, show_progress=False)
        cands.append([(st, int(i)) for i in di[0]])
        cands.append([(st, int(i)) for i in bi[0]])
    # RRF over global (store, index) keys
    score = {}
    for lst in cands:
        for r, key in enumerate(lst):
            score[key] = score.get(key, 0.0) + 1.0 / (60 + r + 1)
    merged = sorted(score, key=score.get, reverse=True)[:50]
    scores = STATE["cross"].predict([(query, st["rows"][i]["text"]) for st, i in merged],
                                    batch_size=32, show_progress_bar=False)
    ranked = [merged[j] for j in np.argsort(-np.asarray(scores))]
    picked, seen = [], set()
    for st, i in ranked:
        r = st["rows"][i]
        key = (r["book_id"], r["page"])
        if key in seen:
            continue
        seen.add(key)
        picked.append((st, r))
        if len(picked) >= topk:
            break
    out = []
    for st, r in picked:
        item = {"book_id": r["book_id"], "title": STATE["titles"].get(
            r["book_id"], r.get("title") or r["book_id"]),
            "page": r["page"], "text": r["text"], "lang": st["lang"],
            "source": r.get("source", "base")}
        if page_context:
            item["page_text"] = "\n".join(
                x["text"] for x in st["rows"]
                if x["book_id"] == r["book_id"] and x["page"] == r["page"])[:4000]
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
            self._send(200, {"ok": True, "zh": len(STATE["zh"]["rows"]),
                             "en": len(STATE["en"]["rows"]),
                             "passages": len(STATE["zh"]["rows"]) + len(STATE["en"]["rows"])})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/search":
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        try:
            with STATE["lock"]:
                res = search(req.get("query", ""), int(req.get("topk", 5)),
                             bool(req.get("page_context", False)))
            self._send(200, {"query": req.get("query", ""), "results": res})
        except Exception as e:
            self._send(500, {"error": repr(e)})

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18114)
    ap.add_argument("--zh", default="/home/ai4e-hermes/ai4ellm/data/rag-zh-20261116")
    ap.add_argument("--en", default="/home/ai4e-hermes/ai4ellm/data/rag-en-dedup-20261116")
    ap.add_argument("--embed-model", default="/data/models/llm/qwen3-embedding-0.6b")
    ap.add_argument("--rerank-model", default="/data/models/llm/bge-reranker-v2-m3")
    args = ap.parse_args()
    from sentence_transformers import CrossEncoder, SentenceTransformer
    enc = SentenceTransformer(args.embed_model, device="cuda:0")
    cross = CrossEncoder(args.rerank_model, device="cuda:0")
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
    STATE["zh"] = load_store(args.zh, "zh", enc, cross)
    STATE["en"] = load_store(args.en, "en", enc, cross)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(json.dumps({"listening": args.port}), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
