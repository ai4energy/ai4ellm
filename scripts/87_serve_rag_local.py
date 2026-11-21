#!/usr/bin/env python3
"""本地 RAG 检索服务：dense(Qwen3-Embedding)+BM25 → RRF → rerank → 按页去重。

POST /search {"query": "...", "topk": 5, "page_context": false}
GET  /health
"""
import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

STATE = {"lock": threading.Lock()}
DEFAULT_DIR = "/home/ai4e-hermes/ai4ellm/data/rag-cn-all-qwen06"
MANIFEST = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
QPREFIX = ("Instruct: Given a Chinese energy-domain question, "
           "retrieve passages that answer it\nQuery: ")
RERANK_INSTRUCT = "Given a Chinese energy-domain question, retrieve passages that answer it"
QWEN_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on "
               "the Query and the Instruct provided. Note that the answer can only be \"yes\" or "
               "\"no\".<|im_end|>\n<|im_start|>user\n")
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"


def tokenize(text):
    t = text.lower()
    latin = re.findall(r"[a-z0-9_./%+\-]{2,}", t)
    chars = re.findall(r"[一-鿿]", t)
    return latin + chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def rrf(lists, k=60):
    s = {}
    for lst in lists:
        for rank, idx in enumerate(lst):
            s[int(idx)] = s.get(int(idx), 0.0) + 1.0 / (k + rank + 1)
    return sorted(s, key=s.get, reverse=True)


def load(args):
    import bm25s
    import faiss
    from sentence_transformers import CrossEncoder, SentenceTransformer

    d = Path(args.dir)
    rows = [json.loads(l) for l in open(d / "passages.jsonl", encoding="utf-8")]
    index = faiss.read_index(str(d / "index.faiss"))
    bm25 = bm25s.BM25.load(str(d / "bm25"))
    enc = SentenceTransformer(args.embed_model, device="cuda:0")
    if args.rerank_type == "qwen":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        qtok = AutoTokenizer.from_pretrained(args.rerank_model, padding_side="left")
        qtok.truncation_side = "left"
        qmodel = AutoModelForCausalLM.from_pretrained(
            args.rerank_model, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
        cross = (qtok, qmodel)
    else:
        cross = CrossEncoder(args.rerank_model, device="cuda:0")
    titles = {}
    for line in open(MANIFEST, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        titles[r.get("book_id")] = r.get("title") or ""
    extra = Path(args.extra_books)
    if extra.exists():
        for line in open(extra, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            titles[r.get("book_id")] = r.get("title") or r.get("new_name") or ""
    STATE.update(rows=rows, index=index, bm25=bm25, enc=enc, cross=cross, titles=titles)
    print(json.dumps({"loaded": True, "passages": len(rows)}), flush=True)


def rerank_scores(query, docs):
    cross = STATE["cross"]
    if isinstance(cross, tuple):
        import torch
        qtok, qmodel = cross
        if "yes_id" not in STATE:
            STATE["yes_id"] = qtok.convert_tokens_to_ids("yes")
            STATE["no_id"] = qtok.convert_tokens_to_ids("no")
        texts = [QWEN_PREFIX + f"<Instruct>: {RERANK_INSTRUCT}\n<Query>: {query}\n"
                 f"<Document>: {d}" + QWEN_SUFFIX for d in docs]
        out = []
        for i in range(0, len(texts), 16):
            encd = qtok(texts[i:i + 16], padding=True, truncation=True, max_length=1024,
                        return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = qmodel(**encd, logits_to_keep=1).logits[:, -1, :]
            out.append((logits[:, STATE["yes_id"]] - logits[:, STATE["no_id"]])
                       .float().cpu().numpy())
        return np.concatenate(out)
    return np.asarray(cross.predict([(query, d) for d in docs],
                                    batch_size=32, show_progress_bar=False))


def search(query, topk, page_context):
    rows, index, bm25 = STATE["rows"], STATE["index"], STATE["bm25"]
    enc, cross, titles = STATE["enc"], STATE["cross"], STATE["titles"]
    qv = np.asarray(enc.encode([QPREFIX + query], normalize_embeddings=True,
                               convert_to_numpy=True), dtype=np.float32)
    _, di = index.search(qv, 100)
    dense = [int(i) for i in di[0]]
    bi, _ = bm25.retrieve([tokenize(query)], k=100, show_progress=False)
    bm = [int(i) for i in bi[0]]
    cand = rrf([dense, bm])[:50]
    scores = cross.predict([(query, rows[i]["text"]) for i in cand],
                           batch_size=32, show_progress_bar=False)
    ranked = [cand[j] for j in np.argsort(-np.asarray(scores))]
    picked, seen = [], set()
    for i in ranked:
        r = rows[i]
        key = (r["book_id"], r["page"])
        if key in seen:
            continue
        seen.add(key)
        picked.append(r)
        if len(picked) >= topk:
            break
    out = []
    for r in picked:
        item = {"book_id": r["book_id"], "title": titles.get(r["book_id"], r["book_id"]),
                "page": r["page"], "text": r["text"]}
        if page_context:
            page_text = [x["text"] for x in rows
                         if x["book_id"] == r["book_id"] and x["page"] == r["page"]]
            item["page_text"] = "\n".join(page_text)[:4000]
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
            self._send(200, {"ok": True, "passages": len(STATE.get("rows", []))})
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
    ap.add_argument("--port", type=int, default=18113)
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--embed-model", default="/data/models/llm/qwen3-embedding-0.6b")
    ap.add_argument("--rerank-model", default="/data/models/llm/bge-reranker-v2-m3")
    ap.add_argument("--rerank-type", default="bge", choices=["bge", "qwen"])
    ap.add_argument("--extra-books", default="/home/ai4e-hermes/ai4ellm/data/"
                    "rag-new-20261115/books.jsonl")
    args = ap.parse_args()
    load(args)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(json.dumps({"listening": args.port}), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
