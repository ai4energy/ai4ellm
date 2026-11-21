#!/usr/bin/env python3
"""从 RAG passage 生成 QA 评测集（问题 + 参考答案 + gold passage）。"""
import argparse
import json
import random
import urllib.request
from pathlib import Path

SYSTEM = ("你是能源领域教材的出题老师。根据给定资料出一道具体的问答题，"
          "问题必须用到资料里的关键条件或数值，不要提书名、页码，也不要泛泛而问。")


def chat(port: int, model: str, messages, max_tokens=512):
    key_path = Path.home() / ".config" / "vllm.key"
    key = key_path.read_text().strip() if key_path.exists() else "not-needed"
    body = json.dumps({"model": model, "temperature": 0.2, "max_tokens": max_tokens,
                       "messages": messages}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body, headers={
                                     "Content-Type": "application/json",
                                     "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def parse_qa(text: str):
    """兼容两种输出：两行“问题/答案”，或 JSON。"""
    q = a = ""
    for line in (text or "").splitlines():
        s = line.strip().lstrip("*-# ").strip()
        if s.startswith("问题：") or s.startswith("问题:"):
            q = s.split("：", 1)[-1].split(":", 1)[-1].strip()
        elif s.startswith("答案：") or s.startswith("答案:"):
            a = s.split("：", 1)[-1].split(":", 1)[-1].strip()
    if q:
        return {"question": q, "answer": a}
    i, j = text.find("{"), text.rfind("}")
    if i >= 0 and j > i:
        try:
            d = json.loads(text[i:j + 1])
            return {"question": (d.get("question") or "").strip(),
                    "answer": (d.get("answer") or "").strip()}
        except Exception:
            pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/home/ai4e-hermes/ai4ellm/data/rag-scale")
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/data/rag-qa")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--port", type=int, default=18110)
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--seed", type=int, default=20261113)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in open(Path(args.dir) / "passages.jsonl", encoding="utf-8")]
    by_book = {}
    for i, r in enumerate(rows):
        by_book.setdefault(r["book_id"], []).append(i)
    rng = random.Random(args.seed)
    books = list(by_book)
    rng.shuffle(books)
    picks = []
    for b in books:
        if len(picks) >= args.n:
            break
        picks.append(rng.choice(by_book[b]))
    print(f"sampled {len(picks)} passages from {len(set(rows[i]['book_id'] for i in picks))} books",
          flush=True)

    qa = []
    for k, i in enumerate(picks, 1):
        r = rows[i]
        prompt = (f"资料：\n{r['text']}\n\n"
                  "请严格输出两行，不要 JSON、不要解释：\n"
                  "问题：<具体问题>\n答案：<只依据资料的简短答案>")
        try:
            text = chat(args.port, args.model,
                        [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}])
            d = parse_qa(text) or {}
        except Exception as e:
            d = {}
        q = (d.get("question") or "").strip()
        a = (d.get("answer") or "").strip()
        if len(q) < 8:
            continue
        qa.append({"q": q, "a": a, "gold_idx": i,
                   "book_id": r["book_id"], "page": r["page"],
                   "passage": r["text"]})
        print(f"[{k}/{len(picks)}] {q[:50]}", flush=True)
    with (out / "qa.jsonl").open("w", encoding="utf-8") as f:
        for r in qa:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"questions": len(qa)}), flush=True)


if __name__ == "__main__":
    main()
