#!/usr/bin/env python3
"""把 QA 题面改写成“学生口吻”，降低与原文的词面重叠，得到更真实的检索评测。"""
import argparse
import json
import re
import urllib.request
from pathlib import Path

SYSTEM = ("你是能源专业的学生。请用你自己的话提问，不要照抄资料里的句子或连续短语。")
CJK = re.compile(r"[一-鿿]")


def bigrams(s: str):
    ch = CJK.findall(s)
    return set(ch[i] + ch[i + 1] for i in range(len(ch) - 1))


def overlap(q: str, p: str) -> float:
    a, b = bigrams(q), bigrams(p)
    return len(a & b) / max(1, len(a))


def chat(port: int, model: str, messages, max_tokens=256):
    key_path = Path.home() / ".config" / "vllm.key"
    key = key_path.read_text().strip() if key_path.exists() else "not-needed"
    body = json.dumps({"model": model, "temperature": 0.7, "max_tokens": max_tokens,
                       "messages": messages}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body, headers={
                                     "Content-Type": "application/json",
                                     "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def parse_q(text: str) -> str:
    for line in (text or "").splitlines():
        s = line.strip().lstrip("*-# ").strip()
        if s.startswith("问题：") or s.startswith("问题:"):
            return s.split("：", 1)[-1].split(":", 1)[-1].strip()
    return (text or "").strip().splitlines()[-1].strip() if text.strip() else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="/home/ai4e-hermes/ai4ellm/data/rag-qa-scale/qa.jsonl")
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/data/rag-qa-paraphrase/qa.jsonl")
    ap.add_argument("--max-overlap", type=float, default=0.35)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--port", type=int, default=18110)
    ap.add_argument("--model", default="qwen3.8-27b")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    src = [json.loads(l) for l in open(args.qa, encoding="utf-8")]
    kept = []
    for k, r in enumerate(src, 1):
        best_q, best_ov = "", 1.0
        for _ in range(args.tries):
            prompt = (f"资料：\n{r['passage']}\n\n"
                      "请用学生的口吻提一个具体问题。要求：\n"
                      "1) 不要照抄资料里的句子或连续 4 个字以上的短语；\n"
                      "2) 可以用同义说法或解释性描述；\n"
                      "3) 问题必须能靠这段资料回答。\n"
                      "只输出一行：问题：<你的问题>")
            try:
                q = parse_q(chat(args.port, args.model,
                                 [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": prompt}]))
            except Exception:
                continue
            ov = overlap(q, r["passage"])
            if q and ov < best_ov:
                best_q, best_ov = q, ov
            if ov <= args.max_overlap:
                break
        if not best_q or best_ov > 0.55:
            continue
        kept.append({**r, "q": best_q, "overlap": round(best_ov, 3)})
        print(f"[{k}/{len(src)}] ov={best_ov:.2f} {best_q[:50]}", flush=True)
    with out.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"kept": len(kept), "of": len(src)}), flush=True)


if __name__ == "__main__":
    main()
