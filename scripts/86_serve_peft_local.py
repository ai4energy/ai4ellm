#!/usr/bin/env python3
"""本地单卡部署：Qwen3.8-27B bf16 以 NF4 4-bit 加载 + SFT LoRA adapter。

提供最小 OpenAI 兼容 /v1/chat/completions（temperature=0 贪心）。
用法：
  CUDA_VISIBLE_DEVICES=1 .venv-rag/bin/python scripts/86_serve_peft_local.py \
      --port 18111 --adapter /data/models/llm/qwen38-sft-v4-lora/checkpoint-230
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "/data/models/llm/Qwen3.8-27B-bf16"
LOCK = threading.Lock()
STATE = {}


def load(args):
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0},
        trust_remote_code=True, low_cpu_mem_usage=True)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    STATE.update(tok=tok, model=model)
    print(json.dumps({"loaded": True, "load_s": round(time.perf_counter() - t0, 1),
                      "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}),
          flush=True)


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
        if self.path.rstrip("/") == "/v1/models":
            self._send(200, {"object": "list", "data": [
                {"id": "qwen3.8-27b-sft-local", "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        tok, model = STATE["tok"], STATE["model"]
        messages = req.get("messages") or []
        max_new = int(req.get("max_tokens") or 2048)
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=False)
        ids = tok(text, return_tensors="pt").to("cuda")
        t0 = time.perf_counter()
        with LOCK, torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 eos_token_id=tok.eos_token_id,
                                 pad_token_id=tok.pad_token_id)
        out = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ptok = int(ids["input_ids"].shape[1])
        ctok = int(gen.shape[1] - ptok)
        self._send(200, {
            "id": "chatcmpl-local", "object": "chat.completion",
            "created": int(time.time()), "model": req.get("model", "local"),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": out}}],
            "usage": {"prompt_tokens": ptok, "completion_tokens": ctok,
                      "total_tokens": ptok + ctok},
            "elapsed_s": round(time.perf_counter() - t0, 2),
        })

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18111)
    ap.add_argument("--adapter", default="/data/models/llm/qwen38-cpt-sft-v5-r64/checkpoint-276")
    args = ap.parse_args()
    load(args)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(json.dumps({"listening": args.port}), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
