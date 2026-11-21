#!/usr/bin/env python3
"""Qwen3.8-27B QLoRA 训练（A800，单卡，文本 causal LM）。

数据格式：JSONL，每行 {"text": ...} 或 {"messages": [{role, content}, ...]}。
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
try:
    import bitsandbytes as _bnb
    if not hasattr(_bnb, "supported_torch_devices"):
        _bnb.supported_torch_devices = {"cuda"}
except Exception:
    pass


class TextDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int):
        self.rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.rows.append(r)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if "messages" in r:
            text = self.tok.apply_chat_template(r["messages"], tokenize=False,
                                                add_generation_prompt=False)
        else:
            text = r.get("text") or ""
        enc = self.tok(text, truncation=True, max_length=self.max_len,
                       return_tensors=None)
        ids = enc["input_ids"]
        return {"input_ids": ids, "attention_mask": [1] * len(ids),
                "labels": ids.copy()}


def collate(batch, pad_id: int):
    max_len = max(len(x["input_ids"]) for x in batch)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for x in batch:
        pad = max_len - len(x["input_ids"])
        out["input_ids"].append(x["input_ids"] + [pad_id] * pad)
        out["attention_mask"].append(x["attention_mask"] + [0] * pad)
        out["labels"].append(x["labels"] + [-100] * pad)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    torch.manual_seed(cfg.get("seed", 42))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    load_4bit = cfg.get("load_in_4bit", True)
    t0 = time.perf_counter()
    if load_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_path"],
            quantization_config=bnb,
            device_map={"": 0},
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_path"],
            device_map={"": 0},
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=cfg.get("lora_r", 32),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    print(json.dumps({"model_load_s": round(time.perf_counter() - t0, 1)}), flush=True)

    ds = TextDataset(cfg["data_path"], tokenizer, cfg.get("max_seq_len", 2048))
    loader = DataLoader(ds, batch_size=cfg.get("batch_size", 1), shuffle=True,
                        collate_fn=lambda b: collate(b, pad_id), num_workers=0)

    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                              lr=cfg.get("lr", 1e-4), betas=(0.9, 0.95), weight_decay=0.0)
    accum = cfg.get("grad_accum", 8)
    max_steps = cfg.get("max_steps", 100)
    warmup = cfg.get("warmup_steps", 10)
    save_steps = cfg.get("save_steps", 50)
    log_steps = cfg.get("log_steps", 1)

    def lr_at(step):
        if step < warmup:
            return step / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, max_steps - warmup)))

    model.train()
    step = 0
    micro = 0
    tokens = 0
    t_start = time.perf_counter()
    log_path = out_dir / "train_log.jsonl"
    while step < max_steps:
        for batch in loader:
            batch = {k: v.cuda() for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / accum
            loss.backward()
            tokens += int(batch["attention_mask"].sum())
            micro += 1
            if micro % accum == 0:
                lr = cfg.get("lr", 1e-4) * lr_at(step)
                for g in optim.param_groups:
                    g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)
                step += 1
                if step % log_steps == 0:
                    rec = {"step": step, "loss": float(loss.item() * accum), "lr": lr,
                           "tokens": tokens,
                           "tokens_per_s": round(tokens / (time.perf_counter() - t_start), 1),
                           "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(json.dumps(rec), flush=True)
                if step % save_steps == 0 or step >= max_steps:
                    ck = out_dir / f"checkpoint-{step}"
                    model.save_pretrained(ck)
                    tokenizer.save_pretrained(ck)
                    print(json.dumps({"saved": str(ck)}), flush=True)
                if step >= max_steps:
                    break
    print(json.dumps({"done_steps": step, "tokens": tokens,
                      "elapsed_s": round(time.perf_counter() - t_start, 1),
                      "out": str(out_dir)}), flush=True)


if __name__ == "__main__":
    main()
