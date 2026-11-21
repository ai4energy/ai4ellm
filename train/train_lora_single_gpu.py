#!/usr/bin/env python3
"""Qwen3.8-27B 单卡 LoRA / QLoRA SFT & CPT 训练器（CUDA 80GB/96GB bf16 或 <72GB NF4 自适应）。

核心设计：
1. 显存自适应：
   - 显存 >= 72 GiB（如 80GB / 96GB 数据中心 GPU）默认纯 bf16 LoRA，无量化精度损失；
   - 显存 < 72 GiB（如 24GB / 32GB / 40GB GPU）自动切换 NF4 4-bit QLoRA（双重量化 + bf16 计算）。
2. 分块交叉熵（causal_lm_loss_chunked）：
   - Qwen3.8 词表 248,320，不物化完整 [B*T, 248320] fp32 logits，显存峰值降低 ~2-6 GiB。
3. Assistant-only Loss Masking：
   - SFT 模式下只对最后一条 assistant 回复计 loss（兼容 enable_thinking=True/False 两种模板）；
   - CPT 模式下（mask_prompt=False 或纯 text 字段）对全序列计因果 LM loss；
   - 长序列截断优先保留完整 assistant 回复 + system 头 + user 尾部。
4. 长度分桶采样（Length-grouped mega-batch）：
   - 在保持全局随机性的同时减少同 batch 内 padding 浪费，显著提升单卡吞吐。
5. 两阶段接力与断点续训：
   - 支持 init_adapter 从已有 CPT LoRA 权重初始化并继续 SFT（重置步数与学习率日程）；
   - 每次保存 checkpoint 时同步保存 trainer_state.pt（含 step / optimizer），支持 resume_from 断点续训。
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

try:
    import bitsandbytes as _bnb
    if not hasattr(_bnb, "supported_torch_devices"):
        _bnb.supported_torch_devices = {"cuda"}
except Exception:
    pass


def chunk_ce(lm_head, hidden, labels):
    logits = lm_head(hidden)
    return F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        reduction="sum",
        ignore_index=-100,
    )


def causal_lm_loss_chunked(model, input_ids, attention_mask=None, labels=None, chunk_size: int = 256):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = base.model if hasattr(base, "model") else base
    text_model = getattr(inner, "language_model", inner)
    lm_head = getattr(base, "lm_head", None) or getattr(inner, "lm_head")
    out = text_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state
    if labels is None:
        labels = input_ids
    sh = hidden[:, :-1, :]
    sl = labels[:, 1:]
    n_tokens = (sl != -100).sum().clamp(min=1)
    total = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for start in range(0, sh.size(1), chunk_size):
        h = sh[:, start:start + chunk_size, :]
        y = sl[:, start:start + chunk_size]
        if torch.is_grad_enabled():
            total = total + checkpoint(chunk_ce, lm_head, h, y, use_reentrant=False)
        else:
            total = total + chunk_ce(lm_head, h, y)
    return total / n_tokens


class TextDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int, mask_prompt: bool = True,
                 enable_thinking: bool = False):
        self.tok = tokenizer
        self.max_len = max_len
        self.mask_prompt = mask_prompt
        self.enable_thinking = enable_thinking
        self.n_masked = 0
        self.n_unmasked = 0
        self.items = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ids, labels = self._encode_row(r)
                if len(ids) >= 4 and any(x != -100 for x in labels[1:]):
                    self.items.append((ids, labels))

    def _encode_messages(self, msgs):
        tpl_kw = {"enable_thinking": self.enable_thinking}
        try:
            full = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, **tpl_kw)
        except TypeError:
            full = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False)
        ids = self.tok(full, truncation=False, return_tensors=None)["input_ids"]
        if not (self.mask_prompt and msgs and msgs[-1].get("role") == "assistant"):
            ids = ids[:self.max_len]
            self.n_unmasked += 1
            return ids, ids.copy()
        try:
            prefix = self.tok.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True, **tpl_kw)
        except TypeError:
            prefix = self.tok.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True)
        pids = self.tok(prefix, truncation=False, return_tensors=None)["input_ids"]
        k = 0
        m = min(len(pids), len(ids))
        while k < m and pids[k] == ids[k]:
            k += 1
        if k == 0:
            ids = ids[:self.max_len]
            self.n_unmasked += 1
            return ids, ids.copy()
        ans_ids = ids[k:]
        if len(ans_ids) >= self.max_len:
            ans_ids = ans_ids[:self.max_len]
            prefix_kept = []
        else:
            keep = self.max_len - len(ans_ids)
            if len(pids) <= keep:
                prefix_kept = pids
            elif keep <= 64:
                prefix_kept = pids[:keep]
            else:
                prefix_kept = pids[:64] + pids[-(keep - 64):]
        out_ids = prefix_kept + ans_ids
        labels = [-100] * len(prefix_kept) + ans_ids
        self.n_masked += 1
        return out_ids, labels

    def _encode_row(self, r):
        if "messages" in r:
            return self._encode_messages(r["messages"])
        ids = self.tok(
            r.get("text") or "", truncation=True, max_length=self.max_len, return_tensors=None
        )["input_ids"]
        self.n_unmasked += 1
        return ids, ids.copy()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


class LengthGroupedSampler(Sampler):
    """按 mega-batch 分块对长度排序后再打乱小 batch 顺序，兼顾随机性与低 padding。"""

    def __init__(self, lengths, batch_size: int, mega_mult: int = 50, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.mega = max(batch_size * mega_mult, batch_size * 4)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches = []
        for s in range(0, len(indices), self.mega):
            chunk = indices[s:s + self.mega]
            chunk.sort(key=lambda i: self.lengths[i], reverse=True)
            chunk_batches = [
                chunk[j:j + self.batch_size]
                for j in range(0, len(chunk), self.batch_size)
            ]
            rng.shuffle(chunk_batches)
            batches.extend(chunk_batches)
        for b in batches:
            yield from b

    def __len__(self):
        return len(self.lengths)


def collate(batch, pad_id: int):
    n = max(len(x["input_ids"]) for x in batch)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for x in batch:
        pad = n - len(x["input_ids"])
        out["input_ids"].append(x["input_ids"] + [pad_id] * pad)
        out["attention_mask"].append(x["attention_mask"] + [0] * pad)
        out["labels"].append(x["labels"] + [-100] * pad)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


@torch.no_grad()
def eval_loss(model, ds, pad_id, device, batch_size=2, chunk_size=256):
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=lambda b: collate(b, pad_id))
    tot_loss = 0.0
    tot_tok = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = causal_lm_loss_chunked(model, chunk_size=chunk_size, **batch)
        n = int((batch["labels"][:, 1:] != -100).sum())
        tot_loss += float(loss) * n
        tot_tok += n
    model.train()
    return tot_loss / max(1, tot_tok), tot_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(cfg.get("seed", 42))

    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    fla_ok = False
    try:
        import fla  # noqa: F401
        fla_ok = True
    except Exception:
        pass

    load_4bit_cfg = cfg.get("load_in_4bit", "auto")
    use_4bit = (vram_gib < 72.0) if load_4bit_cfg == "auto" else bool(load_4bit_cfg)

    print(json.dumps({
        "device": props.name,
        "vram_gib": round(vram_gib, 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "fla_installed": fla_ok,
        "use_4bit": use_4bit,
        "config": cfg,
    }, ensure_ascii=False), flush=True)

    t_tok = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    max_seq_len = cfg.get("max_seq_len", 2048)
    mask_prompt = cfg.get("mask_prompt", True)
    enable_thinking = cfg.get("enable_thinking", False)
    ds = TextDataset(cfg["data_path"], tokenizer, max_seq_len,
                     mask_prompt=mask_prompt, enable_thinking=enable_thinking)
    val_ds = None
    if cfg.get("val_path") and Path(cfg["val_path"]).exists():
        val_ds = TextDataset(cfg["val_path"], tokenizer, max_seq_len,
                             mask_prompt=mask_prompt, enable_thinking=enable_thinking)
    print(json.dumps({
        "tokenized_s": round(time.perf_counter() - t_tok, 1),
        "train_samples": len(ds),
        "val_samples": len(val_ds) if val_ds else 0,
        "avg_train_toks": round(sum(len(x[0]) for x in ds.items) / max(1, len(ds)), 1),
        "masked_stats": {"masked": ds.n_masked, "unmasked": ds.n_unmasked},
    }), flush=True)

    t0 = time.perf_counter()
    if use_4bit:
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
            low_cpu_mem_usage=True,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_path"],
            device_map={"": 0},
            dtype=torch.bfloat16,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    print(json.dumps({
        "model_load_s": round(time.perf_counter() - t0, 1),
        "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }), flush=True)

    model = get_peft_model(model, LoraConfig(
        r=cfg.get("lora_r", 32),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    batch_size = cfg.get("batch_size", 2)
    accum = cfg.get("grad_accum", 16)
    epochs = cfg.get("epochs", 0.0)
    if epochs and epochs > 0:
        steps_per_epoch = max(1, math.ceil(len(ds) / (batch_size * accum)))
        max_steps = max(1, int(round(steps_per_epoch * epochs)))
    else:
        max_steps = cfg.get("max_steps", 200)
    warmup = cfg.get("warmup_steps", max(5, int(max_steps * 0.05)))
    save_steps = cfg.get("save_steps", max(50, max_steps // 4))
    eval_steps = cfg.get("eval_steps", save_steps)
    log_steps = cfg.get("log_steps", 5)
    loss_chunk = cfg.get("loss_chunk", 256)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(
        trainable_params,
        lr=cfg.get("lr", 5e-5),
        betas=(0.9, 0.95),
        weight_decay=cfg.get("weight_decay", 0.01),
        fused=True,
    )

    step = 0
    if cfg.get("init_adapter"):
        init_dir = Path(cfg["init_adapter"])
        if init_dir.exists():
            model.load_adapter(str(init_dir), adapter_name="default", is_trainable=True)
            print(json.dumps({"initialized_from_adapter": str(init_dir)}), flush=True)
        else:
            raise FileNotFoundError(f"init_adapter not found: {init_dir}")
    elif cfg.get("resume_from"):
        ck_dir = Path(cfg["resume_from"])
        if ck_dir.exists():
            model.load_adapter(str(ck_dir), adapter_name="default", is_trainable=True)
            st_file = ck_dir / "trainer_state.pt"
            if st_file.exists():
                st = torch.load(st_file, map_location="cpu")
                step = int(st.get("step", 0))
                if "optim" in st:
                    optim.load_state_dict(st["optim"])
            print(json.dumps({"resumed_from": str(ck_dir), "step": step}), flush=True)

    sampler = LengthGroupedSampler(
        [len(x[0]) for x in ds.items], batch_size=batch_size, seed=cfg.get("seed", 42)
    )
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler,
                        collate_fn=lambda b: collate(b, pad_id), num_workers=2, pin_memory=True)

    def lr_at(s):
        if s < warmup:
            return (s + 1) / max(1, warmup)
        prog = min(1.0, (s - warmup) / max(1, max_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    print(json.dumps({
        "plan": {
            "batch_size": batch_size,
            "grad_accum": accum,
            "effective_batch": batch_size * accum,
            "max_steps": max_steps,
            "warmup_steps": warmup,
            "save_steps": save_steps,
            "eval_steps": eval_steps,
        }
    }), flush=True)

    if val_ds is not None and step == 0 and cfg.get("eval_init", True):
        vl, vt = eval_loss(model, val_ds, pad_id, device, batch_size=batch_size, chunk_size=loss_chunk)
        rec0 = {"eval_step": 0, "val_loss": round(vl, 4), "val_tokens": vt}
        print(json.dumps(rec0), flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec0) + "\n")

    model.train()
    micro = 0
    tokens = 0
    win_tokens = 0
    running_loss = 0.0
    t_start = time.perf_counter()
    t_win = t_start
    epoch_idx = 0

    while step < max_steps:
        sampler.set_epoch(epoch_idx)
        epoch_idx += 1
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = causal_lm_loss_chunked(model, chunk_size=loss_chunk, **batch) / accum
            if not torch.isfinite(loss):
                print(json.dumps({"skip_nonfinite": True, "step": step, "micro": micro}), flush=True)
                micro = 0
                running_loss = 0.0
                optim.zero_grad(set_to_none=True)
                continue
            loss.backward()
            running_loss += float(loss.item())
            nt = int(batch["attention_mask"].sum())
            tokens += nt
            win_tokens += nt
            micro += 1
            if micro % accum == 0:
                lr = cfg.get("lr", 5e-5) * lr_at(step)
                for g in optim.param_groups:
                    g["lr"] = lr
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
                optim.step()
                optim.zero_grad(set_to_none=True)
                step += 1
                step_loss = running_loss
                running_loss = 0.0

                if step % log_steps == 0 or step == 1:
                    now = time.perf_counter()
                    el = now - t_start
                    win_el = max(1e-6, now - t_win)
                    rec = {
                        "step": step,
                        "max_steps": max_steps,
                        "loss": round(step_loss, 4),
                        "grad_norm": round(grad_norm, 3),
                        "lr": round(lr, 7),
                        "tokens": tokens,
                        "tok_s_recent": round(win_tokens / win_el, 1),
                        "tok_s_avg": round(tokens / max(1e-6, el), 1),
                        "eta_min": round(((max_steps - step) * (el / max(1, step))) / 60.0, 1),
                        "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    }
                    win_tokens = 0
                    t_win = now
                    print(json.dumps(rec), flush=True)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")

                if val_ds is not None and eval_steps and step % eval_steps == 0:
                    vl, vt = eval_loss(model, val_ds, pad_id, device, batch_size=batch_size, chunk_size=loss_chunk)
                    ev = {"eval_step": step, "val_loss": round(vl, 4), "val_tokens": vt}
                    print(json.dumps(ev), flush=True)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(ev) + "\n")

                if step % save_steps == 0 or step >= max_steps:
                    ck = out_dir / f"checkpoint-{step}"
                    model.save_pretrained(ck)
                    tokenizer.save_pretrained(ck)
                    if step < max_steps:
                        torch.save({"step": step, "optim": optim.state_dict()}, ck / "trainer_state.pt")
                    print(json.dumps({"saved": str(ck)}), flush=True)

                if step >= max_steps:
                    break

    if val_ds is not None and (not eval_steps or step % eval_steps != 0):
        vl, vt = eval_loss(model, val_ds, pad_id, device, batch_size=batch_size, chunk_size=loss_chunk)
        ev = {"eval_final": True, "eval_step": step, "val_loss": round(vl, 4), "val_tokens": vt}
        print(json.dumps(ev), flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")

    done = {
        "done_steps": step,
        "total_tokens": tokens,
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "output_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(done, indent=2), encoding="utf-8")
    print(json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
