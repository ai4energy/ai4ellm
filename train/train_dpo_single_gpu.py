#!/usr/bin/env python3
"""Qwen3.8-27B 单卡双适配器 DPO + NLL 锚定训练器（Dual-Adapter Reference-Free-Memory RPO/DPO）。

核心设计：
1. 零额外基座显存（Dual-Adapter Reference）：
   - 同一份 bf16（或 NF4）基座上同时挂载两个 LoRA 适配器：
     - "default"（可训练策略 π_θ，初始化自 Stage 2 SFT checkpoint）
     - "ref"（冻结参考策略 π_ref，同样加载自 Stage 2 SFT checkpoint）
   - 先在 torch.no_grad() 下用 "ref" 预计算全量/微批参考对数似然，再切换回 "default" 训练，省去 54GB 第二份基座显存。
2. 分块序列对数概率（seq_logps_chunked）：
   - Qwen3.8 词表高达 248,320，绝不物化完整 [B, T, V] fp32 logits；
   - 按 256-token 分块用 F.cross_entropy(reduction='none') + gradient checkpointing 精确计算 assistant 回复的 sum logp 与 mean NLL。
3. RPO 混合损失（DPO + λ·NLL_chosen）：
   - L = -log σ(β * ((log π_θ(y_w|x) - log π_ref(y_w|x)) - (log π_θ(y_l|x) - log π_ref(y_l|x)))) + nll_alpha * NLL_chosen
   - 既强力抑制 NO-OP 原样复制、误改无关参数与多余改动，又防止纯 DPO 导致代码生成似然下降。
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel, prepare_model_for_kbit_training

try:
    import bitsandbytes as _bnb
    if not hasattr(_bnb, "supported_torch_devices"):
        _bnb.supported_torch_devices = {"cuda"}
except Exception:
    pass


def _chunk_token_nll(lm_head, h_chunk, y_chunk):
    logits = lm_head(h_chunk).float()
    # F.cross_entropy returns -log p(y_t | x_<t), 0 where y_chunk == -100
    nll = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y_chunk.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).view(y_chunk.shape)
    return nll.sum(dim=-1)


def seq_logps_and_nll_chunked(model, input_ids, attention_mask, labels, chunk_size: int = 256):
    """返回每个样本 assistant 有效 token 的 (sum_logp [B], mean_nll [B], n_toks [B])。"""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = base.model if hasattr(base, "model") else base
    text_model = getattr(inner, "language_model", inner)
    lm_head = getattr(base, "lm_head", None) or getattr(inner, "lm_head")

    out = text_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state
    sh = hidden[:, :-1, :]
    sl = labels[:, 1:]
    n_toks = (sl != -100).sum(dim=-1).clamp(min=1)

    B = sh.size(0)
    tot_nll = torch.zeros((B,), dtype=torch.float32, device=hidden.device)
    for start in range(0, sh.size(1), chunk_size):
        hc = sh[:, start:start + chunk_size, :]
        yc = sl[:, start:start + chunk_size]
        if (yc != -100).any():
            if torch.is_grad_enabled():
                tot_nll = tot_nll + checkpoint(_chunk_token_nll, lm_head, hc, yc, use_reentrant=False)
            else:
                tot_nll = tot_nll + _chunk_token_nll(lm_head, hc, yc)
    sum_logp = -tot_nll
    mean_nll = tot_nll / n_toks.float()
    return sum_logp, mean_nll, n_toks


class DPODataset(Dataset):
    """输入每行: {"prompt_messages": [...], "chosen": "...", "rejected": "..."}"""

    def __init__(self, path: str, tokenizer, max_len: int = 2560, enable_thinking: bool = False):
        self.tok = tokenizer
        self.max_len = max_len
        self.enable_thinking = enable_thinking
        self.items = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pm = r.get("prompt_messages")
                ch = r.get("chosen") or ""
                rj = r.get("rejected") or ""
                if not pm or not ch or not rj or ch.strip() == rj.strip():
                    continue
                c_ids, c_lab = self._encode_pair(pm, ch)
                r_ids, r_lab = self._encode_pair(pm, rj)
                if (len(c_ids) >= 8 and len(r_ids) >= 8
                        and any(x != -100 for x in c_lab[1:])
                        and any(x != -100 for x in r_lab[1:])):
                    self.items.append((c_ids, c_lab, r_ids, r_lab))

    def _encode_pair(self, prompt_msgs, ans_text: str):
        tpl_kw = {"enable_thinking": self.enable_thinking}
        msgs_full = list(prompt_msgs) + [{"role": "assistant", "content": ans_text}]
        try:
            full = self.tok.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False, **tpl_kw)
            pref = self.tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, **tpl_kw)
        except TypeError:
            full = self.tok.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
            pref = self.tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(full, truncation=False, return_tensors=None)["input_ids"]
        pids = self.tok(pref, truncation=False, return_tensors=None)["input_ids"]
        k = 0
        m = min(len(pids), len(ids))
        while k < m and pids[k] == ids[k]:
            k += 1
        ans_ids = ids[k:]
        if len(ans_ids) >= self.max_len - 64:
            ans_ids = ans_ids[:self.max_len - 64]
        keep = self.max_len - len(ans_ids)
        if len(pids) <= keep:
            prefix_kept = pids
        elif keep <= 64:
            prefix_kept = pids[:keep]
        else:
            prefix_kept = pids[:64] + pids[-(keep - 64):]
        out_ids = prefix_kept + ans_ids
        labels = [-100] * len(prefix_kept) + ans_ids
        return out_ids, labels

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_dpo(batch, pad_id: int):
    def pad_seq(seqs, labs):
        n = max(len(s) for s in seqs)
        inp, msk, lab = [], [], []
        for s, l in zip(seqs, labs):
            p = n - len(s)
            inp.append(s + [pad_id] * p)
            msk.append([1] * len(s) + [0] * p)
            lab.append(l + [-100] * p)
        return (torch.tensor(inp, dtype=torch.long),
                torch.tensor(msk, dtype=torch.long),
                torch.tensor(lab, dtype=torch.long))

    c_inp, c_msk, c_lab = pad_seq([x[0] for x in batch], [x[1] for x in batch])
    r_inp, r_msk, r_lab = pad_seq([x[2] for x in batch], [x[3] for x in batch])
    return {
        "c_input_ids": c_inp, "c_attention_mask": c_msk, "c_labels": c_lab,
        "r_input_ids": r_inp, "r_attention_mask": r_msk, "r_labels": r_lab,
    }


@torch.no_grad()
def eval_dpo(model, ds, pad_id, device, beta: float, nll_alpha: float, chunk_size: int = 256):
    model.eval()
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=lambda b: collate_dpo(b, pad_id))
    losses, rewards_acc, margins = [], [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.set_adapter("ref")
            ref_c, _, _ = seq_logps_and_nll_chunked(
                model, batch["c_input_ids"], batch["c_attention_mask"], batch["c_labels"], chunk_size)
            ref_r, _, _ = seq_logps_and_nll_chunked(
                model, batch["r_input_ids"], batch["r_attention_mask"], batch["r_labels"], chunk_size)
            model.set_adapter("default")
            pi_c, nll_c, _ = seq_logps_and_nll_chunked(
                model, batch["c_input_ids"], batch["c_attention_mask"], batch["c_labels"], chunk_size)
            pi_r, _, _ = seq_logps_and_nll_chunked(
                model, batch["r_input_ids"], batch["r_attention_mask"], batch["r_labels"], chunk_size)
        logits = beta * ((pi_c - ref_c) - (pi_r - ref_r))
        loss = -F.logsigmoid(logits).mean() + nll_alpha * nll_c.mean()
        losses.append(float(loss.item()))
        rewards_acc.extend((logits > 0).float().cpu().tolist())
        margins.extend(logits.float().cpu().tolist())
    model.train()
    return {
        "val_loss": round(sum(losses) / max(1, len(losses)), 4),
        "val_pref_acc": round(sum(rewards_acc) / max(1, len(rewards_acc)), 4),
        "val_margin": round(sum(margins) / max(1, len(margins)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    seed = cfg.get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)

    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    load_4bit_cfg = cfg.get("load_in_4bit", "auto")
    use_4bit = (vram_gib < 72.0) if load_4bit_cfg == "auto" else bool(load_4bit_cfg)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    max_seq_len = cfg.get("max_seq_len", 2560)
    ds = DPODataset(cfg["data_path"], tokenizer, max_seq_len, cfg.get("enable_thinking", False))
    val_ds = None
    if cfg.get("val_path") and Path(cfg["val_path"]).exists():
        val_ds = DPODataset(cfg["val_path"], tokenizer, max_seq_len, cfg.get("enable_thinking", False))
    print(json.dumps({"dpo_train_pairs": len(ds), "dpo_val_pairs": len(val_ds) if val_ds else 0,
                      "vram_gib": round(vram_gib, 2), "use_4bit": use_4bit}), flush=True)

    if use_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg["model_path"], quantization_config=bnb, device_map={"": 0},
            dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True,
        )
        base_model.config.use_cache = False
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg["model_path"], device_map={"": 0}, dtype=torch.bfloat16,
            trust_remote_code=True, low_cpu_mem_usage=True,
        )
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    init_adapter = cfg["init_adapter"]
    model = PeftModel.from_pretrained(base_model, init_adapter, adapter_name="default", is_trainable=True)
    model.load_adapter(init_adapter, adapter_name="ref", is_trainable=False)
    model.set_adapter("default")
    n_fp32 = 0
    n_ref_bf16 = 0
    for n, p in model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
            n_fp32 += 1
        elif (not p.requires_grad) and ".ref." in n and p.dtype != torch.bfloat16:
            p.data = p.data.to(torch.bfloat16)
            n_ref_bf16 += 1
    print(json.dumps({"default_fp32_tensors": n_fp32, "ref_bf16_tensors": n_ref_bf16}), flush=True)
    model.print_trainable_parameters()

    batch_size = cfg.get("batch_size", 1)
    accum = cfg.get("grad_accum", 8)
    epochs = cfg.get("epochs", 1.0)
    if epochs and epochs > 0:
        max_steps = max(1, int(round(math.ceil(len(ds) / (batch_size * accum)) * epochs)))
    else:
        max_steps = cfg.get("max_steps", 100)
    warmup = cfg.get("warmup_steps", max(5, int(max_steps * 0.08)))
    save_steps = cfg.get("save_steps", max(40, max_steps // 2))
    eval_steps = cfg.get("eval_steps", save_steps)
    log_steps = cfg.get("log_steps", 5)
    beta = float(cfg.get("beta", 0.1))
    nll_alpha = float(cfg.get("nll_alpha", 0.1))
    loss_chunk = int(cfg.get("loss_chunk", 256))

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and ".default." in n]
    if not trainable_params:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(
        trainable_params, lr=cfg.get("lr", 5e-6), betas=(0.9, 0.95),
        weight_decay=cfg.get("weight_decay", 0.01), fused=True,
    )

    def lr_at(s):
        if s < warmup:
            return (s + 1) / max(1, warmup)
        prog = min(1.0, (s - warmup) / max(1, max_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    if val_ds is not None:
        ev0 = {"eval_step": 0, **eval_dpo(model, val_ds, pad_id, device, beta, nll_alpha, loss_chunk)}
        print(json.dumps(ev0), flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev0) + "\n")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        collate_fn=lambda b: collate_dpo(b, pad_id), num_workers=2, pin_memory=True)
    model.train()
    step = 0
    micro = 0
    run_loss = 0.0
    run_acc = 0.0
    run_margin = 0.0
    t_start = time.perf_counter()

    while step < max_steps:
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model.set_adapter("ref")
                ref_c, _, _ = seq_logps_and_nll_chunked(
                    model, batch["c_input_ids"], batch["c_attention_mask"], batch["c_labels"], loss_chunk)
                ref_r, _, _ = seq_logps_and_nll_chunked(
                    model, batch["r_input_ids"], batch["r_attention_mask"], batch["r_labels"], loss_chunk)

            model.set_adapter("default")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pi_c, nll_c, _ = seq_logps_and_nll_chunked(
                    model, batch["c_input_ids"], batch["c_attention_mask"], batch["c_labels"], loss_chunk)
                pi_r, _, _ = seq_logps_and_nll_chunked(
                    model, batch["r_input_ids"], batch["r_attention_mask"], batch["r_labels"], loss_chunk)
                logits = beta * ((pi_c - ref_c) - (pi_r - ref_r))
                loss = (-F.logsigmoid(logits).mean() + nll_alpha * nll_c.mean()) / accum

            if not torch.isfinite(loss):
                optim.zero_grad(set_to_none=True)
                micro = 0
                run_loss = run_acc = run_margin = 0.0
                continue

            loss.backward()
            run_loss += float(loss.item())
            run_acc += float((logits.detach() > 0).float().mean().item()) / accum
            run_margin += float(logits.detach().mean().item()) / accum
            micro += 1

            if micro % accum == 0:
                lr = cfg.get("lr", 5e-6) * lr_at(step)
                for g in optim.param_groups:
                    g["lr"] = lr
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
                optim.step()
                optim.zero_grad(set_to_none=True)
                step += 1

                if step % log_steps == 0 or step == 1:
                    el = time.perf_counter() - t_start
                    rec = {
                        "step": step,
                        "max_steps": max_steps,
                        "loss": round(run_loss, 4),
                        "pref_acc": round(run_acc, 4),
                        "margin": round(run_margin, 4),
                        "grad_norm": round(grad_norm, 3),
                        "lr": round(lr, 8),
                        "eta_min": round(((max_steps - step) * (el / max(1, step))) / 60.0, 1),
                        "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    }
                    print(json.dumps(rec), flush=True)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                run_loss = run_acc = run_margin = 0.0

                if val_ds is not None and eval_steps and step % eval_steps == 0:
                    ev = {"eval_step": step, **eval_dpo(model, val_ds, pad_id, device, beta, nll_alpha, loss_chunk)}
                    print(json.dumps(ev), flush=True)
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(ev) + "\n")

                if step % save_steps == 0 or step >= max_steps:
                    ck = out_dir / f"checkpoint-{step}"
                    model.save_pretrained(ck, selected_adapters=["default"])
                    # Flatten if PEFT nests under ck/default/
                    nested = ck / "default"
                    if nested.is_dir() and (nested / "adapter_model.safetensors").exists():
                        for fp in nested.iterdir():
                            fp.replace(ck / fp.name)
                        nested.rmdir()
                    tokenizer.save_pretrained(ck)
                    print(json.dumps({"saved": str(ck)}), flush=True)

                if step >= max_steps:
                    break

    if val_ds is not None and (not eval_steps or step % eval_steps != 0):
        evf = {"eval_final": True, "eval_step": step,
               **eval_dpo(model, val_ds, pad_id, device, beta, nll_alpha, loss_chunk)}
        print(json.dumps(evf), flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(evf) + "\n")

    done = {
        "done_steps": step,
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "output_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(done, indent=2), encoding="utf-8")
    print(json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
