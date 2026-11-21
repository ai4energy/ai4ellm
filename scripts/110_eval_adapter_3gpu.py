#!/usr/bin/env python3
"""本地多卡并行评测 PEFT LoRA Adapter（ESML-Bench v0 + v1 + 领域知识问答抽检）。

用法：
  .venv-rag/bin/python scripts/110_eval_adapter_3gpu.py \
      --adapter /data/models/llm/qwen38-sft-v5-lora/checkpoint-276 \
      --tag sft-v5-276 --gpus 0,2,3
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

BENCH_SYS = (
    "你是 ESML 能源系统建模助手。只使用真实 ESML 语法；"
    "修复模型后必须能通过 esml check，不要编造 API。只输出一个完整的 ```esml 代码块。"
)
KNOW_SYS = (
    "你是能源与动力工程领域的专业建模与技术助手，精通热能动力、电气工程、新能源、储能及 ESML/MDHX 系统建模。"
    "回答应物理概念准确、公式与量纲严谨、工程参数具体。"
)

KNOWLEDGE_PROBES = [
    "在固体氧化物燃料电池（SOFC）热电联产系统建模中，电化学开路电压（能斯特电势）与实际工作电压的损耗项分别如何表达？请写出核心公式并说明各极化过电势的物理来源。",
    "离心泵汽蚀余量（NPSHa 与 NPSHr）的定义及防汽蚀判据是什么？在管网热流系统仿真中如何校核水泵入口是否发生汽蚀？",
    "为什么在统一能源系统建模语言（如 ESML）中，电气暂态（微秒-毫秒）与热力/储能在时间尺度上相差数个数量级，却仍然可以用同一套端口-守恒方程语言建模？时间尺度差异真正影响的是哪一层？",
    "火电厂湿法烟气脱硫（WFGD）吸收塔液气比（L/G）的典型工程取值范围是多少？液气比过高或过低分别会对脱硫效率、系统阻力与厂用电率产生什么影响？",
]


def worker_proc(gpu_id: int, rank: int, world: int, adapter_path: str, jobs: list[dict], out_file: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base_model = "/data/models/llm/Qwen3.8-27B-bf16"
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb,
        device_map={"": 0},
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.eval()
    print(json.dumps({"gpu": gpu_id, "rank": rank, "loaded_s": round(time.perf_counter() - t0, 1),
                      "assigned": len(jobs)}), flush=True)

    with open(out_file, "w", encoding="utf-8") as f:
        for i, job in enumerate(jobs, 1):
            prompt_txt = tok.apply_chat_template(
                [{"role": "system", "content": job["system"]},
                 {"role": "user", "content": job["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tok(prompt_txt, return_tensors="pt").to("cuda:0")
            ts = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(
                    **ids,
                    max_new_tokens=job.get("max_new_tokens", 2560),
                    do_sample=False,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                )
            resp = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            el = round(time.perf_counter() - ts, 1)
            rec = {
                "suite": job["suite"],
                "task_id": job["task_id"],
                "prompt": job["prompt"],
                "response": resp,
                "elapsed_s": el,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(json.dumps({"gpu": gpu_id, "done": f"{i}/{len(jobs)}",
                              "suite": job["suite"], "task_id": job["task_id"], "s": el}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpus", default="0,2,3")
    args = ap.parse_args()

    root = Path("/home/ai4e-hermes/ai4ellm")
    v0_dir = root / "eval/esml-bench-v0"
    v1_dir = root / "eval/esml-bench-v1"
    work_dir = root / "runs" / f"2026-11-21-eval-{args.tag}"
    work_dir.mkdir(parents=True, exist_ok=True)

    all_jobs = []
    for p in sorted((v0_dir / "tasks").glob("*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        all_jobs.append({"suite": "v0", "task_id": t["id"], "system": BENCH_SYS,
                         "prompt": t["prompt"], "max_new_tokens": 2560})
    for p in sorted((v1_dir / "tasks").glob("*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        all_jobs.append({"suite": "v1", "task_id": t["id"], "system": BENCH_SYS,
                         "prompt": t["prompt"], "max_new_tokens": 2560})
    for idx, q in enumerate(KNOWLEDGE_PROBES, 1):
        all_jobs.append({"suite": "knowledge", "task_id": f"kn-{idx:02d}", "system": KNOW_SYS,
                         "prompt": q, "max_new_tokens": 1024})

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    world = len(gpus)
    ctx = mp.get_context("spawn")
    procs = []
    part_files = []
    for rank, gpu_id in enumerate(gpus):
        shard = [j for idx, j in enumerate(all_jobs) if idx % world == rank]
        pf = str(work_dir / f"part-rank{rank}.jsonl")
        part_files.append(pf)
        p = ctx.Process(target=worker_proc, args=(gpu_id, rank, world, args.adapter, shard, pf))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")

    v0_resp = work_dir / "responses-v0.jsonl"
    v1_resp = work_dir / "responses-v1.jsonl"
    kn_resp = work_dir / "responses-knowledge.jsonl"
    with v0_resp.open("w", encoding="utf-8") as fv0, \
         v1_resp.open("w", encoding="utf-8") as fv1, \
         kn_resp.open("w", encoding="utf-8") as fkn:
        for pf in part_files:
            for line in open(pf, encoding="utf-8"):
                r = json.loads(line)
                if r["suite"] == "v0":
                    fv0.write(line)
                elif r["suite"] == "v1":
                    fv1.write(line)
                else:
                    fkn.write(line)

    v0_out = v0_dir / "runs" / args.tag
    v1_out = v1_dir / "runs" / args.tag
    py = sys.executable
    subprocess.run([py, str(v0_dir / "run.py"), "--responses", str(v0_resp),
                    "--out", str(v0_out), "--model", args.tag], check=True)
    subprocess.run([py, str(v0_dir / "score.py"), "--results", str(v0_out)], check=True)

    subprocess.run([py, str(v0_dir / "run.py"),
                    "--tasks", str(v1_dir / "tasks"), "--hidden", str(v1_dir / "hidden"),
                    "--responses", str(v1_resp), "--out", str(v1_out), "--model", args.tag], check=True)
    subprocess.run([py, str(v0_dir / "score.py"), "--results", str(v1_out)], check=True)


if __name__ == "__main__":
    main()
