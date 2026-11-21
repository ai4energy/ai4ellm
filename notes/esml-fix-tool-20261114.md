# 本地 ESML 修复工具（2026-11-14）

## 结论

- **vLLM AWQ + LoRA 不可行**：adapter 能加载但完全不生效（sft 与基座输出逐字节相同）。
- **可用方案：PEFT 4-bit（NF4）+ adapter**，单张 RTX 5090 32GB：
  - 基座 `Qwen3.8-27B-bf16`，adapter `sft-v4/checkpoint-230`（本地 910MB）
  - 显存 ~19.6GB；模型加载：冷启动 ~6.6 分钟、热缓存 ~27 秒
  - 生成 ~72–75 秒/题（max 2048–4096 token；线性注意力层未装 causal_conv1d/FLA 加速）
  - 本地抽测：Bench v1 前 5 题 **5/5**（含 hidden），与集群 bf16 行为一致

## 服务

```bash
cd ~/ai4ellm
CUDA_VISIBLE_DEVICES=2 nohup .venv-rag/bin/python scripts/86_serve_peft_local.py \
    --port 18112 > runs/2026-11-14-peft-server.log 2>&1 &
```

- OpenAI 兼容：`http://127.0.0.1:18112/v1/chat/completions`，无需鉴权
- 固定 `enable_thinking=false`（否则模型会输出几千字推理，不按格式给代码块）
- 单请求串行（内部锁），并发会排队

## CLI：`tools/esml-fix`

```bash
~/ai4ellm/tools/esml-fix model.esml --json
~/ai4ellm/tools/esml-fix model.esml --write        # 原地写回，留 .bak
~/ai4ellm/tools/esml-fix model.esml --out fixed.esml --rounds 3
```

流程：`esml check` → 本地模型修复 → 提取 ```esml``` → 再 check → 失败带报错重试（默认 3 轮）。

JSON 输出：

```json
{"ok": true, "rounds": 1, "changed": true, "check_before": "...",
 "check_after": "ok", "converged": true, "out": "", "elapsed_s": 72.2}
```

退出码：0 修复成功；1 修复失败；2 模型服务不可用。

实测（2026-11-14）：
- `v1-002`（参数错）：1 轮修复，check ok，converged
- `bench-v0-010`（缺根 name）：1 轮修复，check ok，converged

## Claude Code 用法

直接让 Claude 调用：

> 用 `~/ai4ellm/tools/esml-fix 文件 --json` 修这个 ESML，修完把 check/solve 结果给我。

Claude 通过 Bash 工具执行，模型只负责出修复版，正确性由 `esml check/solve` 判定。
