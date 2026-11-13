# ESML-Bench v0

30 题、4 类、20% hidden。判分用 Rust 引擎 `esml v1.9.3` 的 `check`。
任务源全部来自 **未进入训练轨迹的 held-out examples**（避免训练污染）。

## 目录

- `tasks/`：30 个题面（含 broken model、visible test、fixture、hidden 标记）
- `hidden/`：hidden tests + reference 模型 + fixture 副本
- `task-index.json`：题目/分类索引
- `build_tasks.py`：从 `esml-language` / `esml-engine-user3/examples` held-out 源生成任务
- `run.py`：OpenAI 兼容接口 + 提取 ```esml``` + fixture 内执行 hidden tests
- `score.py`：聚合 pass@1、分类、hidden/visible、token、墙钟
- `runs/`：轨迹与报告

## 四类

| category | 数量 | 变异 |
|---|---:|---|
| `model-ref` | 8 | modelType 重命名 → 未声明模型 |
| `port-type` | 8 | portType 重命名 → 未声明端口 |
| `root-name` | 7 | 删除根 `name` |
| `nested-name` | 7 | 删除嵌套 `name` |

hidden：6 题（20%），按题号均匀选。

## 运行

reference 自测（验证 harness，不是模型基线）：

```bash
cd ~/ai4ellm
python3 eval/esml-bench-v0/run.py --reference \
  --out eval/esml-bench-v0/runs/reference
python3 eval/esml-bench-v0/score.py --results eval/esml-bench-v0/runs/reference
```

结果：**30/30 pass@1 = 1.000**（reference 标准模型；仅证明 runner/scorer 正确）。

实际模型（需 OpenAI 兼容服务，例如 27B AWQ）：

```bash
python3 eval/esml-bench-v0/run.py \
  --base-url http://127.0.0.1:18112 \
  --model Qwen3.8-27B-AWQ-INT4 \
  --api-key not-needed \
  --out eval/esml-bench-v0/runs/base-awq
python3 eval/esml-bench-v0/score.py --results eval/esml-bench-v0/runs/base-awq
```

当前 SCNet 训练/部署已停，本地 GPU0/1 生产 vLLM 不动；base 基线等模型服务恢复后补。
runner 目前是单轮修复（模型返回完整模型，外部执行 hidden tests）；工具多轮调用后续加。

## 重新生成任务

```bash
python3 eval/esml-bench-v0/build_tasks.py
```

只用 held-out 源；会重建 `tasks/`、`hidden/`、fixtures，不写原仓库。
