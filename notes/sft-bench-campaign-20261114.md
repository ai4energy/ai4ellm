# SFT / Bench / CPT 实验记录（2026-11-14）

> 平台：SCNet 8×BW1000（Qwen3.8-27B bf16 + LoRA DDP，chunked CE，assistant-only loss）
> 本地：RTX 5090（RAG）；ESML 引擎 v1.9.3

## 1. SFT 版本与 Bench 成绩

| 版本 | 训练数据 | 步数/epoch | Bench v0 | Bench v1 |
|---|---|---:|---:|---:|
| v1（masked） | 309 条 verify/solve | 80 步 ≈ 8 epochs | 21/30 (70%) | — |
| v2 | 1,838 条（468 原始 + 1,370 合成语法修复） | 480 步 ≈ 8 epochs | **30/30** | 8/38 (21%) |
| v3 | 2,910 条（v2 + 数值修复 param/eq/unit/multi） | 182 步 = 2 epochs | **30/30** | 26/38 (68%) |
| v4 | 3,668 条（v3 + param 强化 + 诊断文本） | 230 步 = 2 epochs | 29/30 (97%) | **30/38 (79%)** |

关键教训：**全局每步样本 = 8 卡 × batch 1 × 累积 4 = 32**。v1/v2 的"80/480 步"实际是 ~8 个 epoch，
所以 val 很早过拟合；v3 起按真实 epoch 配步数（2 epochs）。

### Bench v1（38 题，语义/数值修复）

- `param-value` 14：改参数默认值（×1.5/×0.5/×2/+10），check 通过但 solve 数值变
- `eq-value` 14：改方程数值常量
- `unit-value` 3：改 unit scale
- `multi-syntax` 7：两处语法错误叠加
- 题面给"预期输出 path=value"，hidden test 用 `esml solve --json` 数值比对（容差 0.5%）
- 构建脚本：`eval/esml-bench-v1/build_tasks_v1.py`；reference 自测 38/38
- 源文件排除 v0 reference/broken 与 SFT 训练来源

v4 分类：param 9/14 (64%)、eq 11/14 (79%)、unit 3/3、multi 7/7；hidden 5/7。

### v4 的 v0 回退

`bench-v0-028`（port-type）失败：模型把 `<typesDimensionless>` 改成 `<types name="generic">`，
与题目无关的改写。1/30 的轻微回归，可接受；下轮可加该类型负样本。

## 2. CPT pilot（100M 中文）

- 数据：`cpt-hq` 中 CJK>30% chunk 打包，**100,000,572 tokens**（49,579 条，train 383MB）
- 配置：8×DCU，LoRA r=64，lr 2e-5，seq 2048，1,560 步 = 1 epoch
- 结果：val_loss **1.9748 → 1.8420（-6.7%）**，500 步后基本走平；耗时 5.3h（~210 元）
- 结论：**知识注入边际收益小，不做全量 CPT**；adapter 留在 `~/ai4ellm-dcu/outputs/cpt-pilot-100m/`
- 缺陷：val 集 90 万 token，单 rank 评估 ~20 分钟；下次抽样到 ~10 万

## 3. 产物位置（SCNet 共享盘，作业已停）

- `~/ai4ellm-dcu/outputs/sft-v2/checkpoint-240`
- `~/ai4ellm-dcu/outputs/sft-v3/checkpoint-182`
- `~/ai4ellm-dcu/outputs/sft-v4/checkpoint-230`
- `~/ai4ellm-dcu/outputs/cpt-pilot-100m/checkpoint-1560`
- 本地判分结果：`eval/esml-bench-{v0,v1}/runs/`
- 数据：`data/sft-v2..v4/`、`data/cpt-pilot-100m/`

## 4. 失败模式（v4 后仍存在）

- param：模型有时原样返回、有时改错参数/方程；已通过诊断文本改善（43%→64%），仍不够
- eq：常改错常量或改错位置
- 共性问题：模型不会"从预期输出反推最小改动"，倾向整段重写
