# ai4ellm 当前状态与架构（2026-11-21）

> 目标：能源领域「可执行建模助手」——高质量双语结构化语料 + 混合检索 RAG + ESML/MDHX 可执行修复与领域问答模型 + ESML-Bench 端到端判据。

---

## 1. 数据与语料资产

### 1.1 全量 HQ 结构化预训练语料（100% 完成）
- **源书统一**：6,640 本（语料中有正文 6,490 本）；OCR 完成 1,872 本 / 555,469 页；版面与公式/表/图结构识别完成 **555,466 页**。
- **HQ 质检与重建**（`scripts/66_table_qc.py`、`67_pair_blocks.py`、`71_rebuild_corpus_hq.py`、`68_merge_structure_corpus.py`）：
  - 掩蔽 29,784 张 severe 坏表（占 92,089 张表的 32.3%）；
  - 回填 **572,411 个公式编号**（配对率 93.6%），图题配对 319,654 个（90.2%）；
  - 最终 `cpt-hq-20261113/pretrain.structure.jsonl`：**3,989,228 chunks / 3.32B 字符 / ~1.05B tokens**（Qwen3.8 tokenizer；英:中约 70:30）。
- **分层发包与重分词**：`scripts/69_pack_corpus.py`（区分 `public` 元数据统计与 `internal` 版权正文）+ `scripts/tokenize_corpus.py`。详见 `notes/corpus-hq-20261113.md`、`notes/corpus-quality-20261113.md`、`notes/corpus-release-README.md`。

### 1.2 后训练精调数据集（2026-11-21）
- **高纯度领域 CPT v2**（`scripts/108_build_cpt_v2.py`）：
  - 全局按书分层抽样 + ~2,000-token 满长拼接：**18,887 条序列 / 28.64M tokens**（75 本自有 ESML/MDHX 核心书稿 2× 过采样 17.71M + 1,740 本中文高公式密度结构化教材 8.50M + 964 本英文经典教材 3.00M）。
- **知识型 + ESML 可执行轨迹联合 SFT v5**（`scripts/107_gen_knowledge_sft.py`）：
  - `train-curated.jsonl`：**4,404 条**（2,107 条多源教材机理/公式/工程参数专业问答 + 2,297 条经 ESML 引擎 `check/solve` 验证的建模与诊断修复轨迹，`port-type` 2× 过采样），`val-fast.jsonl` 120 条（严格按书与源文件哈希隔离，零评测集污染）。

---

## 2. 语料检索（RAG）与 CLI 工具链

- **混合检索索引**（`scripts/76`..`106`）：
  - 中文与跨语言合并索引（**1,056,824 passages**，覆盖 2,317 本教材）：`Qwen3-Embedding-0.6B` + `BM25` → RRF 融合 → `bge-reranker-v2-m3` 页级去重重排；
  - 318 题分层页级评测：**R@1 65.7% / R@5 79.6% / R@10 81.5%**（详见 `notes/rag-expansion-20261115.md`）；
  - 中英双库全量向量化已完成（中文 **728,118** + 英文去重 **4,220,207** = **4,948,325 passages**，扩容 4.68× 后 318 题页级召回仍保持 R@10 80.82%、旧库中文 R@10 达 90.08%、单题均耗 687ms；双路跨语种服务 `scripts/105_serve_rag_dual.py`，详见 `notes/rag-bilingual-complete-20261122.md`）。
- **命令行工具（`tools/`）**：
  - `tools/corpus-search`：毫秒/秒级检索教材原文、书名与页码（对接 `scripts/87_serve_rag_local.py`）；
  - `tools/esml-fix`：调用本地 SFT 模型自动修复 ESML 模型并执行多轮 `esml check / solve` 闭环验证（对接 `scripts/86_serve_peft_local.py`）。

---

## 3. 后训练模型与 ESML-Bench 评测榜单

- **训练器**：
  - 多卡 DDP（ROCm/CUDA）：`train/qlora_ddp.py`；
  - 单卡自适应 `bf16` LoRA / NF4 QLoRA（支持分块交叉熵 `causal_lm_loss_chunked`、Assistant-only loss masking、`init_adapter` 两阶段 CPT→SFT 接力、长度分桶采样）：`train/train_lora_single_gpu.py`；
  - 可复现实验配置：`configs/cpt_v2_stage1.json`、`configs/cpt_v2_stage2_sft.json`、`configs/sft_v5.json`。
- **双基准真机评测**（`eval/esml-bench-v0` 30 题语法/语义修复 + `eval/esml-bench-v1` 38 题参数/方程/单位数值反推与复合修复，共 68 题，`scripts/110_eval_adapter_3gpu.py`）：

| 模型版本（基于 `Qwen3.8-27B`） | Bench v0 (30) | Bench v1 (38) | v1 `eq` (14) | v1 `unit` (3) | v1 `multi` (7) | v1 `hidden` (7) | 68 题总分 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sft-v2-240`（合成语法修复） | **30/30 (100%)** | 8/38 (21.1%) | 1/14 | 0/3 | 6/7 | 1/7 (14.3%) | 38/68 (55.9%) |
| `sft-v3-182`（+数值修复，2 epochs） | **30/30 (100%)** | 26/38 (68.4%) | 10/14 | 3/3 | 7/7 | 5/7 (71.4%) | 56/68 (82.4%) |
| `sft-v4-230`（+诊断推理链，2 epochs） | 29/30 (96.7%) | **30/38 (78.9%)** | 11/14 | 3/3 | 7/7 | 5/7 (71.4%) | 59/68 (86.8%) |
| `sft-v5-276`（纯 SFT：知识+ESML 1:1，`r=32`） | **30/30 (100%)** | 27/38 (71.1%) | 10/14 | 2/3 | 7/7 | 5/7 (71.4%) | 57/68 (83.8%) |
| **`cpt-sft-v5-r64-276`（CPT v2 → SFT v5，`r=64`）** | **30/30 (100%)** | **30/38 (78.9%)** | **12/14 (85.7%)** | **3/3 (100%)** | **7/7 (100%)** | **6/7 (85.7%)** | **60/68 (88.2%)** |

详见 `notes/sft-bench-campaign-20261114.md` 与 `notes/cpt-sft-v5-20261121.md`。
