# 中英双索引大库向量化完成与检索评测（2026-11-22）

> 脚本：`scripts/111_finish_bilingual_rag.py`、`scripts/105_serve_rag_dual.py`
> 评测报告：`runs/2026-11-22-bilingual-rag-eval/{report.json,report.md}`

## 1. 最终双库资产规模

| 索引库 | 目录 | 段落数（Passages） | 向量维度 | 组件状态 |
|---|---|---:|---:|---|
| **中文索引 (`zh`)** | `data/rag-zh-20261116` | **728,118**（原 709,169 + 英文库中文页 18,949） | 1024 (`fp32`) | `passages.jsonl` + `line_offsets.npy` + `emb.npy` + `index.faiss` + `bm25` 全部就绪 |
| **英文索引 (`en`)** | `data/rag-en-dedup-20261116` | **4,220,207**（base 335,315 + 新嵌 3,884,892） | 1024 (`fp32`) | `passages.jsonl` + `line_offsets.npy` + `emb.npy` + `index.faiss` + `bm25` 全部就绪 |
| **双库合计** | — | **4,948,325**（较 105.7 万合并索引扩容 **4.68×**，其中英文扩容 **12.5×**） | 1024 | 双路 RRF + `bge-reranker-v2-m3` 页级去重服务已就绪 |

## 2. 工程加速与内存优化

1. **低显存动态分桶并行嵌入**：
   - 使用 `Qwen3-Embedding-0.6B (bfloat16 + SDPA)` + 动态 token 上限分桶（`bs<=64, max_tokens<=14336`），单卡显存峰值仅 **~1.65 GiB**，内置同卡服务队列礼让机制；
   - 3×RTX 5090 实测稳态聚合吞吐达 **`~1,430 passages/s`**（单卡 `~480–515 passages/s`，比旧版 FP32 脚本 `129 passages/s` 提速 **11.1×**），390.4 万条新增段落仅耗时约 **46 分钟** 嵌完。
2. **流式矩阵拼接与低内存随机访问**：
   - 采用 `numpy.lib.format.open_memmap` 逐分片写盘 `emb.npy`（17.3 GB），并以 25 万行分块注入 `faiss.IndexFlatIP`（仅 42.3s 建完），避免 `np.concatenate` 引发 50GB+ 内存峰值；
   - `scripts/105_serve_rag_dual.py` 改用 `line_offsets.npy` 字节偏移按需读取 JSONL + 邻近窗口聚合整页上下文，省去 **~15 GB** Python `dict` 常驻内存，并将 `--page-context` 延迟从 O(N) 扫描降至 `<1 ms`。
3. **跨语种检索关键修复**：
   - 补齐 `Qwen3-Embedding` 查询侧非对称 `Instruct: ... \nQuery: ` 前缀；
   - 修复全局 RRF 中单语 BM25 对跨语种 Dense 候选的挤占问题：按主/辅语种分配保底候选席位（中文提问：`zh` 36 席 + `en` 28 席；英文提问：`en` 44 席 + `zh` 20 席，且仅在查询含对应语种词元时启用该库 BM25），统一交由跨语言 `bge-reranker-v2-m3` 公平重排。

## 3. 318 题分层页级评测（`qa-full-300.jsonl`）

单题平均检索+重排总延迟：**687.4 ms**。

| 评测切分 | 题数 | 旧单索引（105.7 万） R@1 / R@5 / R@10 | **新中英双索引（494.8 万） R@1 / R@5 / R@10** | 说明 |
|---|---:|---|---|---|
| **全部题目** | 318 | 65.72% / 79.56% / 81.45% | **63.84% / 77.67% / 80.82%** | 总库扩容 **4.68×** 后整体 R@10 仍保持 **80.8%** |
| **`stratum = old`（旧库 131 本）** | 131 | 64.12% / 84.73% / 87.79% | **64.89% / 84.73% / 90.08%** | 剥离英文噪声并补充中文页后，**R@10 提升 +2.3pp 突破 90%** |
| **`book_lang = 中文`（新库中文教材）** | 55 | — | **70.91% / 85.45% / 87.27%** | 中文专业教材页级命中率高 |
| **`book_lang = EN`（中文提问查英文书）** | 132 | — | **59.85% / 67.42% / 68.94%** | 英文库从 33.5 万猛增 **12.5×** 至 422 万条，多本经典英文教材存在同类机理页竞争单一 gold_book |

## 4. 启动与调用方式

```bash
# 常驻启动双索引服务（默认监听 127.0.0.1:18113，兼容 tools/corpus-search 无参直接调用）
CUDA_VISIBLE_DEVICES=3 nohup ~/ai4ellm/.venv-rag/bin/python \
  ~/ai4ellm/scripts/105_serve_rag_dual.py --port 18113 \
  > ~/ai4ellm/runs/rag-dual-server.log 2>&1 &

# CLI 检索验证
~/ai4ellm/tools/corpus-search "锅炉排烟温度一般控制在多少" --topk 5
~/ai4ellm/tools/corpus-search "solid oxide fuel cell activation overpotential Butler-Volmer" --topk 5
```
