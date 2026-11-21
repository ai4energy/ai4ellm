# corpus-search：语料检索工具（2026-11-14）

## 现状

- 工具：`~/ai4ellm/tools/corpus-search "<问题>" [--json] [--topk 5] [--page-context]`
- 默认索引：`data/rag-cn-all2-qwen06`（1,056,824 passage = 原 1,058 本 707,268 + 新增 1,259 本 349,556；2026-11-15 扩库，见 `rag-expansion-20261115.md`）
- 检索：dense（Qwen3-Embedding-0.6B）+ BM25 → RRF → bge-reranker-v2-m3 → 按 (书,页) 去重
- 常驻服务查询约 **1 秒**；返回书名、页码、原文片段
- 常驻服务在 GPU3（18113，scripts/87_serve_rag_local.py；Qwen3-Embedding-0.6B + reranker 约 4GB）
- 扩库后服务加载约 2 分钟、常驻内存 ~10GB；查询延迟仍在 1–2 秒

## 检索评测（59 条改写 QA，页级 recall）

| 方法 | R@1 | R@5 | R@10 |
|---|---:|---:|---:|
| 131 本书旧索引 hybrid+rerank | 62.7% | 78.0% | 79.7% |
| **1,058 本新索引 hybrid+rerank** | **52.5%** | **74.6%** | 76.3% |
| 多查询改写 + rerank | 52.5% | 72.9% | 76.3% |

结论：
- 扩库后候选从 17 万涨到 71 万，干扰项增多，页级 R@5 略降 3.4pp；
- **多查询改写没有收益**，不采用；
- 旧 QA 只覆盖 131 本书，对新库有偏；真实问题覆盖面更广，保留扩库版本。

## Reranker 对比（2026-11-15，58 题，全库 707k passage，页级去重）

| reranker | R@1 | R@5 | R@10 |
|---|---:|---:|---:|
| **bge-reranker-v2-m3（现用）** | **55.2%** | **75.9%** | 77.6% |
| Qwen3-Reranker-0.6B | 41.4% | 58.6% | 67.2% |
| Qwen3-Reranker-4B（中文 Instruct） | 13.8% | 39.7% | 48.3% |
| Qwen3-Reranker-4B（官方英文 Instruct） | 19.0% | 39.7% | 43.1% |

结论：**不换**。Qwen3 reranker 在本任务（中文 OCR 书页、整页相关性）上明显劣于 bge-reranker-v2-m3；
4B 反而比 0.6B 差，分数被压缩、区分度差。模型保留在 `/data/models/llm/qwen3-reranker-{0.6b,4b}`，
服务 `scripts/87_serve_rag_local.py` 已加 `--rerank-type qwen` 备用开关，默认仍 bge。
评测脚本：`scripts/92_eval_qwen_rerank.py`。

## 后续可做

1. **书级路由**：先按书名/摘要检索选 top-20 书，再在书内检索 passage，减少跨书干扰；
2. **近重复书去重**（不同版次/影印本），当前 passage 重复仅 2%，但书级重复更多；
3. **父页检索**：按 (书,页) 聚合 passage 分数，整页交给生成；
4. 为全库重新生成 QA（而不是只覆盖旧 131 本），得到无偏评测。

## 与 Claude / esml 的集成

已通知 tmux esml：
- 参数取值、设备选型、工艺条件、公式/规范出处先 `corpus-search` 检索再回答；
- 回答注明书名 + 页码；查不到就说查不到，不编参数。
