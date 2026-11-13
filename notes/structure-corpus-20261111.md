# 结构语料分块（2026-11-12 全量版）

> 脚本：`scripts/64_build_structure_corpus.py`
> 输入：`corpus/structured-full-20261105/`（PP-StructureV3 @200dpi，555,466 页全量）
> 输出：`corpus/structured-corpus-20261111/<book_id>.jsonl` + `stats.json`

## 结果（全量 555,411 页）

| 项 | 数值 |
|---|---:|
| 书 | **1,859** |
| 页 | **555,411** |
| chunk | **379,589** |
| 字符 | **824.3M** |
| 平均 chunk | 2,172 字符 |
| 含公式的 chunk | 288,477（76.0%） |
| 含表格的 chunk | 84,228（22.2%） |
| 跳过（正文 <120 字符的封面/空白页） | 21,355 |
| 坏表页（空单元格 >60%） | 2,826 |
| 读取错误 | 0 |

抽样 token 估算（60 本书）：**0.5206 tok/char** → 全量约 **429M tokens**。

> 历史：2026-11-11 用 79% 快照（439,409 页）跑过一版，1,562 本书 / 277,353 chunk /
> 600.1M 字符 / 约 318M tokens；本次全量覆盖。

## 加工规则

每页 `<page>.md` 已是「正文 + $inline$ + $$display$$ + `<table>` HTML + 图题」的
混合 Markdown，直接按页取用，再按 1,600 字符目标聚合（上限 3,000）。

清洗（`clean_md`）：
- `<img src="imgs/...">` → `[图]`，不把本地路径写进训练文本；
- 居中容器 `<div style="text-align: center;">` 剥成纯文本；
- 多空行归一。

质量标记（每 chunk 的 `meta`）：
- `formula` / `table` / `figures`：来自同页 `_res.json` 的块计数；
- `bad_tables`：该 chunk 覆盖的页里有空单元格 >60% 的表（仍保留，打标不删）；
- `pages`：chunk 覆盖的页码列表，便于回溯。

## 已知局限

- 这次是 **79% 快照**，等全量跑完（约 11-13）需重跑一次，增量只是新增页；
- 图只保留 `[图]` 占位和图题，没有多模态图注；
- 表格 HTML 未转 CSV/Markdown；
- 公式为 PP-Structure 的 LaTeX 输出，OCR 误读（α→a 等）未纠。

## 下一步

1. ~~全量跑完后重跑 `64`~~ → 已重跑（2026-11-12 20:15 UTC 之后）；
2. 结构语料并入 CPT 语料，与 `pretrain.clean.jsonl`（928.5M tokens）配比；
3. 公式/表格质量分层：只把 `bad_tables=0` 且公式括号平衡的 chunk 用作高质量子集；
4. 重建索引/QC（`58_structure_index_qc.py`），把 `formula_res_list` 的行内公式并进去。
