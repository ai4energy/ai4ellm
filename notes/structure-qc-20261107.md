# 结构提取 QC / 索引（2026-11-07）

> 脚本：`scripts/58_structure_index_qc.py`，只读 `corpus/structured-full-20261105`。
> 输出：`corpus/structured-index-20261107/`（290M）

## 覆盖

| 项 | 数量 |
|---|---:|
| 页 | **184,871** |
| 公式块 | **459,155** |
| 表格块 | **29,865** |
| image | 80,845 |
| chart | 29,448 |
| 图题 | 160,046 |
| 解析错误 | 0 |

## QC 结果

- **公式基础合法**：445,179 ok / 13,976 bad（**96.96% ok**）
  - 规则：括号平衡、非尾随 `\`、长度 ≤2000；bad 主要是括号/截断；
- **表格 HTML**：29,865 全部基础闭合；2,187,597 个单元格中 **451,060 空单元格（20.62%）**
  - 空单元格可能是合并表/排版空白，也可能是 OCR 漏字，需抽检分类；
- **图题配对**：110,293 个 image/chart 中 **100,288 配对成功（90.93%）**
  - 规则：block 顺序 ±2；9% 未配对，后续用 bbox/章节邻近改进。

## 文件

```text
corpus/structured-index-20261107/
  pages.jsonl      184,871 行 / 103M
  formulas.jsonl   459,155 行 / 129M
  tables.jsonl      29,865 行 / 38M
  figures.jsonl    110,293 行 / 23M
  qc-summary.json
```

## 下一步

1. 抽检 13,976 条公式 bad，区分“OCR 截断”与“QC 规则过严”；
2. 表格空单元格抽检：合并表/占位空 vs OCR 缺失；
3. 图题未配对 9% 用 bbox/章节邻近补；
4. 用 pages/formulas/tables/figures 建 RAG 检索和结构 SFT 数据。
