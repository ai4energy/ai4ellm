# 能源领域语料库 release（2026-11-13）

## 这是什么

6,640 本能源/动力/化工/电气方向的中英文书籍（含 3,096 本导入批 + 3,544 本原始批）
经 OCR、去重、清洗、结构识别后得到的**预训练（CPT）语料**，外加一套可执行建模
任务（SFT 轨迹 + ESML-Bench）。

**不是 SFT 数据集。** 书籍正文是连续文本，用来做领域继续预训练；SFT 只占其中
一小块（468 条 ESML 验证轨迹，约 1M tokens）。

## 目录

```
source/books-manifest.jsonl   6,640 本书的元数据（书名/作者/年份/类目/sha256/页数/有无文本）
text/cpt-v1/                  CPT 语料（仅 internal 档）
structure/chunks/             结构语料（正文 + LaTeX + 表格 HTML，仅 internal 档）
structure/index/              页索引（public，只有块计数）+ 公式/表/图索引（internal，含原文）
structure/qc/                 表格语义 QC、公式编号与图题配对统计
sft/sft-v1/                   ESML 可执行验证轨迹（train 468 / val 46）
eval/esml-bench-v0/           30 题基准（4 类 / 20% hidden）
tools/tokenize_corpus.py      换 tokenizer 重算 token 数（Qwen4 用这个）
MANIFEST.json                 文件清单 + sha256 + 统计 + 口径
```

## 关键数字

| 项 | 数值 |
|---|---:|
| 书 | 6,640（语料中有正文 6,490） |
| OCR | 1,872 本 / 555,469 页 |
| 结构识别 | 555,466 页 |
| 结构 chunk | 366,709 / 788.9M 字符（HQ 版） |
| CPT 记录 | 3,989,228 |
| CPT 字符 | 3.32B |
| CPT tokens（Qwen3.8 估算） | **~1.05B**（中文纯文本 ~196M，18.7%） |
| 公式（含行内） | 4,642,736；57.2 万个编号已回填 |
| 表 | 92,089；severe 29,784（32.3%）已在 HQ 版掩掉 |
| 图 | 354,380（90.2% 配对到图题） |
| SFT | 468 train / 46 val，约 1M tokens |

## 口径（重要）

1. **只有 `text`，没有 token id**。换 Qwen4 时用 `tools/tokenize_corpus.py`
   重新编码，不要期望包里带 packed bin。
2. **字符数是权威口径**，token 数是用 Qwen3.8 tokenizer 抽样估的，换 tokenizer 必变。
3. **结构语料替换而非追加**：1,859 本有结构输出的书，其 OCR 记录被丢弃，换成
   PP-StructureV3 输出的 chunk（公式是 LaTeX、表是 HTML）。所以不能把这个包
   和旧的 OCR 语料直接相加，会重复计 token。
4. chunk 目标 1,600 字符（上限 3,000），保留 `book_id` 和 `pages`，Qwen4 的
   context 不同可以重新切。
5. 去重：MinHash 5-gram / 64 签名 / Jaccard ≥ 0.8；清洗：OCR 质量分 < 0.40 丢弃。

## 重建

```bash
# 换 tokenizer 重算 token
python tools/tokenize_corpus.py --tokenizer /path/to/Qwen4/tokenizer.json \
    --input text/cpt-v1/pretrain.structure.jsonl --sample-every 200

# 重新切 chunk（例如 Qwen4 用 8K context）
# 用仓库里的 scripts/64_build_structure_corpus.py，参数 TARGET_CHUNK_CHARS
```

代码：https://github.com/ai4energy/ai4ellm
commit：见 MANIFEST.json 的 `git_commit`
