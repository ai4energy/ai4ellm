# ai4ellm 当前状态与方法（2026-11-05）

> 目标：能源领域「可执行建模助手」——语料 + ESML/MDHX 工具 + ESML-Bench 判据。
> 本文件用于停电/重启/换会话后的恢复；数字均来自 `runs/` 原始输出。

## 0. 资源与红线

- GPU0/1：owner 用于编程/生产，**不要动**。
- GPU2/3：本项目可用；当前跑全量结构识别。
- 生产 vLLM 端口 18110/18111，不要 stop/重启。
- 测试 vLLM 端口 18112（本项目自己起的，已停）。
- rootful docker：`ssh -i ~/.ssh/id_ed25519.mingtaoli root@localhost '<cmd>'`。
- 密钥只在 `~/.config/vllm.key`，不要写进脚本/日志/报告。
- 语料许可：教材/标准多为内部使用，商用需单独授权；ESML 引擎是专有软件。

## 1. 数据资产

### 1.1 统一书目（硬链接，不占额外空间）

`~/corpus/books-merged/`
- `pdf/` 6,640 本（orig 3,544 + imp 3,096）；
- `extracted/` 5,769 个直接提取文本；
- `ocr/` 1,872 个 OCR 合并文本；
- `metadata/` 6,640 个单书 JSON；
- `manifest.jsonl` / `summary.json`。

生成脚本：`scripts/44_build_merged_books.py`（可重跑刷新 OCR 链接）。

### 1.2 语料版本与 token

| 版本 | 路径 | 记录 | tokens |
|---|---|---:|---:|
| 原始提取 | `corpus/full-20261102-renamed/pretrain.jsonl` | 3,414,607 | 633.5M |
| 导入提取 | `corpus/imported-20261103/pretrain.jsonl` | 312,398 | 67.1M |
| OCR 回灌 | `corpus/ocr-20261105/pretrain.jsonl` | 726,906 | 257.9M |
| 合并(精确去重) | `corpus/merged-20261105/pretrain.jsonl` | 4,436,759 | 952.9M |
| **合并(MinHash 后,建议基座)** | `corpus/merged-20261105/pretrain.minhash-dedup.jsonl` | **4,342,266** | **930.7M** |
| **P0 清洗(OCR 低质过滤)** | `corpus/merged-20261105/pretrain.clean.jsonl` | **4,331,781** | **928.5M** |

- MinHash：5-gram、64 签名、Jaccard≥0.8，删除 94,493 条(2.13%)；
- 统计：`runs/2026-11-05-token-count-minhash.json`、`manifests/minhash-stats.json`；
- 审计：`runs/2026-11-05-corpus-audit.json`。
- W3 清洗：`scripts/53_clean_corpus.py`，OCR<0.40 删 10,484 条、目录 1 条，共删 10,485 条；
  输出 `pretrain.clean.jsonl`（6.3G），统计 `manifests/clean-stats.json`，token `runs/2026-11-07-token-count-clean.json`。

### 1.3 OCR

- 原始 449 本：**449/449 完成，177,967 页**；
- 导入 1,432 本：**1,423/1,432 完成，377,502/377,590 页**；
- 不可处理 11 本：`runs/2026-11-05-ocr-unprocessable.json`
  - 9 本 PDF 损坏/空文件；
  - 2 本加密，共 88 页。
- 输出：`corpus/ocr-20261102/gpu{2,3}/`、`corpus/ocr-imported-20261103/`；
- 回灌暂存：`corpus/ocr-staging-20261105/{original,imported}/`；
- 校验：`runs/2026-11-05-ocr-verify.json`、`...-original.json`。

### 1.4 自有 verified 数据（W2）

- `corpus/verified-20261107/`：manifest **179 行**（工作副本 + `esml-repos` 9 个 canonical 仓库 + 80 个 canonical 书稿目录；跳过 dirty 的 `esml-engine-julia` 和归档库）；
- **415 条 execution-verified 轨迹**：`verify_solve` 335 条 + `fix_check` 80 条；
  `trajectories-all.jsonl`；train/val **380/35**；`<=8000` 字符 **325 条**；
- 引擎 **ESML v1.9.3**，运行副本 `ai4ellm/tools/esml-rust/`；原仓库只读，不写别人的工作树；
- 统计：`rust-engine-checks.jsonl`（672 examples，478 ok）、`rust-engine-solves.jsonl`（440 tested，348 converged）、`trajectory-all-stats.json`；
- fix 变异目前以删 `name` 属性为主；下一步补 unit/schema/结构错误和真实 negative cases。
- W2 实际入库：`books/books.jsonl`（75 本 / 1,764 文件 / **9,619 chunks / 12.7M 字符**）；
  `gates/`（7,611 result 文件 / **1,038 cases，639 PASS / 399 FAIL**，829 case 可映射本地模型）。
- 书稿加工：**9,497 chunks / 6.75M tokens**（正文 6,665、混合 2,211、代码 621）；
  `books/books-clean.jsonl` 24M，`books/books-code.jsonl` 7.2M（2,832 条）。

## 2. 方法与脚本

### 2.1 源书统一

```bash
.venv/bin/python scripts/44_build_merged_books.py
```
按 `batch__stem` 建硬链接，join rename_plan 的 sha256/分类/作者/年份；不移动原文件。

### 2.2 OCR（已完成）

- 队列：`37_ocr_queue_imported.py`；
- 单/多 shard：`25_ocr_batch.py`、`39_start_ocr_imported_host.sh`、`40_start_ocr_imported_shards.sh`；
- 校验：`42_ocr_verify.py`（支持 `--dirs` 指定 gpu2,gpu3）；
- 收尾补页：`43_finish_imported_ocr.sh`；
- 损坏/加密页现在会记录后跳过，不会让 worker 退出（25 已修）。

### 2.3 OCR 回灌 + 合并

```bash
.venv/bin/python scripts/45_ocr_stage.py          # 去页标记/页眉页脚/断行
cd ~/ai4ellm-remote/corpus_pipeline
~/ai4ellm/.venv/bin/python main.py --config ~/ai4ellm/configs/corpus_ocr.yaml
.venv/bin/python scripts/46_merge_corpora.py      # OCR 优先 + 全局精确 hash
.venv/bin/python scripts/47_count_tokens_file.py  # token
.venv/bin/python scripts/49_minhash_dedup.py --workers 32 --threshold 0.8 --write-filtered
```

合并规则：有 OCR 的书丢弃直接提取记录；OCR chunk 去 `# 文件名` 前缀；补 `source_batch/ocr/book_id/category`。

### 2.4 公式/表格/图结构识别

- 单页探针：`10_structure_probe.py`；
- pilot：`50_structure_pilot.py`（10 本核心书 × 10 页 = 100 页）；
- 全量：`51_structure_full.py`（按书分片，逐页，`.done` 断点）。

pilot 结果：100 页 0 错误，2.7 秒/页，1,261 公式、22 表格；LaTeX/表格 HTML/图区裁图均可用。

全量输出布局：
```text
corpus/structured-full-20261105/<book_id>/p<page>.done
corpus/structured-full-20261105/<book_id>/p<page>_0/<page>/<page>.md
corpus/structured-full-20261105/<book_id>/p<page>_0/<page>/<page>_res.json
corpus/structured-full-20261105/<book_id>/p<page>_0/<page>/imgs/*.jpg
```

## 3. 当前运行任务（断电后恢复）

### 3.1 全量结构识别（正在跑，GPU2/GPU3）

- worker0：GPU2，shard 0/2；worker1：GPU3，shard 1/2；
- 输出：`corpus/structured-full-20261105/`；
- 日志：`runs/2026-11-05-structure-full-s{0,1}.log`；
- 进度：`find ... -name '*.done' | wc -l`；总计 555,471 页；
- 2026-11-08 02:05 UTC 已完成 **189,868 / 555,471 页（34.18%）**，43G，~0.84 页/s，ETA ~5.0 天；
- 已提取 **公式 472,552 / 表格 30,532 / image 83,018 + chart 30,177 / imgs 裁剪 638,453**；公式基础合法 96.97%、表空单元格 20.43%、图题配对 90.97%；详见 `runs/2026-11-05-structure-full-STATUS.md`；
- 结构 QC/索引（脚本 `58`）：184,871 页、公式 459,155（基础合法 96.96%）、表 29,865（空单元格 20.6%）、图 110,293（图题配对 90.9%）；输出 `corpus/structured-index-20261107/`；
- 恢复脚本：`scripts/52_resume_after_reboot.sh`（检测已在跑则不重复启动）。

手动恢复命令：
```bash
cd ~/ai4ellm
CUDA_VISIBLE_DEVICES=2 setsid nohup .venv-paddle/bin/python scripts/51_structure_full.py \
  --shard-index 0 --num-shards 2 --out ~/corpus/structured-full-20261105 \
  >> runs/2026-11-05-structure-full-s0.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=3 setsid nohup .venv-paddle/bin/python scripts/51_structure_full.py \
  --shard-index 1 --num-shards 2 --out ~/corpus/structured-full-20261105 \
  >> runs/2026-11-05-structure-full-s1.log 2>&1 < /dev/null &
```

### 3.2 测试 vLLM（已停，需要时再起）

GPU2 现在给结构识别用；Bench 基线需要时再起：

```bash
ssh -i ~/.ssh/id_ed25519.mingtaoli root@localhost 'docker run -d --name ai4ellm-vllm-test \
  --gpus "\"device=2\"" -p 127.0.0.1:18112:8120 \
  -e VLLM_MODEL_PATH=/models/llm/Qwen3.8-27B-AWQ-INT4 -e VLLM_PORT=8120 \
  -e VLLM_MAX_LEN=16384 -e VLLM_GPU_MEM=0.85 -e VLLM_ARGS="--enforce-eager" \
  -v /data/models:/models:ro -v /data/models/.cache/vllm:/root/.cache/vllm:rw \
  -v /data/models/.cache/flashinfer:/root/.cache/flashinfer:rw aigc-vllm:cu134'
```
- 必须加 `--enforce-eager`，否则 CUDA graph profile 会 OOM；
- 调用时 `chat_template_kwargs: {"enable_thinking": false}`，否则会耗 token 在 thinking 上；
- 只绑 127.0.0.1，不设 api key（默认 not-needed）。

### 3.3 训练

**DCU（zzeshell）— 当前主训练线，8 卡 smoke 已通过**
- 访问：`ssh -i ~/.ssh/scnet_acaopezkvg -p 65032 acaopezkvg@zzeshell.scnet.cn`；
- 分区 `hx1hdnormal01`，`--gres=dcu:8`，单节点 8×BW1000 68.7GB / 400G 互联；
- 镜像：`/tmp/qwen3.8_27b.sandbox`（在 zz-login01，39G；DTK 26.04 + torch 2.10 + triton 3.5）；
- 依赖：`~/ai4ellm-dcu/flalibs`（FLA 0.6.0，已验证 gfx936 可用）、`~/ai4ellm-dcu/trainlibs`（transformers 5.8.1 + peft 0.21.2 + accelerate 1.15.0）；
- 模型：`/public/home/acaopezkvg/models/Qwen3.8-27B-bf16`（18 shards，55.56GB）；
- Job 1058485：8 卡 DDP + bf16 LoRA，10 步，loss 3.51→2.41，**60.8GB/卡**，~141 tok/s/rank（短 chunk，聚合 ~1.1k tok/s），checkpoint 在 `~/ai4ellm-dcu/outputs/lora-smoke/`；
- Job 1058533：满 1024-token 3 步测试，**~550 tok/s/rank（聚合 ~4.4k tok/s）**，**62.9GB/卡**，`TRAIN_RC=0`；seq 2048 需实测/FSDP；
- 恢复：`cd ~/scnet-test && sbatch dcu_lora_ddp.slurm`（详见 `notes/dcu-zzeshell-20261107.md`）。
- **SFT v1（2026-11-11）**：Job 1092437，`sft_v1_dcu.slurm` + `configs/sft_v1_dcu.json`，
  数据 `data/sft-20261111/train-2048.jsonl`（309 条 / 293k tokens），seq 2048，8 卡 DDP；
  数据集构建与去污染见 `notes/sft-v1-20261111.md`。
- 路线：**训练走 Slurm**；K8s 暂缓，后续仅用于部署（1×DCU + 32–64GiB 主机内存 + 8–16 CPU，27B INT8）。

**A800（备胎）**
- 环境：`/work/home/ai4energy/ai4ellm/envs/a800`（torch 2.5.1+cu121、transformers 5.8.1）；模型 54G 已下完；
- bf16 LoRA 单卡可跑，但缺 FLA 快路径；FLA 0.3.1 需 GCC 9 修 `stdatomic.h`，尚未重跑；
- 4bit 被 bitsandbytes/glibc 2.17 卡住；计算任务按 owner 要求暂停；
- 恢复：`notes/a800-training-20261107.md`。

- 本地 bf16 基座：`/data/models/llm/Qwen3.8-27B-bf16`（52G、18 shards）；
- 计划：`notes/plan-next-20261105.md`。

## 4. 已知问题

- OCR 公式会退化成字符碎片；结构化只对核心书/高价值页做；
- 表格 HTML 复杂表可能空单元格；建议全量跑完后做“空单元格比例”质检；
- 公式 LaTeX 有 OCR 误读（α→a、`F e` 空格）；
- 图区已裁图，尚未做多模态图注；
- 合并语料为去重前/后两版，训练用 `pretrain.minhash-dedup.jsonl`；
- 05 标准库（148k PDF/209G）尚未入库；99 类目未筛；
- 许可：教材/标准内部使用；ESML 专有。

## 5. 下一步

1. ESML-Bench v0：**30 题 / 4 类 / 6 hidden 已生成**（held-out，不污染训练）；runner/scorer 自测 reference **30/30**；base AWQ 基线待模型服务恢复；
2. 自有 ESML/MDHX 数据入库 + 可执行轨迹；
3. 语料 P0：去污染、OCR<0.40、taxonomy；
4. 全量结构跑完后质检 + 重点书表格 300 DPI 二次 pass；
5. DCU 8 卡 SFT：先接自有 ESML/MDHX 轨迹；再试 seq 2048 / 多节点 16 卡；A800 保留单卡备胎。
