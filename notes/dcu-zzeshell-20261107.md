# 海光 DCU（zzeshell）训练路线 — 2026-11-07

> 结论：DCU 可用、卡多、已有 Qwen3.8-27B 推理先例；训练值得做 bounded spike。
> 关键风险：生态（bitsandbytes/FLA/FSDP）和单卡速度；先用 DDP + bf16 LoRA 绕开 4bit。

## 1. 访问（第三个 key）

| 项 | 值 |
|---|---|
| 地址 | `zzeshell.scnet.cn:65032` |
| 用户 | `acaopezkvg` |
| 私钥 | `~/.ssh/scnet_acaopezkvg`（RSA，有效期到 **2026-12-05 09:53**） |
| 登录节点 | `zz-login01` / `zz-login02`（负载均衡，`/tmp` 不共享） |
| 共享家 | `/public/home/acaopezkvg`（450G，当前 ~108G 用） |
| 分区 | `hx1hdnormal01` |
| GRES | `dcu:Hygon:8(S:0-7)`，每节点 8 张 **BW1000，68.7GB**，gfx936 |
| QOS | 每作业至少 `--gres=dcu:1` |
| 互联 | 节点内 DCU 间 400G |

```bash
ssh -i ~/.ssh/scnet_acaopezkvg -p 65032 acaopezkvg@zzeshell.scnet.cn
# 计算节点从 zz-login01 取 sandbox（/tmp 仅 login01 有完整副本）
```

## 2. 现成镜像（vLLM 推理已验证）

- sandbox：`/tmp/qwen3.8_27b.sandbox`（**在 zz-login01**，39G，完整）
- 共享半成品：`/public/home/acaopezkvg/scnet-test/images/qwen3.8_27b.sandbox`（同步中/不完整，勿直接用）
- 镜像内含：Python 3.10.12、torch **2.10.0**、transformers 5.5.0、peft 0.20.0、accelerate 1.14.0、triton **3.5.0**、vLLM 0.21.0+das.dtk2604、datasets 4.8.4
- 缺：bitsandbytes、deepspeed、fla（已另装）
- 启动方式（vLLM 脚本已验证）：
  `apptainer exec --rocm --bind /opt/hyhal:/opt/hyhal <sandbox> ...`
  - 计算节点先 `tar` 从 `zz-login01:/tmp` 拷到本地 `/tmp`（39G，约 3m18s）
  - `WARNING: Could not find any rocm files on this host!` 是正常提示；torch.cuda 可用

## 3. 1 卡训练 probe（Job 1058374，PASS）

| 项 | 结果 |
|---|---|
| 设备 | BW，68.7GB，cc 9.3 |
| torch | 2.10.0，cuda_available=True |
| bf16 4096² matmul+backward | 2.83s，grad finite |
| 3 步 MLP 训练 | loss 0.0384 → 0.0278 → 0.0197 |
| RCCL | `nccl` 可用（单进程需 MASTER_ADDR，torchrun 会设） |
| 镜像自带 | peft 0.20.0 / accelerate 1.14.0 / transformers 5.5.0 |

## 4. FLA 尝试

- 目标：Qwen3.5 线性注意力（GatedDeltaNet）走 FLA 快路径，避免 A800 上的 ~4 tok/s 慢路径。
- 已装到独立 target（不污染镜像）：
  - `/public/home/acaopezkvg/ai4ellm-dcu/flalibs`: `fla-core==0.6.0`, `flash-linear-attention==0.6.0`, `einops`
  - `/public/home/acaopezkvg/ai4ellm-dcu/trainlibs`: `peft==0.21.2`, `accelerate==1.15.0`, `transformers==5.8.1`（`--no-deps`）
- FLA 0.6.0 要求 torch≥2.7 / triton≥3.3；镜像 torch 2.10 + triton 3.5 满足。
- Job **1058408**（1 DCU）正在验证 `chunk_gated_delta_rule` 前向/反向 + TF 5.8.1/PEFT 导入。
- 若 kernel 在 gfx936 上失败：训练先不用 flalibs（走 PyTorch 回退），或只把 FLA 用在可用部分。

## 5. 训练方案：8 卡 DDP + bf16 LoRA（首选）

不依赖 bitsandbytes，绕开 DCU 最薄弱的 4bit 生态：

- 每卡完整 27B bf16 权重 **54GB**；LoRA r=32（约 233M 可训练参数，0.47GB）+ AdamW 状态 ~1.9GB + 梯度检查点激活 ≈ **58–61GB < 68.7GB**。
- DDP 只同步 LoRA 梯度（很小），400G 互联足够；比 FSDP 少兼容性坑。
- 若 OOM：降 seq 到 512，或改 FSDP（权重分片 ~7GB/卡）。
- 脚本：`~/scnet-test/train_lora_ddp_dcu.py`；config `~/scnet-test/configs/dcu_lora_smoke.json`
- 数据：`~/scnet-test/data/smoke_text.jsonl`（4.2M，5000 条）
- Slurm：`~/scnet-test/dcu_lora_ddp.slurm`（`--gres=dcu:8`，2h）
- 启动：
  ```bash
  cd ~/scnet-test && sbatch dcu_lora_ddp.slurm
  ```
- 训练时 `PYTHONPATH=/libs/flalibs:/libs/trainlibs`（flalibs 仅在 kernel 验证通过后加）。

## 6. 27B bf16 权重

- 共享目录只有 INT8：`/public/SothisAI/Qwen3.8-27B-Channel-INT8-w8a8`，**不能用于 LoRA 训练**。
- 正在从 hf-mirror 下载 bf16 到：
  `/public/home/acaopezkvg/models/Qwen3.8-27B-bf16`（18 分片，54G，3 路并行）
- 下载脚本：`~/scnet-test/download_qwen38_zz.sh`；日志 `~/scnet-test/logs/model-download.log`

## 7. 8 卡 smoke 实测（PASS，2026-11-07 16:36–16:47，Job 1058485）

- 节点 `a01r4n15`，`--gres=dcu:8`，`AllocTRES=...,gres/dcu=8`
- 8 进程 DDP + bf16 LoRA，`model_load_s=184.4`，每卡 **60.8GB / 68.7GB**
- 10 步完成，`TRAIN_RC=0`，elapsed **304.1s**，无 OOM
- checkpoint-5 / checkpoint-10：各 **910MB**（adapter 891MB fp32 + tokenizer）

| step | loss | 累计 tokens | tokens/s（单 rank 累计） |
|---|---|---|---|
| 1 | 3.5108 | 2,246 | 13.1（含 Triton 编译） |
| 2 | 3.0173 | 4,074 | 21.8 |
| 3 | 1.7744 | 6,399 | 31.9 |
| 4 | 2.3713 | 8,349 | 38.9 |
| 5 | 2.1207 | 9,730 | 42.6 |
| 6 | 2.2238 | 11,356 | 46.4 |
| 7 | 1.9114 | 12,910 | 49.9 |
| 8 | 3.4281 | 14,324 | 52.4 |
| 9 | 2.4727 | 15,928 | 55.4 |
| 10 | 2.4111 | 17,913 | 59.4 |

末段差分约 **141 tokens/s/rank**，8 卡聚合约 **1,130 tokens/s**。累计值含首步编译，稳态看差分。

### 1024 满长测试（Job 1058533，PASS）

- 数据：300 条合成 1024-token 样本；3 步；`find_unused_parameters=False`；Triton cache 写到 `/out/.triton-cache`
- 每步每 rank 8192 tokens（8 micro × 1024）
- 累计 tokens/s：46.3 → 85.6 → 119.1；差分稳态 **~550 tokens/s/rank**，8 卡聚合 **~4.4k tokens/s**
- 显存 **62.9GB / 68.7GB**，`TRAIN_RC=0`
- 结论：短 chunk 的 141 tok/s 主要被每步固定开销拉低；满 1024 长约 **4×**。seq 2048 预计接近/超过 68.7GB，需实测或 FSDP。

### 第一次失败与修复

- 第一次 Job 1058450 在 `torch.cuda.set_device(local_rank)` 报 `HIP error: invalid device ordinal`。
- 根因：容器里 `torch.cuda.device_count()=1`（`HIP_VISIBLE_DEVICES` 被镜像/环境限制为 0），不是模型/显存问题。
- 修复：在容器内显式设置
  `HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`、`CUDA_VISIBLE_DEVICES`、`ROCR_VISIBLE_DEVICES`。
- 修复后 preflight 输出 `torch 2.10.0 tf 5.8.1 cuda True 8`。

### 调度注意

- 8 卡作业即使分区有空闲整节点，也可能短时间 `PENDING (Priority)`（backfill/优先级），不是配额限制。
- 不要同时提交多个 2/4/8 卡 probe 抢资源；主作业会等到整节点后启动。
- 单卡作业可塞进 mix 节点，启动很快；但 27B 训练需要整节点 8 卡（或 FSDP 分片）。

## 8. 待办 / 判据

1. ~~FLA kernel 结果（1058408）~~：已通过，训练带 `flalibs`。
2. ~~8 卡 DDP 27B smoke~~：已通过（1058485，10 步，60.8GB，~141 tok/s/rank）。
3. 下一步优化：
   - `find_unused_parameters=False`（DDP 已提示没有 unused params，可省一次 autograd 遍历）
   - `TRITON_CACHE_DIR=/tmp/triton-cache-$RANK`（镜像内 Triton 缓存只读，现在每步可能重编译）
   - 预 tokenize 数据 / `num_workers>0`，减少每步 CPU tokenization
   - seq 2048 试显存（1024 已用 60.8G，2048 可能到 64–66G；4096 预计 OOM）
   - 多节点 2×8 / 4×8 DDP（先试 2 节点，400G 互联）
4. 接 ESML/MDHX SFT 数据，做正式训练；按 1.1k tok/s 聚合估算：100M tokens ≈ 25h（8 卡）。
5. 保留 A800 单卡 QLoRA 作为备胎（FLA 需 GCC 9 修复 `stdatomic.h`）。

## 8. 路线决定（2026-11-07）

- **训练统一走 Slurm**：8×DCU 整节点、400G 互联、237–510GB 主机内存；已验证 8 卡 DDP。
- **K8s 暂缓**：后续只用于推理部署，不用于 27B 训练；部署按 **1×DCU + 32–64GiB 主机内存 + 8–16 CPU** 申请（27B INT8 单卡约 35GB 显存）。
- 不在 K8s 1 卡 pod / 1GiB 内存规格上尝试 27B。

## 9. 注意

- key 2026-12-05 到期；到期前在 SCNet 控制台重新生成。
- `zzeshell` 是负载均衡：需要 `/tmp` 里的 sandbox 时，先 `ssh zz-login01` 确认。
- 不要 `rm -rf`；sandbox/模型都按新目录存放。
- 共享 home 有 450G 配额，注意 39G sandbox + 54G 模型 + checkpoint。
