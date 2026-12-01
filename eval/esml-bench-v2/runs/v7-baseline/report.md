# ESML-Bench v2 首轮基线评测与诊断报告（`v7`）

## 一、评测概览与端点状态

- **基准套件**：`ESML-Bench v2`（全量 **30 环境 × 6 题 = 180 题**，SCHEMA v3.1；全量题面隐私违规审计 `0/180`）
- **核心评测子集（`core30`）**：**30 / 30 题**（`S1`–`S30` 每环境 1 道核心代表题，100% 覆盖国家能源局 **8 大领域**、3 档难度与 9 类任务形态）
- **被测模型**：`qwen3.8-27b-energy-cpt-sft`（`:18125` 在线双适配器服务，`max_tokens=1200`, `temperature=0.0`, `workers=1` 顺序流式请求）
- **基座对照端点（`:18120`）**：返回 `HTTP 401`（遵照安全红线仅尝试 `Bearer not-needed`，未读取任何密钥文件，已干净跳过）
- **零隐私/甲方防泄露硬门控**：全部模型输出经 `audit_text_violations()` 逐题扫描，违规总数 **`0`**（通过率 **100.0%**）

## 二、核心总体指标汇总

| 评测模式 | 题目数 | 综合均分 (`0-100`) | 达标率 (`>=60` 且语法 `>=40`) | 格式契约 (`20%`) | 可执行语法 (`25%`) | 物理与规则 (`55%`) | 隐私门控违规 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Direct `v7`** (`core30`) | 30 | **76.56** | **24/30 (80.0%)** | 78.93 | 72.69 | 77.45 | 0 |
| **RAG + `v7`** (`:18113` 检索增强) | 8 | **79.52** | **6/8 (75.0%)** | 64.25 | 71.18 | 88.86 | 0 |

> **同题配对对比（`n = 8` 题）**：Direct `v7` 均分 `73.79` vs RAG + `v7` 均分 `79.52` （`Δ = +5.73`；物理与规则分 `77.5` -> `88.86`，`Δ = +11.36`；可执行语法分 `61.25` -> `71.18`，`Δ = +9.93`）。

## 三、按国家能源局（NEA）8 大领域细分表现（Direct `v7`）

| NEA 领域 | 题数 | 综合均分 | 可执行语法均分 | 物理与规则均分 | 达标数 (`>=60`) | 达标率 |
|---|---:|---:|---:|---:|---:|---:|
| 新能源 | 4 | 75.98 | 62.5 | 81.82 | 3/4 | 75.0% |
| 核电领域 | 3 | 86.73 | 100.0 | 78.3 | 3/3 | 100.0% |
| 水电领域 | 4 | 75.78 | 69.38 | 80.15 | 3/4 | 75.0% |
| 油气/冶金化工领域 | 5 | 76.36 | 60.0 | 83.42 | 3/5 | 60.0% |
| 火电领域 | 4 | 68.34 | 62.66 | 69.68 | 3/4 | 75.0% |
| 煤炭/煤化工领域 | 4 | 73.56 | 66.88 | 76.08 | 3/4 | 75.0% |
| 电网领域 | 3 | 79.78 | 78.33 | 80.35 | 3/3 | 100.0% |
| 能源新业态 | 3 | 80.25 | 100.0 | 66.51 | 3/3 | 100.0% |

## 四、按难度档位（`difficulty`）与可交付性（`deliverability`）细分

| 维度分类 | 题数 | 综合均分 | 可执行语法均分 | 物理与规则均分 | 达标数 (`>=60`) | 达标率 |
|---|---:|---:|---:|---:|---:|---:|
| 难度：`easy` | 7 | 73.72 | 71.43 | 73.15 | 5/7 | 71.43% |
| 难度：`medium` | 16 | 78.15 | 72.66 | 80.41 | 13/16 | 81.25% |
| 难度：`hard` | 7 | 75.75 | 74.02 | 74.99 | 6/7 | 85.71% |
| 可交付性：`oss_proxy_needs_commercial_for_prod` | 5 | 89.12 | 100.0 | 83.12 | 5/5 | 100.0% |
| 可交付性：`ready_now_oss` | 25 | 74.04 | 67.22 | 76.31 | 19/25 | 76.0% |

## 五、按任务形态（`task_type`）细分表现

| 任务形态 | 题数 | 综合均分 | 可执行语法均分 | 物理与规则均分 | 达标数 (`>=60`) | 达标率 |
|---|---:|---:|---:|---:|---:|---:|
| `audit` | 3 | 82.96 | 89.17 | 76.37 | 3/3 | 100.0% |
| `compilation` | 1 | 56.39 | 0.0 | 73.43 | 0/1 | 0.0% |
| `control` | 5 | 68.08 | 53.5 | 78.08 | 3/5 | 60.0% |
| `data_extraction` | 1 | 64.24 | 100.0 | 49.53 | 1/1 | 100.0% |
| `debugging` | 5 | 65.6 | 40.0 | 82.63 | 2/5 | 40.0% |
| `diagnosis` | 1 | 86.5 | 100.0 | 75.45 | 1/1 | 100.0% |
| `modeling` | 3 | 86.46 | 85.83 | 86.67 | 3/3 | 100.0% |
| `optimization` | 9 | 82.64 | 87.57 | 76.51 | 9/9 | 100.0% |
| `orchestration` | 2 | 84.54 | 100.0 | 71.9 | 2/2 | 100.0% |

## 六、30 环境逐题评测明细（`S1`–`S30`）

| 环境 | 任务 ID | NEA 领域 | 难度 | 类型 | 综合分 | 格式 | 语法 | 物理规则 | 状态 | 耗时(s) |
|---|---|---|---|---|---:|---:|---:|---:|---|---:|
| `S1` | `esml-01-bipartite-scc-dof-fix` | 新能源 | `easy` | `debugging` | **43.4** | 7.0 | 0.0 | 76.37 | `below_threshold` | 172.32 |
| `S2` | `mat-02-qe-scf-magnetism-fix` | 煤炭/煤化工领域 | `medium` | `debugging` | **80.42** | 60.0 | 100.0 | 78.95 | `succeeded` | 71.15 |
| `S3` | `elec-05-hx-fouling-condensation-cfd` | 油气/冶金化工领域 | `easy` | `diagnosis` | **86.5** | 100.0 | 100.0 | 75.45 | `succeeded` | 85.93 |
| `S4` | `llm-02-tender-spec-struct-extract` | 火电领域 | `easy` | `data_extraction` | **64.24** | 60.0 | 100.0 | 49.53 | `succeeded` | 53.6 |
| `S5` | `cua-04-jupyter-nb-ci-selfheal` | 核电领域 | `medium` | `debugging` | **83.43** | 80.0 | 100.0 | 77.14 | `succeeded` | 71.84 |
| `S6` | `air-02-vfd-ai-group-0092-opt` | 油气/冶金化工领域 | `medium` | `optimization` | **85.84** | 100.0 | 100.0 | 74.26 | `succeeded` | 83.8 |
| `S7` | `ies-04-hydro-pv-wind-nsga2-sizing` | 水电领域 | `medium` | `modeling` | **87.15** | 100.0 | 90.0 | 81.19 | `succeeded` | 93.59 |
| `S8` | `p2x-01-hen-pinch-composite-synth` | 油气/冶金化工领域 | `easy` | `modeling` | **97.11** | 100.0 | 100.0 | 94.75 | `succeeded` | 134.87 |
| `S9` | `mkt-02-doc136-spot-mediumterm-bess` | 能源新业态 | `hard` | `optimization` | **73.33** | 100.0 | 100.0 | 51.5 | `succeeded` | 55.29 |
| `S10` | `ems-06-mcp-11tools-guardrail-dispatch` | 能源新业态 | `easy` | `orchestration` | **84.31** | 100.0 | 100.0 | 71.48 | `succeeded` | 132.02 |
| `S11` | `carb-04-eu-rfnbo-cbam-hourly-gate` | 煤炭/煤化工领域 | `hard` | `audit` | **78.02** | 80.0 | 67.5 | 82.08 | `succeeded` | 104.57 |
| `S12` | `mm-06-multiversion-spec-diff-audit` | 核电领域 | `medium` | `audit` | **86.81** | 100.0 | 100.0 | 76.02 | `succeeded` | 84.81 |
| `S13` | `boiler-01-600mw-init-convergence-fix` | 火电领域 | `medium` | `debugging` | **58.91** | 47.0 | 0.0 | 90.02 | `below_threshold` | 182.5 |
| `S14` | `pde-02-waterhammer-moc-hydro-pipe` | 水电领域 | `hard` | `optimization` | **83.76** | 60.0 | 100.0 | 85.01 | `succeeded` | 59.69 |
| `S15` | `dsl-01-sicp-symbolic-ast-closure` | 煤炭/煤化工领域 | `easy` | `compilation` | **56.39** | 80.0 | 0.0 | 73.43 | `below_threshold` | 145.41 |
| `S16` | `hpc-01-heterogeneous-qos-gres-routing` | 新能源 | `medium` | `orchestration` | **84.77** | 100.0 | 100.0 | 72.31 | `succeeded` | 79.05 |
| `S17` | `base-01-slsqp-wake-yaw` | 新能源 | `medium` | `optimization` | **80.02** | 100.0 | 50.0 | 86.4 | `succeeded` | 145.2 |
| `S18` | `nuc-01-phreeqc-secondary-waterchem` | 核电领域 | `medium` | `optimization` | **89.96** | 100.0 | 100.0 | 81.75 | `succeeded` | 103.15 |
| `S19` | `wat-01-bsm1-asm1-aeration-ctrl` | 水电领域 | `medium` | `control` | **47.23** | 27.0 | 0.0 | 76.06 | `below_threshold` | 175.52 |
| `S20` | `conv-01-sofc-bilayer-leakage-opt` | 新能源 | `medium` | `optimization` | **95.72** | 100.0 | 100.0 | 92.21 | `succeeded` | 149.0 |
| `S21` | `dc-01-pue-sobol-sensitivity` | 电网领域 | `easy` | `audit` | **84.06** | 100.0 | 100.0 | 71.01 | `succeeded` | 92.97 |
| `S22` | `emt-02-hybrid-storage-bms-sc-ems` | 电网领域 | `medium` | `control` | **80.16** | 80.0 | 67.5 | 85.98 | `succeeded` | 139.25 |
| `S23` | `decarb-04-gaslib-2607-steady-flow` | 油气/冶金化工领域 | `hard` | `debugging` | **61.86** | 60.0 | 0.0 | 90.65 | `below_threshold` | 25.06 |
| `S24` | `hydro-02-pumped-storage-agc-mode` | 水电领域 | `medium` | `optimization` | **84.96** | 100.0 | 87.5 | 78.33 | `succeeded` | 109.88 |
| `S25` | `apc-01-pid-chattering-alarm-tuning` | 煤炭/煤化工领域 | `medium` | `control` | **79.41** | 80.0 | 100.0 | 69.84 | `succeeded` | 79.02 |
| `S26` | `lfb-01-icrfb-polarization-eff-fit` | 电网领域 | `medium` | `modeling` | **75.11** | 60.0 | 67.5 | 84.07 | `succeeded` | 71.48 |
| `S27` | `chem-04-gas-coal-peak-shaving-carbon` | 火电领域 | `hard` | `optimization` | **77.04** | 100.0 | 100.0 | 58.25 | `succeeded` | 92.67 |
| `S28` | `proc-04-compressor-igv-bov-smooth-ctrl` | 油气/冶金化工领域 | `medium` | `control` | **50.48** | 27.0 | 0.0 | 81.97 | `below_threshold` | 185.82 |
| `S29` | `hvac-02-ppo-co2-latent-dr-ctrl` | 能源新业态 | `hard` | `control` | **83.1** | 80.0 | 100.0 | 76.55 | `succeeded` | 70.87 |
| `S30` | `scwg-02-cfb-extraction-co2-retrofit` | 火电领域 | `hard` | `optimization` | **73.16** | 80.0 | 50.62 | 80.91 | `succeeded` | 79.32 |

## 七、诊断归因与 `v8` 迭代改进建议

1. **高分优势场景（Top-5）**：`p2x-01-hen-pinch-composite-synth` (97.11)、`conv-01-sofc-bilayer-leakage-opt` (95.72)、`nuc-01-phreeqc-secondary-waterchem` (89.96)、`ies-04-hydro-pv-wind-nsga2-sizing` (87.15)、`mm-06-multiversion-spec-diff-audit` (86.81)——在机理清晰的方程推导、Python/JSON 结构化输出与单域守恒约束任务上表现稳健。
2. **薄弱失分瓶颈（Bottom-5）**：`esml-01-bipartite-scc-dof-fix` (43.4)、`wat-01-bsm1-asm1-aeration-ctrl` (47.23)、`proc-04-compressor-igv-bov-smooth-ctrl` (50.48)、`dsl-01-sicp-symbolic-ast-closure` (56.39)、`boiler-01-600mw-init-convergence-fix` (58.91)。
3. **细粒度错误模式统计**：
   - 代码块未闭合（受单轮 `max_tokens=1200` 预算截断影响）：**4/30 题**；
   - 可执行语法未达门限（`< 40.0`，如缺少目标格式围栏或复杂 XML/ESML 静态校验报错）：**6/30 题**；
   - 隐蔽工程边界遗漏：部分 `hard` 级多市场/多相流耦合任务在定量容差锚点与特定标准（如 PHREEQC 高温离解度、超临界高压物性、双抽汽可行域多边形）上仍有提升空间。
4. **后续优化路线**：（1）在多轮工具闭环评测中接入容器内 `esml check` / `pytest` 编译器反馈自愈；（2）针对多文件交付契约强化紧凑模块化生成训练，降低长代码截断率。
