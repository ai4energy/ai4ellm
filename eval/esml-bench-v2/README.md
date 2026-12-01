# ESML-Bench v2：全谱系 AI+能源工业场景评测集（30 环境 × 180 题）

**ESML-Bench v2** 是面向能源与动力工程全谱系构建的标准化、零泄密工业场景基准评测套件，严格遵循 **SCHEMA v3.1** 与 **《产业环境规格（V0.1）》** 规范：

- **规模与覆盖**：**30 个标准工业环境（`S1`–`S30`）× 6 题 = 180 道独立工程任务**
- **国家能源局（NEA）8 大领域 100% 全覆盖**：
  - `电网领域`（32 题）、`油气/冶金化工领域`（31 题）、`能源新业态`（29 题）、`新能源`（28 题）、`煤炭/煤化工领域`（25 题）、`火电领域`（16 题）、`水电领域`（10 题）、`核电领域`（9 题）
- **三档难度梯度**：`easy`（35 题）、`medium`（65 题）、`hard`（80 题）
- **九类任务形态**：`optimization`（47）、`modeling`（41）、`control`（29）、`audit`（21）、`debugging`（13）、`diagnosis`（10）、`compilation`（8）、`orchestration`（6）、`data_extraction`（5）
- **三层工程可交付性分级（`deliverability`）**：
  - `ready_now_oss`（98 题）：自有/开源 Linux CLI 全栈就绪闭环
  - `oss_proxy_needs_commercial_for_prod`（55 题）：开源机理闭环 + 生产签审可选商业互操作接口
  - `frontier_unsolved_even_with_commercial`（27 题）：受控缩尺代理评测 + `U1–U6` 前沿瓶颈声明

---

## 一、目录结构与防泄题隔离设计

```text
eval/esml-bench-v2/
├── README.md                  # 基准说明与判分规范文档
├── score_v2.py                # 确定性多维规则打分器（0-100 分制 + 零隐私泄露门控）
├── task-index.json            # 180 题全量元数据索引與领域/难度/类型统计
├── core30-index.json          # 30 环境分层核心基准子集（每环境 1 题，覆盖 30/30 环境与 8/8 NEA 领域）
├── tasks.jsonl                # 180 道公开题面单文件汇总（仅含公开字段，零参考路线泄露）
├── tasks/                     # 180 个独立公开任务规格 tasks/<task_id>.json
│   └── <task_id>.json         #   含 task_id, env_code, nea_domain, difficulty, task_type, deliverability, prompt
└── reference/                 # 180 个独立验证阶段参考基准 reference/<task_id>.json
    └── <task_id>.json         #   含 judge cases, scoring_basis, expert_solution_route, executable_checks
```

### 严格防泄题边界
- `tasks/*.json` 与 `tasks.jsonl` 中的 `prompt` 仅由 `title`、`capability_target`、`inputs_spec`、`physics_and_business_rules`（`R-01..R-NN`）与 `outputs_contract` 合成，**100% 剔除 `expert_solution_route`、`judge` 断言权重、`scoring_basis` 与 `failure_mode_tested`**。
- 全量 180 道题面与参考文件均通过全域脱敏红线审计（`audit_text_violations == 0`）。

---

## 二、确定性多维判分体系（`score_v2.py`，`0–100` 分制）

打分器严格采用可复现规则判分（相同输入恒得相同分数），由三项加权得分与一项一票否决安全门控组成：

1. **格式与交付物契约对齐（`format_contract`，权重 `20%`）**：
   - 核验 `outputs_contract.deliverables` 声明的目标文件名/路径覆盖率、对应格式代码块齐备度，以及代码块闭合完整性（拦截截断输出）。
2. **可执行语法与结构校验（`executable_syntax`，权重 `25%`）**：
   - **ESML**：调用 Rust `esml check --json` 与 XML 解析器执行静态语义及结构合法性检查；
   - **Python**：调用 `ast.parse` 并验证非空算子/函数实现（拦截 `pass`/`...` 空桩）；
   - **JSON / JSONL / YAML / CSV**：分别执行严格 `json.loads`、`yaml.safe_load`、`csv.reader` 行列一致性校验；
   - **Modelica / C++**：验证 `model ... equation ... end` 方程块平衡或 `g++ -fsyntax-only` 语法检查。
3. **物理守恒与业务规则对齐（`physics_and_rules`，权重 `55%`）**：
   - 逐条评估 `R-01..R-NN` 守恒方程/不等式量纲接地、标准依据锚点与专家解题关键物理特征（带防复读过滤），并按每题 `judge.cases` 权重与 `aggregate_rule`（`gate` / `weighted-mean` / `mean`）聚合。
4. **零隐私与甲方信息防泄露硬门控（`privacy_gate`，一票否决）**：
   - 对模型输出执行 `audit_text_violations()` 扫描；凡出现任何涉密实体、个人身份信息、密钥或内部路径，总分强制归零（`0.0`）。

---

## 三、快速运行命令

```bash
# 1. 运行打分器四类合成样本自检（专家合规解 / 纯文字泛谈 / 语法破损 / 隐私泄露门控）
python3 eval/esml-bench-v2/score_v2.py --self-test

# 2. 对已有模型响应 JSONL 离线打分
python3 eval/esml-bench-v2/score_v2.py \
  --responses runs/2026-12-01-bench-v2-v7/responses_direct_v7.jsonl \
  --out-json runs/2026-12-01-bench-v2-v7/scored_direct_v7.json \
  --tag direct-v7
```
