# library/domains — 分领域模型库（库组织体系）

## 章程（2026-09-09）
- **只收「必要 + 共性」的领域资产**：同一领域内人人复用的可仿 component（叶 + 复合）、
  连接口 PortType、边界源/汇（Source/Sink）。
- **一般意义上的通用件/引擎工具不进库**（不收录域中立 blocks/工具；那是引擎/框架职责）。
- 库只放 component；system/任务/用例是消费方（examples/…），不进库。
- 坐标 `ai4ecom.esml.<domain>:<artifact>:<version>`；顶层 `library/registry.tsv` 登记。

## 现况
- 首个目标库 = **thermal 共性件**（待建/迁入单源：FixedT/Conductor/HeatCapacitor/Source/Sink + ThermalPort）。
- 已登记的领域坐标（单源，物理位置暂在 `esml-xml/stdlib/registry/…`，home 归位到
  `domains/<domain>/` 待逐步迁）：
  - `ai4ecom.esml.thermal:heat-elements`、`ai4ecom.esml.thermal:tclab`
  - `ai4ecom.esml.fluid:water-elements`
- `basic`（通用 Gain/Const 等域中立块）**已撤** → `archived/generic-basic`（不入库，违反章程）。
