> Author: Mingtao Li <mingtao@xjtu.edu.cn>
# ESML library/ — 组件库（XML + 系统）

> Owner: ESML library curator, todo 50 (2026-08-28 → 2026-09-08)
> Reorg: 6 类重组 — 老的 `esml-xml/` + `esml/lib/` → 现在的 `library/`
> Current: `core/` (foundation) + `esml-xml/{curated,stdlib}/` + `water-network/` + `esml-libraries/` (archival)

`library/` 是 ESML 的 **组件库根目录**——活的（live）、可扩展、按域组织。
所有 ESML 模型（仿真 / 估计 / 敏感性 / 优化 / 控制 / 代理 / 验证）都从这里拉取组件定义。

```julia
# 入口路径（实际产物）
using ESML                                   # 真正的 package 入口 = src/ESML.jl
ESML.parse_document(path)                    # 单文件
ESML.parse_documents(paths; merge_strategy=:override)  # 多文件按 NNN-编号顺序合
ESML.discover_esml_files(dir)                # 自动 glob + 排序
```

---

## 1. 目录结构（实测 2026-09-08）

```
library/
├── README.md                       本文件 — 扩展指南
│
├── core/                           ESML 核心定义（types / units / xsd）── 不进严选
│   ├── esml-types.xml              957 unique <type>（v1+v2 合并）
│   ├── esml-units.xml              946 unique <unit>（v1+v2 合并）
│   └── xsd/                        v1 XSD Schema（13 个 .xsd + esml-v1.xsd 总入口）
│
├── esml-xml/                       主 XML 库（curated 严选 + stdlib canonical 载体）
│   ├── curated/                    严选正式库（owner 审核通过、可发布）
│   │   ├── README.md               curated 自体系说明（domain / 命名 / 多分派）
│   │   └── ai4energy/              ai4energy 标准库
│   │       ├── abstract-types.xml  抽象类型骨架（69 个；与 IR.jl 一致）
│   │       ├── registry.json       TypeRegistry — 引擎按坐标查 type
│   │       ├── manifest.json       总索引（域 / 类 / 系统 / 候选）
│   │       ├── models/             按域分目录（26 域：abstract type 壳 + 系统）
│   │       │   ├── thermal/        AbstractThermalModel（Boiler/HX/Volume）
│   │       │   ├── fluid/          AbstractFluidMachine（Pump/Turbine/Pipe/Valve）
│   │       │   ├── gas/            AbstractGasMachine（Compressor）
│   │       │   ├── electrical/     AbstractElectricalModel（Bus/Line/Gen/Load/Primitive/PowerElectronics）
│   │       │   ├── renewable/      AbstractRenewableModel（PV/Wind）
│   │       │   ├── storage/        AbstractStorageModel（Battery/Tank）
│   │       │   ├── control/        AbstractController（Control/Delay/MathBlock）
│   │       │   ├── instrumentation/ AbstractSensor（Sensor/WaterSensor）
│   │       │   ├── boundary/       AbstractBoundary（Source）
│   │       │   ├── wastewater/     AbstractBioreactor（ASM1/SecClar）
│   │       │   ├── properties/     AbstractPropertyFunction（Property）
│   │       │   ├── coupled/        多端耦合节点（Junction/Pipe/Pump/Reservoir/Demand/CouplingPort）
│   │       │   ├── combustion/     AbstractCombustionDevice（CombustionChamber）
│   │       │   ├── fluegas/        FlueGasComponent 系统壳
│   │       │   ├── multi-fluid/    MultiFluidComponent 系统壳
│   │       │   ├── nuclear/        AbstractNuclearCore 系统壳
│   │       │   ├── water-steam/    水/蒸汽系统壳（Volume/HX/Junction/WaterMachine/PressureLoss）
│   │       │   ├── water-solution/ 水溶液系统壳（Loop breaker / Ref / Sink / Source）
│   │       │   ├── water/          EPANET 水力节点（comp_pipe/comp_pump/...）
│   │       │   ├── chemical/       化工系统（ammonia_4bed / chemengsystem / multiscale_3scale / ...）
│   │       │   ├── hydrogen/       氢能系统（100mw_pem / sofc_chp / h2_chain_100MW / ...）
│   │       │   ├── datacenter/     数字化系统（data_platform / digitalenergytwin / smart_grid_dt / ...）
│   │       │   ├── compute/        计算系统（algorithm_engine / networkflowsystem）
│   │       │   ├── energy/         综合能源系统（energysystem / carboncapturesystem / ...）
│   │       │   ├── mechanical/     机械系统（mechanicalsystem）
│   │       │   └── graph-opt/      图优化系统（coord_schwarz_2region / multiscale_pipe_pde / ...）
│   │       ├── implementations/    具体组件本体（按域；约 590 XML）
│   │       │   ├── combustion/   FluidComponent__/CombustionChamber__*.xml
│   │       │   ├── fluid/        FluidComponent__*.xml
│   │       │   ├── fluegas/      FlueGasComponent__*.xml
│   │       │   ├── instrumentation/ WaterSensor__*.xml
│   │       │   ├── multi-fluid/  MultiFluidComponent__*.xml
│   │       │   ├── nuclear/      NuclearComponent__*.xml
│   │       │   ├── thermal/      HeatTransfer__/HeatNetworkComponent__*.xml
│   │       │   ├── water-solution/ WaterSolutionComponent__*.xml
│   │       │   ├── water-steam/  FluidVolume__/HeatExchanger__/Junction__/PressureLoss__/WaterMachine__*.xml
│   │       │   └── *Stubs.xml    模型族 stub（ChemicalStubs / ComputeStubs / ControlStubs /
│   │       │                     DatacenterStubs / ElectricalStubs / EnergyStubs / HydrogenStubs
│   │       │                     / MechanicalStubs / PropertiesStubs / RenewableStubs /
│   │       │                     StorageStubs / ThermalStubs）
│   │       └── scenarios/         标准化工程场景（NH3 GT 严选 4 例）
│   │           ├── manifest.json  场景总索引（SC-BL/DG/ISL/SHIP）
│   │           └── scenario_*.xml  4 个：baseload / distributed_gen / island_microgrid / ship_power
│   │
│   ├── stdlib/                     官方 canonical 载体（吸收库，沉淀自 EPANET / ASCEND / DAETools / MSL 等）
│   │   ├── registry.tsv            速查表：`coordinate<TAB>file_path`
│   │   └── registry/
│   │       ├── ai4ecom.esml.absorbed/   ASCEND/DAE Tools 吸收（cstr_reactor / flash / column / ...）
│   │       │   ├── README.md            每族 1 行 + 主题 + 来源家族
│   │       │   └── <element>/1.0.0/<element>.{comp,sys}.xml   component + system 双件
│   │       ├── ai4ecom.esml.electrical/ 电气基元（power-elements / dc-elements）
│   │       ├── ai4ecom.esml.fluid/      流体（water-elements）
│   │       ├── ai4ecom.esml.thermal/    热工（heat-elements / tclab）
│   │       └── ai4ecom.esml.water/      EPANET 水力单元（reservoir / pipe_hw / prv / loss_valve /
│   │           ├── README.md            每族 1 行 + 量纲说明
│   │           └── <element>/1.0.0/<element>.{comp,sys}.xml
│   │
│   └── tools/                      严选 / 转换 / 校验 / 统计脚本（Python）
│       ├── ai4energy/              ai4energy 严选专用脚本（owner flow）
│       │   ├── curate_library.py        扫描 → 分类 → 合并同类项 → 优选
│       │   ├── build_ai4energy.py       严选 → 打坐标 → 输出 curated/ai4energy/
│       │   ├── validate_ai4energy.py    校验（5 项：xml-parse / abstract-types / component-types /
│       │   │                             registry / manifest）
│       │   ├── stats.py                 覆盖度统计
│       │   ├── gap_analysis.py          curated 组件缺口分析（系统 ↔ esml-libraries）
│       │   ├── ingest_mo2esml.py        .mo 转换 + ingest 到 curated
│       │   └── rebuild_registry.py      从 curated 实际文件重建 registry.json / manifest.json
│       │                                （单一数据源 = abstract-types.xml + models/<domain>/*.xml）
│       ├── mo2esml.py / mo2esml_v33.py / mo2esml_v4.py   Modelica → ESML 转换（多版本）
│       ├── model2components.py          Modelica model → ESML components
│       ├── atoms2variable_types.py      ASCEND atoms → variable-types.xml
│       ├── ascend2esml.py / ascend_units_parser.py        ASCEND XML / 单位 解析
│       ├── generate_units_xml.py        生成 units.xml（多源合并）
│       ├── generate_types_xml.py        从 units 推 types
│       ├── merge_units_xml.py           多源单位合并
│       ├── parse_msl_si.py              解析 Modelica MSL → units
│       ├── validate_units_xml.py        单位定义校验
│       ├── clean_sources.py             清理溯源元数据
│       ├── curate_energy_libs.py        多库联合严选
│       ├── inp_to_esml_xml.py           EPANET .inp → ESML XML（water-network 系统）
│       └── add_graphical_repr.py        图标 / 端口位置（icon / port-position）补全
│
├── water-network/                  EPANET 风格水力管网系统（独立于 ai4energy 标准库）
│   ├── water_network_components.xml  canonical 6 类液压组件（Reservoir/Tank/Junction/Pipe/Pump/Valve）
│   │                                + 3 类水头损失公式（H-W / D-W / C-M）
│   └── systems/                     45 个 .inp → ESML sys XML（Net1/Net2/CTOWN/L-TOWN/Hanoi/KY 等）
│       ├── README.md                  系统 README（构建流 / 覆盖度 / 解算状态）
│       └── sys_*.xml                  每个 .inp benchmark 一份
│
└── esml-libraries/                 素材库（v2 实验材料归档；非发布内容）
    └── v2-experimental/             v2 实验文件归档（保留参考）
        ├── esml-v2-units-all.xml
        ├── esml-v2-units-msl.xml
        ├── esml-v2-units-standard.xml
        └── esml-v2-variable-types.xml
```

---

## 2. 三层分级（实测现状）

> **变更记录（2026-09-08）**：旧的 `esml-xml/{curated,sources,extensions}` 三层分级已重整为
> `{curated,stdlib}` 两层。`sources/` 已合并到 `esml-libraries/`（外部独立 git 仓库，
> 本仓库只留 `esml-libraries/v2-experimental/` 4 个归档文件）。`extensions/` 已并入
> `stdlib/`（canonical 吸收件走 ai4ecom.esml.* 坐标）。

| 层 | 路径 | 状态 | 用途 |
|---|---|---|---|
| **curated** | `esml-xml/curated/ai4energy/` | ✅ 审核发布 | **生产用**——引擎 `parse_documents` 默认加载；69 abstract / 42 concrete / 26 域 |
| **stdlib** | `esml-xml/stdlib/registry/ai4ecom.esml.*` | ✅ 官方 canonical | **拿来即用**——每个 element 双件 `<elem>.comp.xml + <elem>.sys.xml`（见 archived `docs/library/absorbed-stdlib-quickstart.md`） |
| **core** | `library/core/` | 🟢 引擎地基 | ESML 变量类型 + 单位 + XSD schema——所有 model 都依赖 |

> 注：早期 README 描述的 `sources/`（原始素材 / 16 源库 / 5465 XML）与 `extensions/`（团队扩展 / 5570 XML）
> 目录在本仓库已**不**保留；`esml-libraries/` 是 owner 在外部维护的独立 git 仓库（`/home/ai4e-ems/esml-libraries`
> 或 `/home/ai4e-hermes/esml-libraries`，取决于宿主），通过 `gap_analysis.py --lib PATH` 显式指定。

### 2.1 curated 严选流（owner 流程）

```
esml-libraries/（外部素材仓库）
    │
    │  1) 扫描 *.xml           → parse_xml（catalog n_eqs/n_params/n_vars/n_conns）
    │  2) 分类（按 24 类 11 域抽象）→ classify（CATEGORY_RULES + 正则 patterns）
    │  3) 合并同类项              → score（n_eqs*5 + n_params*2 + n_vars + n_conns*3）
    │  4) 去重 + Top-K 优选      → dedupe_by_name + TOP_K=15
    │  5) 打坐标（ai4energy:models-<domain>:<name>:1.0.0 或
    │              ai4ecom.esml.<domain>:<artifact>:1.0.0）
    │  6) 写 abstract-types.xml + registry.json + manifest.json
    ▼
curated/ai4energy/（正式发布）

# 重跑重建（单一数据源，单一命令）
python3 library/esml-xml/tools/ai4energy/rebuild_registry.py library/esml-xml/curated/ai4energy
```

严选脚本：`library/esml-xml/tools/ai4energy/build_ai4energy.py`
校验脚本：`library/esml-xml/tools/ai4energy/validate_ai4energy.py`（5 项：xml-parse / abstract-types / component-types / registry / manifest）
统计脚本：`library/esml-xml/tools/ai4energy/stats.py`

### 2.2 curated 域 / 抽象类型 / 类别

每个域挂一个或多个抽象类型骨架（与 `core/language/ir.jl` 一一对齐）。

**26 域 × 38 unique 类别**（实测；abstract_types_count=69, concrete_type_count=42；48 个 component-type XML，因 Junction/Pipe/Pump/HeatExchanger/CombustionChamber 各跨 2 域）：

| 域 (domain) | 抽象类型 | 类别（component-type 壳） | 系统 XML（esml-v1-02XX-*） |
|---|---|---|---|
| thermal | `AbstractThermalModel` | Boiler, CombustionChamber, HeatExchanger, Volume | 31（coalPowerPlant, brayton, ccgt, ap1000_pwr, ...） |
| fluid | `AbstractFluidMachine`/`Conduit`/`Actuator` | Pump, Turbine, Pipe, Valve | 2（fluidmachinerysystem, gasnetworksystem） |
| gas | `AbstractGasMachine` | Compressor | 1（gas-dae-network） |
| electrical | `AbstractElectricalModel` | Bus, Line, Generator, Load, ElectricalPrimitive, PowerElectronics | 11（IEEE9/14/30/57/118, powergridsystem, microgridsystem, powerelectronicssystem） |
| renewable | `AbstractRenewableModel` | Renewable | 2（pvplantsystem, windturbinesystem） |
| storage | `AbstractStorageModel` | Storage | 8（batterystoragesystem, caes_plant, flowbatterysystem, ...） |
| control | `AbstractController` | Control, Delay, MathBlock | 1（closedloopcontrolsystem） |
| instrumentation | `AbstractSensor` | Sensor, WaterSensor | — |
| boundary | `AbstractBoundary` | Source | — |
| wastewater | `AbstractBioreactor` | Bioreactor | — |
| properties | `AbstractPropertyFunction` | Property | 1（propertycalculationsystem） |
| coupled | —（多端耦合节点族）| Junction, Pipe, Pump, Reservoir, Demand, CouplingPort | — |
| combustion/fluegas/multi-fluid/nuclear/water-steam/water-solution/water | —（系统族壳 + 实现库） | — | 多 |
| chemical | —（化工族） | — | 10（ammonia_4bed, chemengsystem, methanol_distillation, multiscale_3scale, ...） |
| hydrogen | —（氢能族） | — | 10（100mw_pem, h2_chain_100MW, sofc_chp, h2productionsystem, ...） |
| datacenter | —（数字化族） | — | 6（data_platform, digitalenergytwin, smart_grid_dt, ...） |
| compute | —（计算族） | — | 3（algorithm_engine, networkflowsystem） |
| energy | —（综合能源族） | — | 8（energysystem, carboncapturesystem, ccussystem, ...） |
| mechanical | —（机械族） | — | 1（mechanicalsystem） |
| graph-opt | —（图优化族） | — | 5（coord_schwarz_2region, multiscale_mhmpc_3layer, ...） |

引擎按坐标（`ai4energy:models-thermal:1.0.0` 或 `ai4ecom.esml.<domain>:<artifact>:1.0.0`）+ 类型名查找组件 → 多分派路由。

---

## 3. 扩展指南（怎么加新库 / 新组件 / 新系统）

### 3.1 加一个新系统（最常见）

适用：把一个工程系统（电站 / 工厂 / 微网 / 算例）组装为 ESML XML。

```bash
# 步骤 1: 在已有 models/<domain>/ 下新建系统 XML（02XX 续 IEEE 01XX 之后）
#         命名：esml-v1-02XX-<system_name>.xml + 同名 .md README
ls library/esml-xml/curated/ai4energy/models/thermal/ | head -3

# 步骤 2: 用引擎加载 + 验证
julia -e 'using ESML;
           doc = ESML.parse_document("library/esml-xml/curated/ai4energy/models/thermal/esml-v1-0201-thermodynamicsystem.xml");
           ml  = ESML.build_model(doc; system_name = "ThermodynamicSystem");
           sol = ESML.simulate(ml; tspan = (0.0, 60.0));
           @show string(sol.retcode)'
```

### 3.2 加一个新组件（curated 抽象家族）

适用：补一个 curated 缺失组件（先用 `gap_analysis.py` 看缺口清单）。

```bash
# 步骤 1: 跑缺口分析（owner 提供的 esml-libraries 是 material base）
python3 library/esml-xml/tools/ai4energy/gap_analysis.py --lib /path/to/esml-libraries

# 步骤 2: 写 implementations/<domain>/<Family>__<Variant>.xml
#         （Family = 抽象类型壳，Variant = 具体变体；命名参照 ThermoSysPro 风格）
cat > library/esml-xml/curated/ai4energy/implementations/fluid/FluidComponent__MyPump.xml <<'EOF'
<?xml version='1.0' encoding='utf-8'?>
<esml xmlns="https://www.ai4energy.cn/esml/v1" schema="esml/v1"
      name="FluidComponent__MyPump" version="0.1">
  <model-types>
    <model-type name="MyPump">
      <parameters><parameter name="K" default="1.0"/></parameters>
      <variables>
        <variable name="Q" role="algebraic"/>
        <variable name="dH" role="algebraic"/>
      </variables>
      <equations><equation>dH = K * Q * abs(Q)</equation></equations>
    </model-type>
  </model-types>
</esml>
EOF

# 步骤 3: 在 models/<domain>/<Family>.xml 加 <candidate>（如新族则新建壳）
# 步骤 4: 跑 validate + rebuild_registry
python3 library/esml-xml/tools/ai4energy/validate_ai4energy.py
python3 library/esml-xml/tools/ai4energy/rebuild_registry.py library/esml-xml/curated/ai4energy
```

### 3.3 加一个 stdlib canonical 载体（吸收件）

适用：把 ASCEND / DAETools / Modelica 等官方例吸收为 `ai4ecom.esml.*:<element>:1.0.0` 双件。

```bash
# 步骤 1: 准备 element 目录（双件：comp.xml 管 physics，sys.xml 管实例/连接/参数）
mkdir -p library/esml-xml/stdlib/registry/ai4ecom.esml.absorbed/my_element/1.0.0
#         写 my_element.comp.xml（<variable-types>+<model-types>）
#         写 my_element.sys.xml（<systems>）

# 步骤 2: 注册到速查表（必须！否则 discover_esml_files 找不到）
echo -e "ai4ecom.esml.absorbed:my_element:1.0.0\tregistry/ai4ecom.esml.absorbed/my_element/1.0.0/my_element.comp.xml" \
  >> library/esml-xml/stdlib/registry.tsv

# 步骤 3: 写 README.md（一行一 element + 主题 + 来源家族）
echo "| my_element | 我的主题 | MySource |" >> library/esml-xml/stdlib/registry/ai4ecom.esml.absorbed/README.md

# 步骤 4: 加载验证（按 absorbed-stdlib-quickstart.md 范式）
julia -e 'using ESML;
           D = joinpath("library","esml-xml","stdlib","registry","ai4ecom.esml.absorbed");
           doc = ESML.parse_documents([
             joinpath(D,"my_element","1.0.0","my_element.comp.xml"),
             joinpath(D,"my_element","1.0.0","my_element.sys.xml")]);
           ml = ESML.build_model(doc; system_name = "S");
           sol = ESML.simulate(ml; tspan=(0.0,1.0));
           @show string(sol.retcode)'
```

### 3.4 提交到 curated 标准库（要走审核流程）

适用：要把新组件升级到 ai4energy 标准。

```bash
# 步骤 1: 先在 stdlib/ 或 sources 跑稳（自测通过）
# 步骤 2: 提 PR 到 esml-impl，附：
#   - 来源证明（团队名 / 项目名 / 论文 DOI）
#   - 转换脚本（mo2esml_v4.py / 自写；如有）
#   - build_ai4energy.py 输出（严选日志）
#   - validate_ai4energy.py 全绿截图
# 步骤 3: owner 审核（抽象类型一致性 + 坐标合规 + 重复检查）
# 步骤 4: merge 后，rebuild_registry.py 跑 → registry.json / manifest.json 更新
```

**审核要点**：
- 抽象类型必须与 `core/language/ir.jl` 已有的 abstract 类型骨架一致
- 命名必须遵循 `ai4energy:models-<domain>:<name>:<semver>` 或 `ai4ecom.esml.<domain>:<artifact>:<semver>` 坐标
- 必须有至少 1 个解算通过的 example（在 `examples/` 或 `cases/` 下）
- 优先保留 OMLibrary / Modelica / ASCEND 已有命名（避免无意义重命名）

---

## 4. 坐标系统（Maven 风格 + ai4ecom.esml 三元组）

详见 archived `docs/library/xml-dependency-repo.md`。

**两种坐标方案并存**（迁移期兼容；validator `_coord_ok` 双正则匹配）：

| 方案 | 格式 | 示例 | 适用 |
|---|---|---|---|
| **ai4energy 旧两段** | `ai4energy:models-<domain>[:<name>]:<semver>` | `ai4energy:models-thermal:1.0.0`<br>`ai4energy:models-thermal:GridFurnace:1.0.0` | curated 旧族 |
| **ai4ecom.esml 三元组** | `ai4ecom.esml.<domain>:<artifact>:<semver>` | `ai4ecom.esml.absorbed:flash_two_component:1.0.0`<br>`ai4ecom.esml.water:reservoir:1.0.0` | stdlib 吸收件 / curated 新族 |

**核心原则**：
- `groupId` = 反向域名（`ai4energy`、`ai4ecom.esml`、`team.acme`）
- `artifactId` / `<domain>` = 小写连字符 / 点分（`models-thermal`、`absorbed`、`water`）
- `version` = SemVer（主版本递增 = 不兼容）

**示例**：
```
# curated 域级（包整体引用）
ai4energy:models-thermal:1.0.0           # 热工（Boiler/HX/Volume）
ai4energy:models-fluid:1.0.0             # 流体（Pump/Turbine/Pipe/Valve）
ai4energy:models-electrical:1.0.0        # 电气（Bus/Line/Gen/Load）
ai4energy:interfaces:1.0.0               # 接口（Electrical/Fluid/Thermal Port）
ai4energy:types:1.0.0                    # 类型（real/int/bool + 衍生）
ai4energy:units:1.0.0                    # 单位（SI + 工程）

# stdlib canonical 元素（吸收件）
ai4ecom.esml.absorbed:cstr_reactor:1.0.0
ai4ecom.esml.water:reservoir:1.0.0
ai4ecom.esml.thermal:tclab:1.0.0

# 团队自定义
team.acme:custom-models:1.0.0
```

引擎 `parse_documents(paths)` 透明解析坐标——无需手动查依赖。

---

## 5. 常用命令

```bash
# 1. 加载 ai4energy 严选库（注意 package 形式：using ESML 即可）
julia -e 'using ESML;
           paths = ESML.discover_esml_files("library/esml-xml/curated/ai4energy/models");
           doc = ESML.parse_documents(paths);
           @show length(doc.components), length(doc.systems)'

# 2. 加载全库（curated + stdlib）——用 ESML.discover_esml_files + parse_documents
julia -e 'using ESML;
           # curated models/
           paths1 = ESML.discover_esml_files("library/esml-xml/curated/ai4energy/models");
           # stdlib 速查表驱动加载（按 registry.tsv 列出的每个 comp.xml）
           reg_tsv = readlines("library/esml-xml/stdlib/registry.tsv");
           paths2 = String[];
           for line in reg_tsv
               isempty(line) && continue
               coord, rel = split(line, "\t")
               push!(paths2, joinpath("library/esml-xml/stdlib", rel))
           end
           doc = ESML.parse_documents(vcat(paths1, paths2));
           @show length(doc.components)'

# 3. 重新跑严选（生成新的 curated/ai4energy/）—— 注意：sources/ 已不在本仓
#    在外部 esml-libraries 仓跑 curate_library.py + build_ai4energy.py
python3 library/esml-xml/tools/ai4energy/curate_library.py    # 扫描 + 分类
python3 library/esml-xml/tools/ai4energy/build_ai4energy.py   # 输出 curated XML

# 4. 重建 registry / manifest（推荐；单一数据源）
python3 library/esml-xml/tools/ai4energy/rebuild_registry.py library/esml-xml/curated/ai4energy

# 5. 验证（5 项全过 = ALL CHECKS PASSED ✓）
python3 library/esml-xml/tools/ai4energy/validate_ai4energy.py

# 6. 统计覆盖度
python3 library/esml-xml/tools/ai4energy/stats.py

# 7. 组件缺口分析（对照 esml-libraries 素材库）
python3 library/esml-xml/tools/ai4energy/gap_analysis.py --lib /path/to/esml-libraries
```

---

## 6. 维护策略

| 任务 | 频率 | 工具 | 负责人 |
|---|---|---|---|
| 源库同步（OMLibrary / ThermoSysPro / ASCEND 新版本） | 月度 | `mo2esml_v4.py` + `ingest_mo2esml.py` | library curator |
| 严选重跑（加新源后） | 季度 | `curate_library.py` + `build_ai4energy.py` + `rebuild_registry.py` | library curator + domain expert |
| 校验（CI） | 每次 push | `validate_ai4energy.py`（5 项：xml-parse / abstract-types / component-types / registry / manifest） | CI |
| 域覆盖度统计 | 季度 | `stats.py` | library curator |
| 组件缺口扫描 | 季度 | `gap_analysis.py --lib /path/to/esml-libraries` | library curator |
| 坐标 / 类型清理（ai4energy 旧坐标 → ai4ecom.esml 三元组） | 半年 | `rebuild_registry.py` + 单独迁移脚本 | owner |
| stdlib 吸收件补充（新增官方 element） | 按需 | 见 archived `docs/library/absorbed-stdlib-quickstart.md` §6 | absorbed owner |

详见 archived `docs/library/library-curation.md`（严选报告 todo 34）+ archived `docs/library/curated-restructure-design.md`（结构重整设计 todo 50）。

---

## 7. 备注

- `core/` 是 ESML 核心定义（types / units / xsd schema）——**不进严选**，由 owner 手工维护。
- `esml-xml/curated/ai4energy/` 是已发布状态——**只通过 `rebuild_registry.py` / `build_ai4energy.py` 更新**。
- `esml-xml/stdlib/registry.tsv` 是 stdlib 速查表——**新增 element 必须先注册**（discover_esml_files 才会扫到）。
- `esml-xml/stdlib/registry/ai4ecom.esml.*/<element>/` 下每个 element 必有 `.comp.xml` + `.sys.xml` 双件，**双件缺一不可**（缺 comp.xml → 无 physics；缺 sys.xml → 无可执行实例）。
- `water-network/` 是 EPANET 风格独立子系统——**不与 ai4energy 标准库共享 component-type**，只共用 `core/`（units / types / xsd）。
- `esml-libraries/v2-experimental/` 是 v2 实验材料归档——**只读参考**，不进严选、不入发布。
- 旧的 `esml-xml/sources/`（原始素材 16 库 5465 XML）与 `esml-xml/extensions/`（5570 XML 团队库）目录已**不在本仓库**——owner 维护在外部 git 仓库 `esml-libraries`；调用方通过 `gap_analysis.py --lib PATH` 显式指定路径。
- `library/esml-xml/tools/` 下脚本默认假定当前目录为仓库根（`Path(__file__).resolve().parents[4]` → REPO_ROOT）；直接运行即可。