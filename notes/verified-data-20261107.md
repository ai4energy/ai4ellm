# W2 自有 ESML/MDHX 数据盘点（2026-11-07）

> 只读扫描，不复制、不修改原仓库。manifest：`corpus/verified-20261107/manifest.jsonl`

## canonical 源（已加入 manifest）

`esml-repos` 正式源已追加，manifest 共 **179 行**（含工作副本）：

- 9 个 canonical 仓库：`esml-language`、`esml-libraries`、`esml-solve`、`esml-numeric`、
  `ESMLKit.jl`、`esml-julia`、`ems-platform`、`ems-product`、`esml-books`；
- `esml-books` 80 个书稿目录（313MB）、21,068 文件、2,781 个 gate/result 文件；
- 跳过：`esml-engine-julia`（dirty，2 个未提交文件）、`esml-libraries-archived`（归档）。

## 盘点结果

| 项 | 数量 |
|---|---:|
| 书稿目录（`esml-books-work`） | **80 本**，172.6MB |
| 仓库 | **10 个**，446.9MB |
| 测试文件 | **6,057** |
| gate 结果文件（json/csv/tsv） | **147** |
| 语言分布 | Rust 3、Julia 1、Python 1、Node 1、混合 4 |

仓库：`esml-engine-user3`、`esml-julia`、`esml-python`、`esml-task-runner`、`esml-libraries-merge`、`n-gatespeed`、`esml-studio-ws`、`esml-tutorials`、`mdhx`、`mdhx-rust`。

## 已跑通的测试

真引擎：**ESML v1.9.3**。原始工作树只读；运行使用副本
`~/ai4ellm/tools/esml-rust/esml` + 同目录 `libesml_mmprops_ffi.so`（不写原仓库）。

| 仓库 | 命令 | 结果 |
|---|---|---|
| `esml-python` | `PYTHONPATH=src ESML_BIN=... python -m pytest -q` | **75 passed** |
| `esml-julia` | `ESML_BIN=... julia --project=. -e 'using Pkg; Pkg.test()'` | **129 passed**（含集成） |
| `esml-engine-user3` | `cargo test -p esml-core -p esml-syntax -p esml-hir -p esml-engine --lib` | **193 passed**（63+12+47+71），2 ignored |

- manifest 中 Python/Julia 标 `execution_verified=true`；Rust 标 `test_verified=true`、`verification_scope` 为上述 4 个 crate 的 lib tests。

### Rust 引擎批量执行（examples）

- `esml check` 672 个 `.esml`：**478 ok**，其中 **475 个含 system**；
- `esml solve` 抽 24 个可执行模型：**21 converged**；3 个需 `-L` libroot
  （`ees/05-libr-chiller`、`ees/06-nh3h2o-heatpump`、`ees/08-conduction`）；
- 压缩空气 twin：67 unknowns、5 iterations、residual `2.33e-10`，`converged=true`；
- 记录：`corpus/verified-20261107/rust-engine-checks.jsonl`、`rust-engine-solves.jsonl`；
- **轨迹：415 条** execution-verified：
  - `verify_solve` **335 条**（模型全文 + 真实 check/solve 结果）；
  - `fix_check` **80 条**（删 name 属性→真实 check 错误→还原→check 通过）；
  - 合并 `trajectories-all.jsonl`；train/val **380/35**；`<=8000` 字符 **325 条**；
- fix 变异分布：**60 条删 name**、**16 条 rename modelType**、**4 条 rename portType**；
  错误包括 `<instance>` 引用未声明模型、`systemRef` 缺 name、`<port>` 引用未声明 portType；
  还需补 unit/schema/结构错误和真实 negative cases；
- 工作树约定：原仓库只读，运行统一用 `~/ai4ellm/tools/esml-rust/` 副本；不写入、不复制到别人的 target。

## 下一步

1. 跑 `esml-task-runner`、`n-gatespeed` 的 cargo test（按 crate 逐步，避免全 workspace 长跑）。
2. 盘点 147 个 gate 结果，挑可复现的 gate case。
3. 扩 write/fix：unit/schema/结构错误、真实 negative cases；再用 `esml-books` 的 gate 结果补 case。
4. W1 Bench v0 从这些测试/CLI 抽 30 题。

脚本：`scripts/54_inventory_verified.py`。
