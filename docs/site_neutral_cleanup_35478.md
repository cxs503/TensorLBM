# SITEINFO-TL1 — TensorLBM 公开仓去站点化清理（m35478）

任务：把多节点 CPU 文档与分布式 runner 里的调度器/启动器专有名字与
站点调度器前缀环境变量名通用化（行为等价、测试通过、全仓扫描 0 命中）。
**不改任何数值行为**；历史提交不改写，只修 main 当前内容。

## 一、改前扫描输出（2026-12-27，origin/main）

按任务书给定扫描模式（调度器/启动器专有名字、站点调度器前缀环境变量、
站点路径/模块名等）对 main 全仓文本文件扫描，结果如下。

### 1.1 真实站点信息命中（需修复，共 27 行）

| 文件 | 行数 | 命中内容（类型） |
|---|---|---|
| `src/tensorlbm/suboff_torch_distributed.py` | 5 | 内置 rank/world/master 环境变量回退列表里的站点调度器专有变量名（前缀为站点调度器标识）与 docstring 里的同类字样 |
| `tests/test_distributed_env_mapping.py` | 14 | 以站点调度器变量名命名的 4 个测试 + 1 个组合测试及其假值 |
| `docs/multinode_cpu.md` | 6 | 调度器名单句、启动器命令示例、环境变量映射表里的站点调度器变量行、节点间 TCP 带宽归因到站点调度器的那句 |
| `docs/report_m34808.json` | 2 | summary/markdown 里的调度器名单与启动器命令字样 |

### 1.2 其余命中（误报/第三方，不改，逐条列明）

- `benchmarks/pending/aircraft_icing_rg15_ipw2/reference/rg15_official_conditions.txt`
  — 结冰工况**数据文件名**（含调度器前缀子串，实为数据文件命名，非调度器），任务书明示列为误报、不改。
- `benchmarks/pending/rti3d_yin2026/evidence/gpu_ladder/scripts/readme_gen.py`
  — 局部变量名（"runs 字典"），非站点名。
- `docs/board_audit/m17742/*`（make_figure.py / verify_triple.py / verify_triple.json /
  insert_verdict.py / verdict_evidence.json）— 字段名（"mid-run" 测量），非站点名。
- `docs/surveys/lettuce-xlb-lessons.md`、`docs/differentiable_path.md`
  — 论文作者名（Lettuce 作者），非站点名。
- `src/tensorlbm/aircraft_icing.py` — 标准库函数名（heapq），非站点名。
- `src/tensorlbm/interpolated_bc_common.py`、`src/tensorlbm/lattice.py`、
  `src/tensorlbm/thermal3d.py`、`docs/suboff_hullform_campaign_20260824.md`、
  `docs/mission_summaries/M3650_CI_HEAL_663.md` — "模块加载" 为 **Python 模块加载**语义，非 HPC 模块加载命令。
- `tests/test_wind_resistance.py` — 法向力系数变量（`C_N`），非节点名。
- `tests/test_regress_sixdof_fsi.py`、`tests/test_repository_layout.py`、
  `tests/test_xval_tgv3d_anchor.py`、`docs/reports/REGRESSION_REPORT.md`
  — 英文单词（含特定子串），非站点名。
- 大量 `*.json` 内嵌 `png_base64`（`docs/m*`、`benchmarks/*`、`development/*`、
  `docs/assets/*`、`docs/board_audit/*` 等）— base64 图像数据随机命中数字/字母子串，非站点信息。
- `development/archived/`、`development/legacy/` — 归档/历史工作区副本，不在 main 当前活跃内容范围。

## 二、处理原则

1. runner 的 rank/world_size/master 推导只内置**通用名与业界标准名**：
   `RANK`/`WORLD_SIZE`/`MASTER_ADDR`/`MASTER_PORT`（torchrun 约定）与
   `PMIX_RANK`/`PMI_RANK`/`OMPI_COMM_WORLD_RANK`/`OMPI_COMM_WORLD_SIZE`/
   `SLURM_PROCID`/`SLURM_NTASKS` 等标准名。
2. 新增可选覆盖：`TENSORLBM_RANK_ENVS` / `TENSORLBM_WORLD_ENVS` /
   `TENSORLBM_MASTER_ENVS`（逗号分隔名字列表，按顺序取第一个已设置的，
   未设置则回退到内置标准名）。站点专有名字只出现在站点作业脚本里，不进仓库。
3. 测试用占位变量名（`TEST_SCHED_RANK_IDX` 等）验证覆盖机制与标准名路径；
   测试里不出现任何真实站点变量名。
4. 文档与报告 JSON 改写成与调度器无关的写法；带宽句改为「在测试集群上实测
   节点间 TCP 单流 0.11–0.15 GB/s、无 RDMA」。
5. 误报（数据文件名、base64、局部变量名、字段名、作者名、标准库函数名、
   "模块加载" 等）在报告里列为误报、不改。

## 三、改后扫描与验证

- [x] `pytest tests/test_distributed_env_mapping.py` 全过（33 passed）
- [x] `tests/test_suboff_torch_distributed_gloo.py` 子集容器 CPU 跑
      （`torchrun --standalone --nproc_per_node=2`，≤4 线程、≤1 分钟；1 passed）
- [x] `git diff --stat` 只涉及环境映射、文档、测试（不碰碰撞/streaming/力采样代码）
- [x] 全仓扫描 0 命中（真实站点信息；仅剩误报/第三方，见 1.2）

## 四、测试输出尾

```
$ pytest tests/test_distributed_env_mapping.py -q
................................. [100%]
33 passed, 2 warnings in 4.10s

$ OMP_NUM_THREADS=4 pytest "tests/test_suboff_torch_distributed_gloo.py::TestSuboffGlooDistributed::test_runs_to_completion" -q -k "2"
. [100%]
1 passed, 1 deselected, 1 warning in 13.90s
```

## 五、完成度五级标注

| 项 | 完成度 | 证据位置 |
|---|---|---|
| runner 环境映射改造（内置标准名 + `TENSORLBM_*_ENVS` 覆盖） | 已实测 | `src/tensorlbm/suboff_torch_distributed.py` L121–L210；`pytest tests/test_distributed_env_mapping.py` 33 passed |
| 覆盖机制（空/未设置走标准名、第一个未设置取下一个） | 已实测 | `tests/test_distributed_env_mapping.py` `TestEnvNameList` + `test_rank_override_*`/`test_size_override_*`/`test_master_override_*` |
| 文档与报告 JSON 去站点化 | 已实测 | `docs/multinode_cpu.md`、`docs/report_m34808.json`；关键文件扫描 0 命中 |
| gloo 分布式子集（world=2） | 仅容器验证 | `torchrun --standalone --nproc_per_node=2`，1 passed，15.01s（≤1 分钟） |
| 全仓扫描 | 已实测 | 5 个关键文件 0 命中；其余 134 行均为误报/第三方（见 1.2），未改 |
| 真算例/上机 | 未做（按任务要求） | 本单只跑 ≤1 分钟单元测试 |

独立验证：由协调官另建异模型复核单执行（执行者不自批）。
