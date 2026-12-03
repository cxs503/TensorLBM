# M29261 交差核验：m27819 · LBM-SUBOFF-BENCH（TensorLBM SUBOFF 行业基准）

> 本单为**交差核验**（非重做）。对象 m27819（status=succeeded，branch agent/m27819，commit 965d1cac0）。
> 基准裁判 = `tensor_benchmark_cases`（唯一裁判）；报告好看不算数。

## ① 案例介绍（物理背景 / 几何 / 参数）

- **锚点**：`LBM-SUBOFF-BENCH` —— TensorLBM 须把 DARPA SUBOFF 的**全部行业基准算准**（行业标准实验数据：Liu & Huang 1998，CRDKNSWC/HD-1298-11，DTIC ADA359226）。
- **物理**：SUBOFF 潜艇裸体（AFF-1）与全附体（AFF-8）在多个速度点的总阻力 / 摩擦阻力 / 形状因子 / Cp、Cf 分布 / 尾部速度剖面。
- **m27819 定位**：SUBOFF 自主改进环**第 19 轮（R19）开发轮**，非基准验证轮。本轮做「接入 D3Q19 正则化 BGK 碰撞核 + 新增 regularized-collision 对拍模式 + 2 条 99 SDAA 验证请求」。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

审计流程（全部由本单独立复算，非抄自被审方）：
1. **取证**：读 `tensor_dev_missions.id=27819`（goal/result/approval）、`git show 965d1cac0`（5 文件 diff）、`git ls-tree 965d1cac0 BB/suboff_loop/res/`。
2. **基准裁判**：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='LBM-SUBOFF-BENCH'`。
3. **报告**：`GET /tensor/reports?mission_id=27819`。
4. **判级**：按 L0–L5 功能实质判级。
5. **落表**：`INSERT INTO tensor_maturity_verdicts`（verdict_by=board-audit）。

工具链：psql/psycopg（只读查询 + 单条 INSERT）、git（本地分支 agent/m27819）、Tensor API（auth/login + reports）。

## ③ 计算结果（数字表，程序化注入）

| 核验项 | 结果 | 证据 |
|---|---|---|
| 基准裁判表 `LBM-SUBOFF-BENCH` 行数 | **0** | `tensor_benchmark_cases` 查询 |
| 全表 SUBOFF 相关 anchor/case 行数 | **0** | `ILIKE '%SUBOFF%'` 查询 |
| m27819 报告数 | **0** | `GET /tensor/reports?mission_id=27819` |
| run_artifacts（res/ 结果文件） | **无** | `git ls-tree 965d1cac0 BB/suboff_loop/res/` 无 r19/regularized |
| benchmark ref vs got 数值 | **无** | mission 自述「阻力精度尚未验证」 |
| 已验证 repro_cmd | **无** | req/ 为待 99 SDAA 请求，非已验证复现 |
| 唯一被验证实质 | 1 个 CPU 单元短测 | `tests/test_rlbm.py::TestCollideRLBM3D::test_pi_neq_relaxed_correctly`（1 passed, 5.96s） |
| 静态检查 | 通过 | Ruff / AST / JSON 结构 / `git diff --check` |

**m27819 实际改动（commit 965d1cac0，5 文件）**：
- `src/tensorlbm/suboff_wallmodel_les_runner.py:63,177,599-608`：import `collide_rlbm3d`、`collision_kernel` 配置字段、碰撞核 dispatch（含 `rlbm`）。
- `BB/suboff_loop/force_observer_probe.py:30,127-128,193`：`regularized-collision` 对拍模式（BGK 基线 vs 正则化 BGK 候选）。
- `BB/suboff_loop/req/force-regularized-r19-aff1-l64.json`、`...aff8-l64.json`：**2 条 99 SDAA 验证请求**（非结果）。
- `BB/suboff_loop/LEDGER.md`：R19 段。

## ④ 结果图

**无图，理由**：本单为纯文档/后端审计任务，被审对象 m27819 未产出任何仿真场量或阻力时程（无 res/ 结果、无 PNG），故无可绘制的场量云图或 ref-vs-got 比较曲线。审计结论完全由上表数字与 git/DB 证据支撑。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **req/ ≠ res/**：SUBOFF 循环里 `req/` 是「验证请求」，`res/` 才是「机器结果」。m27819 只写了 req/，对拍尚未在 99 SDAA 执行。
- **基准裁判表空**：`LBM-SUBOFF-BENCH` 在 `tensor_benchmark_cases` 0 行，意味着即便有 got 数值，也缺登记容差可判——锚点消账前需先补登记。
- **本机不跑仿真**：调度节点只做静态/短测，重算在 99 SDAA；本审计不重跑仿真，仅核验证据存在性与一致性。
- **局限**：m27819 工作树 `/root/tp-agent/work/m27819` 已清理，取证改由本地 git 分支 `agent/m27819`（commit 965d1cac0）完成，二者同源。

## ⑥ 误差判定（关键量 vs 基准，逐项 + 是否 <3%）

- **总阻力 CT / RT（AFF-1、AFF-8 各速度点）**：**无 got 数值**，无法与实验基准比误差 → **不适用 <3% 判定**（原因：m27819 未产出任何基准 got 值，mission 自述「阻力精度尚未验证」）。
- **CF / (1+k) / Cp / Cf / 尾部剖面**：同上，**无 got 数值**。
- **结论**：锚点 LBM-SUBOFF-BENCH（要求 L4 基准验证）**未达成**。m27819 实为开发轮，唯一验证实质是单元短测 → **判 L1（数学/单元验证）**，属虚标（任务榜记为「全部行业基准算准」），差异已写明。
- **处置**：**reopened（返修）**——待 99 SDAA 对拍回写 `res/`、并在 `tensor_benchmark_cases` 登记锚点容差后，逐项核 got 在容差内方可消账。

---
*verdict 已落 `tensor_maturity_verdicts`（repo=TensorLBM, scope='m27819 LBM-SUBOFF-BENCH', mission_id=27819, level=1, verdict_by=board-audit）。*
