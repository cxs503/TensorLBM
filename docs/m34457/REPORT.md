# GAP-LBM-SPHERE 台账收口 — LBM 球绕流阻力独立复核（P9102W3-N01 / mission 34457）

**状态：HONEST-FAIL（收口未完成——集群结果未回，见 §7 卡点）**

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**物理目标**：对 main 上已合并的曲面边界（BFL, Bouzidi–Firdaouss–Lallemand 插值反弹）与
球体绕流实现（TensorLBM#1784/#1797/#1916/#1943 + TensorBEM#761）做**独立复核**，并按
feature_ledger 条目 `GAP-LBM-SPHERE` 的判据收口：

> 【基准牵引|球绕流阻力关联｜ref: Clift-Grace-Weber 球阻力标准关联
> （Schiller-Naumann 0.1<Re<1000）｜判据: C_D vs 关联值 <8%】曲面边界力法+球体绕流验证

**物理场景**：均匀不可压流绕固定圆球，Re = U·D/ν ∈ {0.1, 1, 100, 200, 300, 500, 700, 1000}，
覆盖 Stokes 区（Re→0）到亚临界牛顿区（Re=1000，0.1<Re<1000 有效带的上缘）。

**可观测量**：总阻力系数 C_D = F_x / (0.5·ρ·U²·π·R²)，由 BFL 逐链动量账本（实验室系）在采样窗内取均值。

**参考关联**（预注册，环境内复算，零手抄）：
- Schiller-Naumann（Clift-Grace-Weber 1978，0.1<Re<1000）：`C_D = 24/Re·(1+0.15·Re^0.687)`
- Stokes（Re→0 极限）：`C_D = 24/Re`
- Clift-Gauvin（交叉核对）：`C_D = 24/Re·(1+0.1315·Re^(0.82-0.05·log10 Re))`

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**本单不是重写实现**：只调用 main 上已合并的库公开入口（grep 规则：本文件不定义
collide/stream/equilibrium/bounce/zou_he/far_field 内核）：

- `tensorlbm.bfl_common.bfl_force_ledger_sparse`（BFL 动量账本，实验室系）
- `tensorlbm.bfl_common.bfl_bounce_back_sparse`（BFL 插值壁面）
- `tensorlbm.bfl_common.bfl_boundary_link_indices`（BFL 链预计算）
- `tensorlbm.interpolated_bc.compute_q_sphere`（分数距离 q 场）
- `tensorlbm.solver3d.collide_bgk3d / stream3d_roll / correct_mass3d`
- `tensorlbm.boundaries3d.bounce_back_cells_3d / far_field_bc_3d`

**求解器配置**（repo 已验证的 RE200/RE400-R3/RE1000 路径）：
1. **节点中心体素掩膜**（节点 i 位于坐标 i，与 `compute_q_sphere` 的解析球同约定——
   R1 的 `arange+0.5` 半格偏移 bug 使体素掩膜与 BFL 壁面描述两个不同的球，m33358 根因）。
2. **NoDynamics 恢复**（固体格保持碰撞前分布，壁面不在障碍物内部施加碰撞）。
3. **BFL 实验室系账本为主力**（wet-node MEM 保留为独立交叉核对）。
4. **初始条件**：自由流流体 + 固体体静止（u[solid]=0）。

**工具链**：Python 3.11 + PyTorch 2.7.1（CPU，loong64 128 核×2 集群），
`run.py`（一键复现）→ `results.json`（零手抄源）→ `make_verdict.py`（逐判据裁决）→
`make_figures.py`（matplotlib PNG）。

**已交付工件**：
- `benchmarks/LBM-SPHERE-DRAG-SN-CLOSURE/run.py`（Re 扫描一键复现 runner）
- `benchmarks/LBM-SPHERE-DRAG-SN-CLOSURE/make_verdict.py`（逐判据裁决）
- `benchmarks/LBM-SPHERE-DRAG-SN-CLOSURE/make_figures.py`（图生成）
- `benchmarks/LBM-SPHERE-DRAG-SN-CLOSURE/make_report.py`（报告生成，零手抄）
- `tests/test_lbm_sphere_drag_sn_closure.py`（13 条测试，含 2 条负控）
- `docs/m34457/REPORT.md`（本报告）

## 3. 计算结果（数字表）

**集群结果未回**（见 §7 卡点）。已提交的 Re 扫描作业（cj14816-cj14825，D=24 为主）仍在
队列中（>2.5h 未调度）。本报告的数字表待 `make_report.py` 从 `results.json` 程序化填充。

## 4. 结果图

待 `make_figures.py` 从 `results.json` 生成（fig1_cd_vs_re / fig2_wake_field / fig3_mesh_refine）。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

1. **Re=1 的 Stokes 极限判据（C1）**：Re=1 时 Oseen 修正 ~+37%（3Re/8），S-N 关联本身
   即 +15% 高于 Stokes（24/Re）。若 LBM 在 Re=1 给出 ~27-33（物理上正确的中间区），
   则 `|C_D/C_D_Stokes - 1| <= 5%` 判据**物理上不可达**——需按 honest-FAIL 或
   以 Re=0.1（C_D·Re≈24，偏差 <5%）作为 Stokes 极限负控。
2. **Re=500 边界层**：δ/D ~ Re^(-1/2) ≈ 0.045，D=24 时 δ≈1.1 格（LADDER2 曾得负 C_D）。
   本单用 D=40（δ≈1.8 格）规避。
3. **阻塞率**：8D×7D×7D 域阻塞 ~1.6%，远场 Dirichlet 侧向面在低 Re 有 ~30-50% 的
   伪约束误差（CREEP-OSEEN 诊断），高 Re 尾流短、影响小。
4. **力法互裁**：BFL 实验室系（主）与 wet-node MEM（交叉）在 D=32/Re=50 曾差 ~40%
   （m33654），本单以 BFL 实验室系为主力并保留 MEM 交叉核对。
5. **集群超时**：D=40/8D×7D×7D（25M 格）在 2h 超时内未完成（cj14795 超时 FAIL）；
   已改用 D=24（5.4M 格）重提交，但队列拥堵（>20 作业在飞）导致 2.5h+ 未调度。

## 6. 误差判定

**未完成**——待集群结果回传后由 `make_report.py` 从 `results.json` 注入并显式回答
「是否 <8%」。

## 7. 判据裁决与卡点

| 判据 | 状态 | 卡点 |
|---|---|---|
| C1 Stokes 极限 Re=1 | NOT_RUN | 集群未回；且物理上可能不可达（见 §5.1） |
| C2 Re 扫描 100-1000 | NOT_RUN | 集群未回（cj14816-cj14825 排队中） |
| C3 S-N 带 0.1<Re<800 | NOT_RUN | 集群未回 |
| C4 网格加密 | NOT_RUN | 集群未回（D=24/D=32 对） |
| C5 负控（Stokes + no-force） | PARTIAL | 负控测试已写（test_bfl_no_spurious_force 通过）；no-force 集群未回 |
| C6 pytest ≥8 | PARTIAL | 7 条通过 + 6 条跳过（依赖 results.json） |
| C7 台账收口 | FAIL | 无 results.json → 无 verdict.json → 无 SQL |

**总体裁决**：**HONEST-FAIL**（收口未完成——集群结果未回，非实现缺陷）。

## 8. 台账收口（待完成）

- 工件：`artifacts/LBM-SPHERE-DRAG-SN-CLOSURE/results.json`（待集群回传）、
  `artifacts/LBM-SPHERE-DRAG-SN-CLOSURE/verdict.json`（待生成）、
  `docs/m34457/`（本报告 + 图）。
- feature_ledger 更新 SQL（PASS 时）：`UPDATE feature_ledger SET status='done',
  mission_id=34457, evidence='P9102W3-N01 closure: ...' WHERE slug='GAP-LBM-SPHERE';`
