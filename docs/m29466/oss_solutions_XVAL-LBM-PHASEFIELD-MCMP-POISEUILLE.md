# oss_solutions: XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE（第 2 轮·调研结合）

mission: m29466 · repo: TensorLBM · 前轮 m29352 honest-FAIL（fail_stage 未标）
锚点: feature_ledger id=430, status=open, acceptance=`<15%`（owner 精度标准）

## ① 调研·开源横向（oss_inventory，2026-12-02 查询）

| id | repo | tier | 方法族 | 与本锚点关系 |
|---|---|---|---|---|
| 52 | AminZar69/CudaPhaseField | 1 | 三相相场 LBM（conservative Allen–Cahn + pressure-evolution hydro），GPL-3，2026 活跃 | 同族（自由能相场两相/多相）；**源码为 CUDA Fortran**（src/*.f90：device_var/host_subroutines/main，grep 仅 device_var.f90 命中 allen-cahn/pressure 关键词）——跨语言+GPL-3，只可借结构不可抄码；缓存 n315/n330 @ d6181e6（12 MB） |
| 1 | PorousMediaSimulation/openLBMPM | 1 | MCMP：Shan–Chen（原式+Porter 显式力）+ 颜色梯度（Liu/Huang/Takashi），CUDA/numba，2D-only | 异族（MCMP 多组分伪势）；ShanChen2D/ 为 Python 原型（ExplicitD2Q9GPU.py、ShanChenD2Q9.py、SimpleD2Q9.py）——本锚点是自由能相场（SOY）而非 Shan–Chen，不作迁移源 |

结论：oss_inventory 中**无现成的「自由能两相 Poiseuille 分层解析对标」实现**——
标准算例（两相分层 Poiseuille）在 OSS 侧只有求解器、没有验收算例，
本仓 R2 内核（m23120）已是仓内唯一实现，不存在重复实现风险。

## ② 调研·方法谱系（external_anchor）

- 自由能两相 LBM 源头：Swift, Osborn & Yeomans (1982) 自由能泛函；
  Brimacomde, Swift, Wightman & Yeomans (2007, J. Phys. A) 给出 D2Q9 单分布
  双弛豫（流体/相场）格式与体力 F = -ρ(∇μ + S∇ψ) 施加。
- 标准算例：均匀体力 G_x 驱动的两相分层 Poiseuille 流（channel，上下壁 no-slip），
  解析解 = 界面处**速度与剪切应力连续**的分段抛物线（两黏度层叠流，
  经典两流体 Poiseuille 问题，见任意流体力学教材两流体层流节；
  相场 LBM 文献中作为 free-energy 两相内核的标准验收算例）。
- 判据：u_x(y) 相对 L2 误差 <15%（owner 精度标准）；
  附加不变式：静止态 spurious current 衰减、质量守恒、界面宽度 ~ξ。

## ③ 选型沉淀（method + transfer）

**选型：SOY 自由能两相 D2Q9（仓内既有 `src/tensorlbm/phasefield/soy_two_phase.py`，
486 行，PR #2611/#2733 已并入 main）+ 分层 Poiseuille 解析对标（R2 campaign
`scripts/xval_phasefield_mcmp_poiseuille_r2.py`，arm A/BC/D/E）。**

迁移方案（本单执行）：
1. 不重写内核——R2 内核经 m29206 审计独立复现（0.021%@16k 改正壁面、
   1.5328% 3:1 对比臂），重写=重做判 FAIL；
2. 补断的证据链（m29206 返修清单 1/2/3/4）：
   - 全臂重跑 → `runs/phasefield_mcmp_poiseuille_r2/results.json` + 图归档入仓
     （`benchmarks/phasefield_mcmp_poiseuille/evidence/m29466/`）；
   - `tensor_benchmark_cases` 注册锚点行（见 benchmark_registration.sql）；
   - 平台报告六要素发布（销 report_owed）；
   - arm E（Laplace 曲界面）honest-FAIL 在盘证据；
3. OSS 借鉴（后续轮，非本单范围）：CudaPhaseField 的 conservative Allen–Cahn
   推进结构可作 arm E 曲界面稳定化的候选迁移源（GPL-3，注意许可证隔离，
   只借结构不抄码）。

## ④ 前轮死法与规避

- m29352（前轮）honest-FAIL，fail_stage 未标——死法不可考，
  但 m29206 审计已给出 m23120 的完整断链清单（工件未持久化/台账 0 行/报告未发），
  本单按该清单逐项补齐，不再重跑已复现的臂（只补未复现的 arm E 与全臂归档）。
- 规避：重计算走 cluster_queue（cj6995 全臂 campaign，8 核）；
  本机只跑 <10min 短测试（pytest 14 条 56.91s 已绿）。
