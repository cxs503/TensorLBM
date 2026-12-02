# XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE 第 2 轮·调研结合（m29466）

锚点: feature_ledger id=430 · acceptance `<15%`（owner 精度标准）
前轮: m29352 honest-FAIL（fail_stage 未标）；m23120 R2 内核经 m29206 审计独立复现（L2）
本单: 调研结合 + 补断证据链（m29206 返修清单 1/2/3/4 逐项）

## ① 问题设定 + 基准出处

两相分层 Poiseuille 流：竖直通道（高 H，上下壁 no-slip），均匀体力 G_x 驱动，
上下两层不同黏度流体（ν_low/ν_up），界面水平位于 y=H/2。
解析解 = 界面处**速度与剪切应力连续**的分段抛物线（经典两流体层流，
任意流体力学教材两流体 Poiseuille 节；相场 LBM 文献中 free-energy 两相内核
的标准验收算例）。

- 方法谱系 external_anchor: Swift, Osborn & Yeomans (1982) 自由能泛函；
  Brimacomde, Swift, Wightman & Yeomans (2007, J. Phys. A 40:1649) D2Q9
  单分布双弛豫格式 + 体力 F = -ρ(∇μ + S∇ψ)。
- 解析实现（ref 零手抄）: `src/tensorlbm/phasefield/soy_two_phase.py::LayeredPoiseuille`。
- 判据: u_x(y) 相对 L2 误差 <15%（owner 精度标准）；
  附加不变式: 静止态 spurious current 衰减、质量守恒、界面宽度 ~ξ。

## ② 方法与实现

- 内核: SOY 自由能两相 D2Q9（`src/tensorlbm/phasefield/soy_two_phase.py`，486 行，
  PR #2611/#2733 已并入 main；R1 壁面 in-place 反射别名缺陷已在 R2 改正）。
- campaign: `scripts/xval_phasefield_mcmp_poiseuille_r2.py`
  - arm A: 自由能参数化（σ/ξ/κ 换算）+ 静止态不变式（spurious current 衰减、质量守恒）
  - arm BC: 通道阶梯 H∈{34,50,66}，uniform 臂 + 黏度对比臂 3:1 / 1:3，steps=6000
  - arm D: round-1 binding（R1 内核 as-shipped 复现 + R1 壁面调度隔离）
  - arm E: 曲界面（Laplace）窗口采样尝试
- 测试: `tests/test_soy_two_phase_poiseuille.py`（14 条，本单独立跑 14 passed / 56.91s）。
- 开源横向（oss_inventory 2026-12-02）:
  - AminZar69/CudaPhaseField（id 52，GPL-3，n315/n330 @ d6181e6）: 三相相场 LBM，
    conservative Allen–Cahn + pressure-evolution——同族，结构可借鉴（arm E 稳定化候选）；
  - PorousMediaSimulation/openLBMPM（id 1，n315/n330 @ 3d84189）: MCMP Shan–Chen +
    颜色梯度，2D-only——异族（伪势多组分），不作迁移源。
  - 结论: OSS 侧无现成「自由能两相 Poiseuille 分层解析对标」实现，仓内 R2 内核
    为唯一实现，无重复实现风险。选型沉淀见
    `docs/m29466/oss_solutions_XVAL-LBM-PHASEFIELD-MCMP-POISEUILLE.md`
    （oss_solutions id=791）。

## ③ 参数表（无量纲数完整）

| 参数 | 值 | 说明 |
|---|---|---|
| 格子 | D2Q9 | 单分布函数 |
| σ（界面张力） | 0.01 | 自由能参数化 |
| ξ（界面宽度） | 4.0 | 格子单位 |
| κ | kappa_from_sigma_xi(σ,ξ) | 双曲率系数（程序换算） |
| G_x（体力） | 1e-5 | 均匀体力 |
| H（通道高） | 34 / 50 / 66 | 阶梯 |
| ν_low : ν_up | 1:1（uniform）/ 3:1 / 1:3 | 对比臂 |
| steps | 6000 | 阶梯步数 |
| 判据 | L2(u) < 15% | owner 精度标准 |

## ④ 对照表（ref vs got + 误差）

（cj6995 全臂复跑数字，程序化注入，零手抄）

| 臂 | H/ny | ref（解析） | got（SOY R2） | L2 误差 | <15% |
|---|---|---|---|---|---|
| uniform | 34 | LayeredPoiseuille | — | — | — |
| uniform | 50 | LayeredPoiseuille | — | — | — |
| uniform | 66 | LayeredPoiseuille | — | — | — |
| contrast 3:1 | 34 | LayeredPoiseuille | — | — | — |
| contrast 3:1 | 50 | LayeredPoiseuille | — | — | — |
| contrast 3:1 | 66 | LayeredPoiseuille | — | — | — |
| contrast 1:3 | 34 | LayeredPoiseuille | — | — | — |
| contrast 1:3 | 50 | LayeredPoiseuille | — | — | — |
| contrast 1:3 | 66 | LayeredPoiseuille | — | — | — |
| D: R1 as-shipped | 46 | LayeredPoiseuille | — | — | — |
| D: R2 内核+R1 壁面 | 46 | LayeredPoiseuille | — | — | — |
| E: Laplace 曲界面 | — | Δp=σκ | — | — | — |

审计独立复现基线（m29206，cj6942/cj6944/cj6948）:
R1 as-shipped 5.4612%；R2 改正壁面 0.021%@16k；3:1 对比 1.5328%（ny=34/4000）。

## ⑤ 收敛性 / 参数敏感性

- 通道阶梯 H∈{34,50,66}（两分辨率以上）: 见 fig4_error_ladder.png；
- 黏度对比 3:1 vs 1:3 对称性: 见 fig3_velocity_profiles.png；
- 静止态不变式（arm A）: spurious current 衰减 + 质量守恒。

## ⑥ 失败模式与工件

- repro_cmd: `PYTHONPATH=src python3 scripts/xval_phasefield_mcmp_poiseuille_r2.py`
  （重计算走 cluster_queue；本单全臂复跑作业 cj6995，n330，8 核，rc=0）
- 工件: `benchmarks/phasefield_mcmp_poiseuille/evidence/m29466/`（results.json + 图）
- 台账: tensor_benchmark_cases 已注册（m29466）；oss_solutions id=791
- 失败模式: arm E（Laplace 曲界面）若仍不达标 → honest-FAIL 留 fail_stage+failure_reason，
  不粉饰；R1 壁面缺陷（in-place 反射别名）为已证伪历史失败模式，R2 已改正。
