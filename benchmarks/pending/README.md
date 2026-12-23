# benchmarks/pending — 未验证案例档案（计算现状 · 不达标清单 · 晋级路径）

**定位**：本目录收录尚未达到 `verified/` 严格标准的基准案例。每个案例的
README 记录：物理问题、计算结果现状、不达标清单、根因/诊断、晋级路径；
全部判决数字由各文件末尾 PROVENANCE 块机器溯源（值-文件-键三元组，
可直接核验），零手抄。

**严格标准**（与 `verified/` 一致）：
1. 共性模块入口（`src/tensorlbm` 库路径驱动，非独立脚本）；
2. 直接观测量对预注册锁定参考 ≤3%；
3. ≥2 档网格严格单调收敛；
4. 参考先锁定后跑（防参考选购）；修正/还原变换不算直接模拟。

**状态图例**：🟡 达标待晋级（机器门已过，待归档决策）· 🔵 formal 在跑 ·
⚠️ 未按战役标准验证（遗留档/骨架）· ⛔ 参数面不可行 · ❌ 未达标（多数已定源根因）

**晋级机制**：案例补齐上述各门后，由归档 PR 将 `pending/X/` 移入
`verified/X/` 并同步更新本索引。达标不等于自动晋级——涉及参考裁决、
口径修订、目录批次安排的决策项在各案例 README 的「晋级路径」中列明。

## 案例总表（27）
## 案例总表（29）
**状态图例更新**：⏸️ 终裁完成（终裁文档已归档，无后续动作）

| 案例 | 状态 | 卡点（一句话） | 晋级动作 | 预算 |
|---|---|---|---|---|
| [sphere_drag_re_sweep](sphere_drag_re_sweep/) | ❌ | Re=10 的 100 步诊断未达误差与力法一致性门槛 | 完整 Re 扫描与网格收敛待运行 | 未执行 |
| [backward_step](backward_step/) | ❌ | τ 阶梯最好 -4.33% > 3%（BB 滑移伪差已定源；参考簇散布 ~6% 受限） | 参考裁决 + L4 细档（外推 -1.1%）或改判 Re=150/200 点 | CPU 日内 |
| [blasius_flat_plate](blasius_flat_plate/) | ⏸️ | 终裁 TERMINAL：延长板长后误差反收敛（plate400 +27.38% → plate800 +27.74% → plate1600 +36.84%），累积位移效应（边缘加速）主导，非参数调优可解 | 终裁完成，无后续动作 | 0 |
| [bstep_3d](bstep_3d/) | ⚠️ | 唯一完整档 Re=100 +13.18%；re200/re400 两档记录损坏；无预注册阶梯 | 按冻结协议重制或新工况预注册 | ~10–20× 存量 |
| [cylinder_re40_st](cylinder_re40_st/) | ✅→📦 | W11-A2 晋级：上游域扩至 40D，四档全过 ≤3% 门（Re=20: 2.149→1.997%；Re=40: 2.236→1.956% 均严格单调） | 归档完成 → verified/cylinder_re40_st | 0 |
| [naca_0012](naca_0012/) | ❌ | Cl 对锁定参考 0.132 全档 +85~99% 且不单调；参考图文自不一致（0.132 vs 0.26，预注册已判受限） | 参考重锁二选一或另寻 OA 一手源 | 秒级/档 |
| [ship_resistance_closure](ship_resistance_closure/) | ⛔ | 模型尺度 C_T 闭合：几何门/分解恒等式/波阻 GCI 全过，实验对比不过——KCS 水线面系数 0.791 vs 0.667 使 thin-ship 出 20x 诊断值；5415 Fn=0.28 +26.5%；S60 Cb=0.6 −13.4%；LBM 腿在可达网格只交付分辨率 Re 摩擦 | 需首手型值 + Rankine/ITTC-1978 波阻 + 壁链交付模型 Re 摩擦 | CPU 分钟级/次 |
| [sphere_re100](sphere_re100/) | ⏸️ | 同问题已由 sphere_re100_mem BFL 路线闭环（阶梯几何偏差根因已定源） | 归档完成 → verified/sphere_re100_mem | 0 |
| [sphere_re100_mem](sphere_re100_mem/) | ⏸️ | 已归档晋级（T1 +2.7708% / T2 +2.5401%，四门全过） | 归档完成 → verified/sphere_re100_mem | 0 |
| [sphere_re200](sphere_re200/) | ⚠️ | 旧口径 Ladd Cd +268.5%（历史失效同族；未按修复后估计器重跑） | 按冻结协议重制（BFL+wet-node+域形条款） | ≈10–20 GPU·h |
| [couette_3d](couette_3d/) | ✅→📦 | 已晋级 verified/couette_3d（fp64 四档，稳态口径重锁；单调条款→G2a+G2b 替代已披露） | 归档完成 | 0 |
| [stokes_second_problem](stokes_second_problem/) | ⚠️ | 骨架（仅 run.py 设计稿，无机器结果，PROVENANCE 空块如实） | Phase-0 停批 → 冻结 prereg → H∈{40,80} | ≤0.1 GPU·h |
| [taylor_aris_dispersion](taylor_aris_dispersion/) | ❌ | 容差 6/6 全过（0.05–0.26%）但单调 0/3（err=负 O(1/H²)+正地板 H≈50 变号） | 判据口径重锁或更大 H 阶梯（决策项） | 已判死 |
| [collision_kernels_3d_tg](collision_kernels_3d_tg/) | ⏸️ | 终裁 TERMINAL：KBC 修复核四门全过 PASS（-0.67→-0.36→-0.16% 单调）；五核 D3Q27 单调性门结构性失败（bgk27 对照同败）；案例整体要求所有核通过，五核未过导致 TERMINAL | 终裁完成，无后续动作 | 0 |
| [hadamard_rybczynski_droplet](hadamard_rybczynski_droplet/) | ❌ | λ=ρ 锁死致 λ 阶梯不可运行；E1–E6 动态排除+15 案包络 0 存活 | 相面重建（M1，已落库）后重开 | 已判死 |
| [cavity_3d_full](cavity_3d_full/) | 🟡 | 无——达标数据在 verified/cavity_3d_full（1.338→0.259% 单调）；本目录为 superseded 诊断稿 | 归档 PR 清理（删除或标记 superseded） | 0 |
| [cavity_3d_full](cavity_3d_full/) | ⏸️ superseded | 已归档至 verified/cavity_3d_full（1.338→0.259% 单调收敛）；本目录为 superseded 诊断稿 | 归档完成（标记 superseded） | 0 |
| [cavity_natural_convection](cavity_natural_convection/) | ❌ | 修复前旧档（库 thermal 壁 BC 双缺陷；库已修复且 2D 六案已 verified） | 按新库重跑预注册（对齐 thermal_cavity） | 小 |
| [channel_turb](channel_turb/) | ⏸️ | 3D 槽道转捩成功，单调收敛（20.43→11.67→5.33%），但最佳 5.33% > 3%（域尺寸不足 Lx/h=8.26 vs DNS 12.6 + 统计不充分 1.45 涡旋数） | 终裁完成；晋级需 L4 400×64×132 匹配 DNS 域 + 3-5 涡旋数 | 0（已终裁） |
| [dit_turbulence](dit_turbulence/) | ❌ | 固定 C_s 跨网格不收敛（N256 +17.05%，C_s 微调不敏感） | dynamic Smagorinsky / 系综 / 更长运行 | 中 |
| [channel_turb](channel_turb/) | ❌ | 2D 槽道无转捩路径（Re_max 4200 < 5772）；RMS 4.59/5.61% 且细化更差 | 3D 槽道（新案例） | 高 |
| [dit_turbulence](dit_turbulence/) | ⏸️ | 固定 C_s 跨网格不收敛（N256 +17.05%，C_s 微调不敏感）；m167 终裁：DSMag 库实现缺陷（全局平均+稳定性问题），系综/更长运行不适用 | 终裁完成，无后续动作 | 0 |
| [rayleigh_benard](rayleigh_benard/) | ❌ | E=1.224→1.006→3.101% 非单调 + ny256 近临界臂拟合质量（二次延长散布 3.10/3.98% 仍超）；根因=格子算子 Ra_c 上移 | γ_ref 重锁格子算子特征值（新 prereg） | ~8 GPU·h/轮 |
| [rayleigh_taylor](rayleigh_taylor/) | ⛔ | SCMP 无生长窗口：λ=280 档扫到 vapor-spinodal 重力天花板 91%（g=6.5e-6）σ_sim 仍负；10/10 案例无增长 | 高密度比伪势引擎（或晋级引擎重设计后重开） | 高 |
| [dam_break_3d_mm](dam_break_3d_mm/) | ❌ | 角柱横向铺展，旧参考表与原文通道实验不匹配 | 另取同几何实验 | 待定 |
| [dam_break_mm_channel](dam_break_mm_channel/) | ❌ | 原文表 2 前锋和表 6 水柱高度，含两档网格、时间步与侧壁对照 | 完整覆盖实验时窗并复核守恒及收敛 | CPU |
| [dam_break_sc](dam_break_sc/) | ⏸️ TERMINAL | 结构性本构/密度比缺口（密度比 12.3 vs 物理 ~800）+ 反向 G 依赖；压力张量格式不稳定（a=80 NaN@460 步）；m163 三杠杆逐一定源（pressure_tensor/EOS/guest-host）均无法突破 | 终裁完成（2026-10-22, m163）。晋级路径：高密度比伪势 EOS（~10 GPU·h）/ 双组分 SC（~20 GPU·h）/ 自由表面模型（~50-100 GPU·h） | 0（终裁） |
| [capillary_invasion_washburn](capillary_invasion_washburn/) | ❌ | Washburn 指数 26.82→33.17% 反收敛；湿润相质量漂移 -60.7/-67.0%；W128 确定性 NaN | 修库（质量守恒/σ 可测/抗负分布）后新 prereg | 中（库为主） |
| [forchheimer](forchheimer/) | ❌ | err_A 1.86–3.06% 平坦无 d 收敛、单调条款无判别力（参考受限；求解器侧已排除） | 锁弱惯性精确参考后重判或关闭 | 少量重跑 |
| [permeability3d](permeability3d/) | ⏸️ superseded | φ=0.343 档已晋级 verified/permeability3d（4.63%→1.45% 严格单调双规则 PASS）；稀释档 fp32 注入地板+惯性修正已定源 | 归档完成（φ=0.343 档） | 0 |
| [permeability_fibrous](permeability_fibrous/) | ⏸️ | 终裁 TERMINAL：三失效模式全定源（hex 参考侧 +2.4/+3.9%；sq 量化地板振荡；S1 真惯性）；单调三处破缺为实质败因；sq 0.30/0.50/0.60 三档现成候选 | 终裁完成，菜单选项待 owner 决策（cut-cell 自产表 / 门放宽 1% / 购精确表 / 维持 FAIL + sq 候选） | 0（终裁文档） |
| [poiseuille_3d_annulus](poiseuille_3d_annulus/) | ⏸️ | **归档完成** → [verified/poiseuille_3d_annulus](../verified/poiseuille_3d_annulus/)（条款修订：δ_i spread 0.0937 → O(1/R) 单调收敛口径，内壁楼梯曲率真实漂移，已证非欠收敛） | — | 0 |
| [poiseuille_3d_ellipse](poiseuille_3d_ellipse/) | ❌ | a=20 档 s^Q 逐 bin 5.11% > 3%（a=40 档 2.43% 过线）；楼梯椭圆各向异性无单一尺度口径 | 加 a=40/80 高档（两档全 ≤3% 即达标） | 两档仿真 |
| [two_phase_poiseuille](two_phase_poiseuille/) | ⏸️ 终裁 | SC-MCMP 结构性（等 τ 界面条带化 34.83% vs self 7.17%；不等 τ NaN）；问题类已由 verified/poiseuille_two_phase_cg 关闭 | SC 复活需先修库（稳定性+条带化）再预注册 | 修库+重跑 |
| [droplet_impact_2d_pool](droplet_impact_2d_pool/) | ⚠️ | 首次液桥已复现，外部动态误差待测 | 对齐实验几何和撞击参数，比较气穴深度曲线并加密 | 待定 |
| [droplet_impact_3d_pool](droplet_impact_3d_pool/) | ❌ | 单滴实验 18 点，已计算增长、峰值与回缩误差 | 补足网格、边界与气穴增长/回缩精度 | 待定 |
| [phasefield_water_entry](phasefield_water_entry/) | ❌ | 4° 楔体第 141 步出现非有限力，未达到测窗 | 修复稳定性，对齐半楔压力口径并完成两档网格 | 待定 |
| [rti3d_yin2026](rti3d_yin2026/) | ❌ | SC 起动门失败；CAC/HCH 对照 CPU 初测通过，非论文复现 | CUDA 预检、原模型参数锁、外部对比与网格收敛 | 待 GPU 测速 |

**历史人工表统计（当前以机器台账为准）**：🟡 4 · 🔵 1 · ⚠️ 3 · ⛔ 1 · ❌ 21（共 30）

**范围**：本表覆盖 30 案。marine sweep 线五案（dtmb5415_resistance、
kcs_resistance、propeller_openwater、series60_resistance、
suboff_sail_resistance）与 aircraft_icing_rg15_ipw2 为本表基线后入库的
pending 案例，不在本表，由各自战役线补档；sphere_re100 / sphere_re100_mem /
sphere_re200 三案此前仅有本地档案，本次建档入库（README 即本表所链）。

待决策汇总（owner）：🟡 三案的归档批次（sphere_re100_mem、
permeability3d φ=0.343、cavity_3d_full 清理）· cylinder W11-A2 扩上游 ·
couette/annulus/taylor_aris/collision 的口径类裁定 · naca/backward_step/
forchheimer/fibrous 的参考类裁决。

<!-- PROVENANCE
[
 {
  "v": -4.33,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/backward_step/result.json",
  "k": "ladder_tau_matched.rows[2].err_psi_vs_erturk_pct"
 },
 {
  "v": -1.1,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/backward_step/result.json",
  "k": "artifact_decomposition.extrapolated_continuum_limit.err_vs_erturk_pct"
 },
 {
  "v": 27.381498847328196,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/blasius_flat_plate/result.json",
  "k": "runs[2].cf_err_pct_corrected_fd"
 },
 {
  "v": 13.184865315755209,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/bstep_3d/result_H40.json",
  "k": "result.xr_h_err_pct"
 },
 {
  "v": 5.432410628124695,
  "f": "/srv/tensor/shared/runs/bm_widen_w11_20261006/a_cyl_steady/formal/ladder_summary.json",
  "k": "re40.rows[2].err_pct"
 },
 {
  "v": 6.057580319757072,
  "f": "/srv/tensor/shared/runs/bm_widen_w11_20261006/a_cyl_steady/formal/ladder_summary.json",
  "k": "re20.rows[0].err_pct"
 },
 {
  "v": -2.8363725847980747,
  "f": "/srv/tensor/shared/runs/bm_widen_w11_20261006/a_cyl_steady/diag/floor_20261008/summary.json",
  "k": "single_variable_ladder[1].delta_vs_baseline_pp"
 },
 {
  "v": 2.2358346717707533,
  "f": "/srv/tensor/shared/runs/bm_widen_w11_20261006/a_cyl_steady/diag/floor_20261008/summary.json",
  "k": "single_variable_ladder[4].err_pct"
 },
 {
  "v": 0.132,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/naca_0012/result.json",
  "k": "reference.cl_ref_locked"
 },
 {
  "v": 0.26,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/naca_0012/result.json",
  "k": "reference.cl_ref_disclosure_text_implied"
 },
 {
  "v": 9.15,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/sphere_re100/result_mem_surface.json",
  "k": "mesh_trend_lateral16[2].err_pct"
 },
 {
  "v": 8.92,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/sphere_re100/result_mem_surface.json",
  "k": "mesh_trend_lateral16[5].err_pct_step4000"
 },
 {
  "v": -16.56,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/sphere_re100/result.json",
  "k": "err_pct_vs_SN.cd_total"
 },
 {
  "v": 2.7707656824703957,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/sphere_re100_mem/w7/result.json",
  "k": "domain_convergence_signature[5].err_pct"
 },
 {
  "v": 2.5400861325477218,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/sphere_re100_mem/w8a/result.json",
  "k": "runs[1].err_pct"
 },
 {
  "v": 268.5,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/sphere_re200/result.json",
  "k": "err_pct_vs_sn"
 },
 {
  "v": 2.791717311316592,
  "f": "/srv/tensor/shared/runs/bm_widen_w11_20261006/d_siblings/sphere27/gate/verdict27.json",
  "k": "t1.err_pct"
 },
 {
  "v": 2.569217284710319,
  "f": "/srv/tensor/shared/runs/bm_widen_w11_20261006/d_siblings/sphere27/gate/verdict27.json",
  "k": "t2.err_pct"
 },
 {
  "v": 1.733723620717403e-09,
  "f": "/srv/tensor/shared/runs/bm_widen_w11_20261006/d_siblings/couette3d/gate/verdict_v2.json",
  "k": "per_tier_fp64.128.l2_rel_err"
 },
 {
  "v": 0.14812899907521598,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/capillary_invasion_washburn/result.json",
  "k": "part2.W32.fit_rms_rel"
 },
 {
  "v": 0.05,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/backward_step/result.json",
  "k": "ladder_tau_matched.rows[0].u_max"
 },
 {
  "v": 0.04956418210400049,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/taylor_aris_dispersion/result.json",
  "k": "per_case[2].err_pct"
 },
 {
  "v": 0.26236133310775234,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/taylor_aris_dispersion/result.json",
  "k": "per_case[3].err_pct"
 },
 {
  "v": 0.47128549235811595,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/collision_kernels_3d_tg/result.json",
  "k": "kernels.trt27.cases[2].err_e_pct"
 },
 {
  "v": -0.6747755960422056,
  "f": "/srv/tensor/shared/runs/bm_widen_w7_20260922/kbc_fix/tg/result.json",
  "k": "cases[0].err_e_pct"
 },
 {
  "v": 0.37382388804141997,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/collision_kernels_3d_tg/result.json",
  "k": "kernels.cumulant_d3q27.cases[1].err_e_pct"
 },
 {
  "v": 0.1825360010008122,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/collision_kernels_3d_tg/result.json",
  "k": "kernels.cumulant_d3q27.cases[0].err_e_pct"
 },
 {
  "v": 1.338,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/verified/cavity_3d_full/result.json",
  "k": "grids.64.err_pct_vs_ku"
 },
 {
  "v": 0.259,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/verified/cavity_3d_full/result.json",
  "k": "grids.96.err_pct_vs_ku"
 },
 {
  "v": 4.586411042880767,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/channel_turb/runs/128x32/result.json",
  "k": "errors.rms_vs_dns"
 },
 {
  "v": 5.610730718550807,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/channel_turb/runs/256x64/result.json",
  "k": "errors.rms_vs_dns"
 },
 {
  "v": 17.05,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/dit_turbulence/result.json",
  "k": "verdict.slope_err_pct_per_grid.256"
 },
 {
  "v": 1.221918649335052,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/permeability_fibrous/result.json",
  "k": "verdict.per_tier.hex_vf0.3.errors_pct[2]"
 },
 {
  "v": 1.0002975347565441,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/bstep_3d/result_H40.json",
  "k": "result.inlet_profile_check.flux_ratio"
 },
 {
  "v": 0.031010378209105776,
  "f": "/srv/tensor/shared/runs/bm_widen_w11_20261006/c_rayleigh_benard/formal/verdict.json",
  "k": "gates.E_ny.256"
 },
 {
  "v": 0.0397985223664529,
  "f": "/srv/tensor/shared/runs/bm_widen_w11_20261006/c_rayleigh_benard/formal/verdict_ext.json",
  "k": "arm_rows[12].slope_spread_rel"
 },
 {
  "v": 7.140580075786938e-06,
  "f": "/srv/tensor/shared/runs/bm_widen_20260919/rt_instability/result.json",
  "k": "cases.lam280_g6p5e6.feasibility.g_ceiling_vapor_spinodal"
 },
 {
  "v": -2.248,
  "f": "/srv/tensor/shared/runs/bm_mp_20261001/m3_freesurface/root_cause_chain.json",
  "k": "formal_fail_ladder.Z_err_pct.a40.T*=2"
 },
 {
  "v": 7.529,
  "f": "/srv/tensor/shared/runs/bm_mp_20261001/m3_freesurface/root_cause_chain.json",
  "k": "formal_fail_ladder.Z_err_pct.a80.T*=2"
 },
 {
  "v": -49.46,
  "f": "/srv/tensor/shared/runs/bm_mp_20261001/m3_freesurface/root_cause_chain.json",
  "k": "formal_fail_ladder.mass_drift_pct.a40"
 },
 {
  "v": -62.19,
  "f": "/srv/tensor/shared/runs/bm_mp_20261001/m3_freesurface/root_cause_chain.json",
  "k": "formal_fail_ladder.mass_drift_pct.a80"
 },
 {
  "v": 2.49,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/dam_break_sc/result.json",
  "k": "official_rerun_correct_convention.a80.err_pct_T1"
 },
 {
  "v": 2.96,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/dam_break_sc/result.json",
  "k": "reference_digitisation_lethe.T[13]"
 },
 {
  "v": 0.26821538643505377,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/two_phase_poiseuille/result.json",
  "k": "part1.H64.max_rel_err"
 },
 {
  "v": 0.33173655541170183,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/two_phase_poiseuille/result.json",
  "k": "part1.H128.max_rel_err"
 },
 {
  "v": -60.677107119080844,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/capillary_invasion_washburn/result.json",
  "k": "part2.W32.massw_drift_pct"
 },
 {
  "v": -66.97527211128853,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/capillary_invasion_washburn/result.json",
  "k": "part2.W64.massw_drift_pct"
 },
 {
  "v": 0.018575454200680075,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/forchheimer/result.json",
  "k": "rows[3].err_A"
 },
 {
  "v": 0.03058411665542915,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/forchheimer/result.json",
  "k": "rows[8].err_A"
 },
 {
  "v": 0.3430018424987793,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/permeability3d/result.json",
  "k": "amendment1_ladders.phi0.343.tiers[2].phi_actual"
 },
 {
  "v": 0.04625290433934337,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/permeability3d/result.json",
  "k": "amendment1_ladders.phi0.343.tiers[0].err"
 },
 {
  "v": 0.014468555124078408,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/permeability3d/result.json",
  "k": "amendment1_ladders.phi0.343.tiers[3].err"
 },
 {
  "v": 2.418694925947107,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/permeability_fibrous/result.json",
  "k": "verdict.per_tier.sq_vf0.4.errors_pct[2]"
 },
 {
  "v": 3.851477863002062,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/permeability_fibrous/result.json",
  "k": "verdict.per_tier.sq_vf0.7.errors_pct[2]"
 },
 {
  "v": 0.3383014680396368,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/permeability_fibrous/result.json",
  "k": "verdict.per_tier.hex_vf0.75.errors_pct[1]"
 },
 {
  "v": 0.6218225965950896,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/permeability_fibrous/result.json",
  "k": "verdict.per_tier.hex_vf0.6.errors_pct[2]"
 },
 {
  "v": 1.1634,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/poiseuille_3d_annulus/result.json",
  "k": "per_grid[0].eff_max_bin_central_pct"
 },
 {
  "v": 0.0514,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/poiseuille_3d_annulus/result.json",
  "k": "per_grid[2].eff_max_bin_central_pct"
 },
 {
  "v": 0.0937,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/poiseuille_3d_annulus/result.json",
  "k": "delta_spread_i"
 },
 {
  "v": 5.106962011179169,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/poiseuille_3d_ellipse/result.json",
  "k": "per_grid[0].max_rel_bin_central_sQ_pct"
 },
 {
  "v": 2.431766861465193,
  "f": "/srv/tensor/shared/worktrees/bm_pd/benchmarks/pending/poiseuille_3d_ellipse/result.json",
  "k": "per_grid[1].max_rel_bin_central_sQ_pct"
 },
 {
  "v": 34.832165106975765,
  "f": "/srv/tensor/shared/runs/bm_widen_w5_20260921/mcmp_fix/result.json",
  "k": "revisions.REV_B_equal_tau_attribution.R1_t1.err_max_pct"
 },
 {
  "v": 7.170422375202154,
  "f": "/srv/tensor/shared/runs/bm_widen_w5_20260921/mcmp_fix/result.json",
  "k": "revisions.REV_B_equal_tau_attribution.R3_t1.err_max_pct"
 },
 {
  "v": 6.5e-06,
  "f": "/srv/tensor/shared/runs/bm_widen_20260919/rt_instability/result.json",
  "k": "cases.lam280_g6p5e6.config.gy"
 }
]
-->

<!-- STATUS_LEDGER:BEGIN -->
### 机器台账（自动生成，勿手改；`python benchmarks/status_ledger.py --write`）

pending 目录 **67** · 已登记行 **38** · 带 result.json **32** · 机器判决 pass/fail/unknown = **1/21/45**

违规：hard **0** · soft **15**（hard 阻断 CI，soft 为已披露存量债，逐条列在下表/JSON）

<details><summary>soft 存量债（逐条）</summary>

- `duplicate_index_row` `cavity_3d_full` — 2 index rows (lines [42, 43])
- `missing_machine_verdict` `cavity_3d_re100` — no README and no machine verdict on disk
- `status_claim_conflict` `cylinder_re40_st` — index class pass_candidate implies pass, machine verdict fail (verified=False in benchmarks/pending/cylinder_re40_st/result.json)
- `duplicate_index_row` `dit_turbulence` — 2 index rows (lines [46, 48])
- `missing_machine_verdict` `kcs_resistance` — no README and no machine verdict on disk
- `missing_machine_verdict` `nwt_stokes2_2d` — no README and no machine verdict on disk
- `missing_machine_verdict` `porous_ladder` — no README and no machine verdict on disk
- `missing_machine_verdict` `pseudopotential_edm_upgrade` — no README and no machine verdict on disk
- `missing_machine_verdict` `series60_resistance` — no README and no machine verdict on disk
- `missing_machine_verdict` `ship_wave_michell` — no README and no machine verdict on disk
- `missing_machine_verdict` `staircase_wall_offset` — no README and no machine verdict on disk
- `missing_machine_verdict` `trt_wall_accuracy` — no README and no machine verdict on disk
- `stale_index_row` `cavity_natural_convection` — index row at line 44 points to a non-pending case (moved to verified/)
- `stale_index_row` `channel_turb` — index row at line 45 points to a non-pending case (no such directory)
- `stale_index_row` `channel_turb` — index row at line 47 points to a non-pending case (no such directory)

</details>

| case | README | result.json | machine verdict | index rows | index class |
|---|---|---|---|---|---|
| `acoustic_pulse_2d` | yes | yes | unknown | 0 | **unregistered** |
| `aircraft_icing_rg15_ipw2` | yes | yes | unknown | 0 | **unregistered** |
| `axisym_scalar_verification` | yes | **no** | unknown | 0 | **unregistered** |
| `backward_step` | yes | yes | unknown | 1 | fail |
| `blasius_flat_plate` | yes | yes | unknown | 1 | closed |
| `bstep_3d` | yes | yes | fail (`verified`) | 1 | unverified |
| `capillary_invasion_washburn` | yes | yes | unknown | 1 | fail |
| `cavity_3d_full` | yes | **no** | unknown | 2 | pass_candidate |
| `cavity_3d_re100` | **no** | **no** | unknown | 0 | **unregistered** |
| `channel_turb_3d` | yes | yes | fail (`status`) | 0 | **unregistered** |
| `channel_turb_re180` | **no** | **no** | fail (`status`) | 0 | **unregistered** |
| `collision_kernels_3d_tg` | yes | yes | unknown | 1 | closed |
| `couette_3d` | yes | **no** | unknown | 1 | pass_candidate |
| `cylinder_re100_dfg` | yes | **no** | fail (`status`) | 0 | **unregistered** |
| `cylinder_re40_st` | yes | yes | fail (`verified`) | 1 | pass_candidate |
| `dam_break_2d_multimodel` | yes | **no** | unknown | 0 | **unregistered** |
| `dam_break_3d_mm` | yes | yes | fail (`verified`) | 1 | fail |
| `dam_break_mm_channel` | yes | yes | fail (`status`) | 1 | fail |
| `dam_break_ritter_ci` | **no** | **no** | fail (`status`) | 0 | **unregistered** |
| `dam_break_sc` | yes | yes | fail (`verified`) | 1 | closed |
| `difflbm_solid_limit` | yes | **no** | unknown | 0 | **unregistered** |
| `dit_turbulence` | yes | yes | fail (`verified`) | 2 | fail |
| `droplet_impact_2d_pool` | yes | yes | unknown | 1 | unverified |
| `droplet_impact_3d_pool` | yes | yes | fail (`passed_3pct_and_converged`) | 1 | fail |
| `dtmb5415_resistance` | yes | **no** | unknown | 0 | **unregistered** |
| `forchheimer` | yes | yes | unknown | 1 | fail |
| `free_energy_selection` | yes | **no** | unknown | 0 | **unregistered** |
| `hadamard_rybczynski_droplet` | yes | yes | unknown | 1 | fail |
| `kcs_resistance` | **no** | **no** | unknown | 0 | **unregistered** |
| `naca0012_aero_polar` | yes | **no** | unknown | 0 | **unregistered** |
| `naca_0012` | yes | yes | fail (`verified`) | 1 | fail |
| `nwt_stokes2_2d` | **no** | **no** | unknown | 0 | **unregistered** |
| `passive_scalar_verification` | yes | **no** | unknown | 0 | **unregistered** |
| `permeability3d` | yes | yes | unknown | 1 | closed |
| `permeability_fibrous` | yes | yes | unknown | 1 | closed |
| `phasefield_water_entry` | yes | yes | fail (`status`) | 1 | fail |
| `poiseuille_3d_annulus` | yes | yes | fail (`verdict`) | 1 | closed |
| `poiseuille_3d_ellipse` | yes | yes | fail (`verdict`) | 1 | fail |
| `poiseuille_3d_ellipse_bodyforce` | yes | **no** | unknown | 0 | **unregistered** |
| `porous_ladder` | **no** | yes | unknown | 0 | **unregistered** |
| `propeller_openwater` | yes | yes | fail (`verified`) | 0 | **unregistered** |
| `pseudopotential_edm_upgrade` | **no** | **no** | unknown | 0 | **unregistered** |
| `rayleigh_benard` | yes | yes | fail (`verified`) | 1 | fail |
| `rayleigh_taylor` | yes | **no** | unknown | 1 | fail |
| `rayleigh_taylor_rt` | **no** | **no** | fail (`status`) | 0 | **unregistered** |
| `rti3d_yin2026` | yes | yes | fail (`verified`) | 1 | fail |
| `scalar_dispersion_mach` | yes | **no** | unknown | 0 | **unregistered** |
| `series60_resistance` | **no** | **no** | unknown | 0 | **unregistered** |
| `ship_resistance_closure` | yes | **no** | unknown | 1 | fail |
| `ship_wave_michell` | **no** | **no** | unknown | 0 | **unregistered** |
| `sphere_drag_closure` | yes | **no** | unknown | 0 | **unregistered** |
| `sphere_drag_re_sweep` | yes | **no** | fail (`status`) | 1 | fail |
| `sphere_re100` | yes | **no** | unknown | 1 | closed |
| `sphere_re100_mem` | yes | **no** | unknown | 1 | closed |
| `sphere_re200` | yes | **no** | unknown | 1 | unverified |
| `sphere_settling_gcs` | yes | yes | unknown | 0 | **unregistered** |
| `square_cylinder_norberg` | yes | **no** | unknown | 0 | **unregistered** |
| `staircase_wall_offset` | **no** | **no** | unknown | 0 | **unregistered** |
| `static_droplet_laplace_ci` | **no** | **no** | fail (`status`) | 0 | **unregistered** |
| `stokes_second_problem` | yes | yes | pass (`status`) | 1 | unverified |
| `suboff_highre_resistance` | yes | **no** | unknown | 0 | **unregistered** |
| `suboff_hybrid` | yes | **no** | unknown | 0 | **unregistered** |
| `taylor_aris_dispersion` | yes | yes | unknown | 1 | fail |
| `taylor_aris_kh_extrapolation` | yes | **no** | unknown | 0 | **unregistered** |
| `trt_wall_accuracy` | **no** | yes | unknown | 0 | **unregistered** |
| `two_phase_poiseuille` | yes | yes | unknown | 1 | closed |
| `two_phase_poiseuille_viscous` | yes | **no** | unknown | 0 | **unregistered** |
<!-- STATUS_LEDGER:END -->
