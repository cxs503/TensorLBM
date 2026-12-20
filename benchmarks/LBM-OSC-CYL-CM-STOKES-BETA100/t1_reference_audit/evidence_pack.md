# lbm-osc-cyl-stokes-beta100 · T1 参考/几何/估计器审计证据包（m33635）

> 本文件由 `benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/build_evidence_pack.py` 程序化生成；所有判据数字从 `data/t1_reference_audit.json` 直读（零手抄）。重新生成：`python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/build_t1_audit.py && python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/build_evidence_pack.py`。

## ① 案例介绍

**物理背景**：固定圆柱置于双周期 D2Q9 盒中，流体受均匀简谐体力 a(t)=a0 cos(omega t)（二阶 Guo 源，仅施加于流体节点）驱动；从力历史一阶谐波提取与加速度同相的惯性力系数 C_I，对标精确非定常 Stokes (1851) 圆柱解。

**参考**：Γ = 1 + 4 K1((1+i)k)/((1+i)k K0((1+i)k))，k = R√(ω/ν) = √(πβ/2)；β=100 时精确值 C_I = 1.159635651277283，声明取整值 1.1596。

**参数表（生产点，D=24）**

| 量 | 值 | 公式 / 来源 |
| --- | --- | --- |
| D_input / D_area / D_halfway | 24 / 23.883285 / 24.772999 | D_area=2√(A/π)；D_halfway=2√((A+P/2)/π) |
| A_solid / P_cells | 448 / 68 | 独立 numpy mask 复算 |
| 盒 | 288×288 (box=12D) | L/D_input=12.0000; L/D_halfway=11.6256 |
| KC / β / Re（名义） | 1.0 / 100.0 / 100.0 | KC=U0T/D；β=D²/(νT)；Re=KC·β |
| KC / β / Re（halfway 实测） | 0.960429 / 106.545392 / 102.329253 | 由 verdict got 反算 |
| T / ω / a0 | 600.0 / 0.0104719755 / 4.1887902048e-04 | T=KC·D/u0；ω=2π/T；a0=ω·u0 |
| ν / τ / Ma | 0.009600 / 0.528800 / 0.069282 | ν=D²/(βT)；τ=0.5+3ν；Ma=u0√3 |
| Stokes 层 δ/R / δ_cells | 0.112838 / 1.354055 | δ/R=2/√(πβ) |
| 步数 / 拟合窗 | 2700 / transient 1.5 + measure 3.0 周期 | 整数周期正交基 |
| a0_measured / a0_nominal | 0.9913624531 | verdict got |
| 实测主量 C_I(E1, D_halfway) | 1.5121480190 | verdict.json got.C_I_E1_halfway |

## ② 怎么做的

1. **参考四路独立复算**（先于任何求解器工作）：(a) 仓内 `stokes_cylinder_coefficients(100)`（scipy kv float64）；(b) mpmath `besselk` 50 位十进制；(c) 大 |z| 渐近级数 K1/K0（DLMF 10.40.2，30 项）；(d) 积分表示 K_ν(z)=∫₀^∞ e^(-z cosh t) cosh(νt) dt（DLMF 10.32.9，scipy quad 实虚部分别积分）。另核对声明取整 1.1596 与首阶渐近 1+√(8/π)/√β。
2. **口径复核**：从名义参数与 verdict got 反算 T、ω、a0、ν、τ、Ma、β、KC、Re、Stokes 层；独立 numpy 重建 D=24 圆 mask 复算 A、P、D_area、D_halfway 与体积；用 `fsi_added_mass.potential_added_mass` 在同 mask 同域（12D 与 8D）计算势流 C_a 参考并做盒周期敏感性。
3. **估计器审计**：在整数周期窗上做合成信号（dc+1/2 阶谐波）最小二乘回归（检查系数回收误差与基正交性）；核对 `C_I_area/C_I_half=(V_half/V_area)` 与`C_I(measured a0)=C_I(a0_nom)·a0_nom/a0_meas` 恒等式；核对 E1 wet-node 与legacy、E1 与 E2 面力差；在 D=8 与 D=12 短算例上（同一 `run_arm` 代码路径）做独立离散动量收支 F=a(t)N_fluid−dP_f/dt 检查，写入 `data/momentum_budget_audit.json`。
4. **文献**：`fetch_literature.py` 从 Crossref/OpenAlex REST API 按 DOI 拉取题录与摘要原文（零手抄），落盘 `data/literature_records.json`；证据包按条给出原文引句与定量对话数字。
5. **机检**：`check_evidence_pack.py` 对本包与审计 JSON 做机器校验并写 `data/evidence_pack_check.json`。

工具链：TensorLBM `oscillatory_cylinder_inertia` / `momentum_exchange` / `boussinesq` / `fsi_added_mass`；numpy/scipy/mpmath/matplotlib；Python 3.11。

## ③ 计算结果

### 表 1 · 参考四路独立复算（β=100）

| 方法 | C_I | C_Q | |ΔC_I| vs 高位精确值 | 锚 |
| --- | ---: | ---: | ---: | --- |
| repo_stokes_cylinder_coefficients_scipy_kv_float64 | 1.159635651277283 | 0.165879884886391 | 6.778e-17 | src/tensorlbm/oscillatory_cylinder_inertia.py::stokes_cylinder_coefficients |
| mpmath_besselk_50dps | 1.159635651277283 | 0.165879884886391 | 0.000e+00 | docs/m33584/reference_check.json::Gamma_real |
| asymptotic_bessel_ratio_30terms | 1.159635651277283 | 0.165879884886391 | 1.077e-17 | DLMF 10.40.2 asymptotic expansion of K_nu(z) |
| integral_representation_quad | 1.159635651277283 | 0.165879884886391 | 6.778e-17 | DLMF 10.32.9 K_nu(z)=int_0^inf exp(-z cosh t) cosh(nu t) dt |

- 四路最大 |ΔC_I| = **6.778e-17** ≤ 1e-12；机检通过：**True**。
- 声明取整值 1.1596 与精确值差 3.565e-05（相对 3.074e-05，不影响判据）。
- 大 β 首阶渐近 1+√(8/π)/√β = 1.159576912161，与精确值相对差 5.065e-05；精确粘性修正 = +15.9636%（系数 1.596357·β^(-1/2)）。

### 表 2 · 口径审计（β / KC / Re / 直径 / 盒 / 拟合窗）

| 口径 | 公式 | 值 | 锚 | 机检 |
| --- | --- | --- | --- | --- |
| β | beta = D^2/(nu*T) = Re/KC = omega*D^2/(2*pi*nu) | 名义 100.0；halfway 106.545392；area 99.029742 | src/tensorlbm/oscillatory_cylinder_inertia.py:469 | PASS |
| k / δ | k = R*sqrt(omega/nu) = sqrt(pi*beta/2); delta/R = 2/sqrt(pi*beta); delta_cells = D/sqrt(pi*beta) | k=12.533141; δ/R=0.112838; δ=1.3541 格 | src/tensorlbm/oscillatory_cylinder_inertia.py:329 | PASS |
| KC | KC = U0*T/D = 2*pi*U0/(omega*D) | 名义 1.0；halfway 0.960429（verdict 0.960429） | src/tensorlbm/oscillatory_cylinder_inertia.py:468 | PASS |
| Re | Re = U0*D/nu = KC*beta | 名义 100.0=KC·β；halfway 102.3293 | src/tensorlbm/oscillatory_cylinder_inertia.py:370 | PASS |
| D_halfway | 2√((A+P/2)/π) | 24.772999（verdict 24.772999） | src/tensorlbm/oscillatory_cylinder_inertia.py:119 | PASS |
| D_area | 2√(A/π) | 23.883285（verdict 23.883285） | src/tensorlbm/oscillatory_cylinder_inertia.py:119 | PASS |
| 盒约束 | nx=int(round(box·D)) 周期 | 288×288; box=12D; L/D_half=11.6256; 固相分数=0.005401 | src/tensorlbm/oscillatory_cylinder_inertia.py:363 | PASS |
| 拟合窗 | y(t) = dc + sum_{k=1..2} [c_k cos(k*omega*t) + s_k sin(k*omega*t)]; transient=1.5 periods discarded, measure=3.0 integer periods kept | n=1800 样本（3 整数周期）; 生产残差 0.151493 | src/tensorlbm/oscillatory_cylinder_inertia.py:221 | PASS |

- 直径/β 口径敏感性：β 由 D_input/D_area/D_halfway 分别取 100 / 99.0297 / 106.5454 时，精确参考相对变化最大 0.4298%；远小于 30.4% 的实测偏差。
- 同一盒势流参考（同 mask/同域，`potential_added_mass`）：box=12D c_a_raw=1.033950，面积基 1.044081，halfway 基 0.970432；box=8D 时 c_a_raw=1.020084。

### 表 3 · 估计器与力积分审计

| 检查 | 结果 | 判据 |
| --- | --- | --- |
| 合成谐波系数回收最大误差 | 3.331e-16 | PASS |
| 整数周期基正交性 mean(cos·sin) | 3.947e-18 | ≈0 |
| 非整数窗(2.25T) mean(cos·sin) | 0.035366 | 泄漏诊断 |
| C_I_area/C_I_half vs V_half/V_area | 1.075892857143 vs 1.075892857143（Δ=0.00e+00） | PASS |
| C_I(measured a0) 恒等式 | 比值 1.008712804109 vs 1.008712804109（Δ=0.00e+00） | PASS |
| wet-node E1 vs legacy E1 | |ΔC_I|=1.776e-15 | 机器精度一致 |
| E1 vs E2 traction | 相对差 15.941% | 交叉检查 |
| 动量收支 D=8 | E1=1.483089 vs budget=1.479858（0.218%） | 点残差 rms/σF=0.0169 |
| 动量收支 D=12 | E1=1.497534 vs budget=1.494977（0.171%） | 点残差 rms/σF=0.0112 |
| 生产窗敏感区间 | 1.506466–1.551755（宽度 3.00%） | 非判据，诊断 |
| 生产拟合残差 | 0.151493 | 非线性/历史成分 O(15%) |

### 表 4 · 逐项误差（全部数字来自 verdict.json / summary.json）

| 量 | C_I | vs 精确 Stokes 1.159636 | vs 声明 1.1596 | <10%? | <15%? | <3%? |
| --- | ---: | ---: | ---: | :---: | :---: | :---: |
| C_I(E1 wet-node, D_halfway) D=24 [headline] | 1.5121480190 | +30.3985% | +30.4026% | ✗ | ✗ | ✗ |
| C_I(E1 legacy all-solid, D_halfway) D=24 | 1.5121480190 | +30.3985% | +30.4026% | ✗ | ✗ | ✗ |
| C_I(E1, D_area) D=24 | 1.6269092526 | +40.2949% | +40.2992% | ✗ | ✗ | ✗ |
| C_I(E2 traction, D_halfway) D=24 | 1.7531960548 | +51.1851% | +51.1897% | ✗ | ✗ | ✗ |
| C_I(E1, D_halfway, measured a0) D=24 | 1.5253230684 | +31.5347% | +31.5387% | ✗ | ✗ | ✗ |
| C_I(E1, D_halfway) D=16 | 1.3958447363 | +20.3693% | +20.3730% | ✗ | ✗ | ✗ |
| C_I(E1, D_halfway) D=24 box=8D | 1.2833143666 | +10.6653% | +10.6687% | ✗ | ✓ | ✗ |
| C_I(E1, D_halfway) D=24 spin-up 10 periods | 1.3393233129 | +15.4952% | +15.4987% | ✗ | ✗ | ✗ |
| C_I(E1, D_halfway) D=24 spin-up 20 periods | 1.3277377507 | +14.4961% | +14.4996% | ✗ | ✓ | ✗ |
| C_I(E1, D_halfway) D=12 BGK | 1.4338625944 | +23.6477% | +23.6515% | ✗ | ✗ | ✗ |
| C_I(E1, D_halfway) D=12 MRT | 1.4946205307 | +28.8871% | +28.8910% | ✗ | ✗ | ✗ |
| C_I(E1, D_halfway) D=12 spin-up 10 periods | 1.3752382941 | +18.5923% | +18.5959% | ✗ | ✗ | ✗ |

- **主量**：C_I(E1, D_halfway, D=24) = 1.5121480190，vs 声明参考 1.1596 相对误差 **30.4026%**（vs 精确 1.1596356513 为 30.3985%）；容差 10% 未达 ⇒ verdict **FAIL**（honest，未改参考/容差）。

## ④ 结果图

![参考曲线](figures/fig1_reference_curve.png)

图 1 · 精确非定常 Stokes C_I(β) 曲线、大 β 首阶渐近、势流极限 C_a=1、声明参考与 ±10% 带、实测 D=24 主量。

![几何与口径](figures/fig2_geometry_conventions.png)

图 2 · 左：D=24 阶梯圆 mask 与 D_input / D_area / D_halfway 三个直径约定；右：不同几何/估计器约定下的 C_I 对比。

![逐项误差](figures/fig3_error_budget.png)

图 3 · 全部诊断臂相对声明参考 1.1596 的误差（10%/15%/3% 参考线）。

![动量收支](figures/fig4_momentum_budget.png)

图 4 · D=8/12 短算例：E1 动量交换与独立离散动量收支 F=a(t)N_fluid−dP/dt 的 C_I 对比及残差。

**未附场量云图的原因（honest 披露）**：T1 是参考/几何/估计器审计；`run_arm` 的返回契约只保留力与盒均值动量历史，不含全场快照；本审计未新跑 D=24 全场。场量证据不构成本单判据。

## ⑤ 注意点（局限与适用范围）

1. Production D=24 trace is not tracked in this checkout; the momentum-budget cross-check is run at D=8 (12.1 s) and D=12 (26.1 s) on the same code path, not D=24.
2. Exact unsteady Stokes is linear, unbounded and small-KC; the production point Re=100, KC=1, beta=100 and the periodic box are outside its strict assumptions, so its value cannot by itself diagnose the solver gap.
3. Staircase geometry: D_input=24, D_area=23.8833, D_halfway=24.7730; the 3.72% area-to-halfway diameter split is 7.59% in C_I (D^2 scaling), so the geometry convention alone shifts C_I by ~7.6%.
4. First-harmonic fit residual on the production force trace is 0.1515 (15.1% of signal std) and the window sensitivity range is 1.5065-1.5518; the linear-response decomposition is therefore only approximate at KC=1.
5. Literature quotes are Crossref/OpenAlex abstract/title strings fetched on 2026-12-20 (data/literature_records.json); original PDFs were not available offline. The Stokes (1851) record has a title-only quote plus the formula anchor.
6. Periodic box confinement changes both the measured C_I and the potential reference; no closed-form periodic-image correction was adopted (the same-mask/domain potential solve is reported instead).
7. No reference, tolerance, geometry convention or fit window was modified to alter the FAIL verdict.

## ⑥ 误差判定（逐项，是否 <3%）

| 关键量 | 实测 C_I | 基准 1.1596 | 相对误差 | <15%? | <3%? |
| --- | ---: | ---: | ---: | :---: | :---: |
| C_I(E1 wet-node, D_halfway) D=24 [headline] | 1.512148 | 1.1596 | +30.4026% | ✗ | ✗ |
| C_I(E1, D_area) D=24 | 1.626909 | 1.1596 | +40.2992% | ✗ | ✗ |
| C_I(E2 traction, D_halfway) D=24 | 1.753196 | 1.1596 | +51.1897% | ✗ | ✗ |
| C_I(E1, D_halfway, measured a0) D=24 | 1.525323 | 1.1596 | +31.5387% | ✗ | ✗ |
| C_I(E1, D_halfway) D=16 | 1.395845 | 1.1596 | +20.3730% | ✗ | ✗ |
| C_I(E1, D_halfway) D=24 box=8D | 1.283314 | 1.1596 | +10.6687% | ✓ | ✗ |

**是否 <3%：否。** 主量相对误差 30.4026%（vs 精确参考 30.3985%），远大于 3%；是否 <15%：**否**。误差判定为 **FAIL（honest）**；本单未改参考值、容差、几何约定或拟合窗，不将任何诊断臂替代主量。

## ⑦ 文献定量对话（≥5 篇，含原文引句）

文献记录数 **10**，含引句 **10**（要求 ≥5）；全部由 Crossref/OpenAlex 按 DOI 机器拉取（retrieved 2026-12-20T20:23:11.620450+00:00）。

| # | 文献 | DOI | 引句来源 | 引句（原文） | 定量对话 |
| ---: | --- | --- | --- | --- | --- |
| 1 | Stokes, G. G. (1851). On the effect of the internal friction of fluids on the motion of pendulums. Transactions of the Cambridge Philosophical Society, 9, 8-106. (2009) On the Effect of the Internal Friction of Fluids on the Motion of Pendulums, Mathematical and Physical Papers , 1-10 | 10.1017/cbo9780511702266.002 | title_only | On the Effect of the Internal Friction of Fluids on the Motion of Pendulums | Stokes' exact solution gives C_I(100)=1.1596356513, i.e. 15.9636% above the inviscid potential value C_a=1; our measured 1.512148 is 30.40% above this exact value, 2.21x the entire viscous correction. |
| 2 | J.R. Morison; J.W. Johnson; S.A. Schaaf (1950) The Force Exerted by Surface Waves on Piles, Journal of Petroleum Technology 2, 149-154 | 10.2118/950149-g | crossref_abstract | The force exerted by unbroken surface waves on a cylindrical object, such asa pile, which extends from the bottom upward above the wave crest, is made upof two components, namely:A drag force proportional to the square of the velocity which may berepresented by a drag coefficient having substantially the same value as forsteady flow, andA virtual mass force proportional to the horizontal component of theaccelerative force exerted on the mass of water displaced by the pile. These relationships follow directly from wave theory and have been confirmedby measurements in the Fluid Mechanics Laboratory of the University ofCalifornia, Berkeley. The maximum force exerted by breakers or incipient breakers is impulsive innature, reaching a value much greater than that produced by unbroken waves butenduring for only a short time interval. This impulsive force represents theultimate development of the accelerative force and is produced by the steepwave front and large horizontal acceleration at the front of a breaker. Thisimpulsive force greatly exceeds the drag force computed from the particlevelocities of the breaker. The reader is cautioned that these preliminary results are applicable only tosingle piles without bracing and are likely to be modified somewhat wheremultiple piles are driven, one within the influence of the other or wheremultiple piles are connected by submerged bracing. This paper is essentially apreliminary report submitted at this time because of the current importance ofwave forces in the design of offshore structures. An extended series ofadditional experiments is planned for the near future. Theoretical Relationships For the sake of simplicity of treatment, the theory will be developed fromthe equations for waves of small amplitude. T.P.2846 | Morison's virtual-mass term assumes an ambient pressure gradient -rho*dU/dt. In a body-force-driven periodic box that Froude-Krylov term cancels with the body-force potential, so the invariant is C_I=Re(Gamma)=1.159636, not C_M=1+C_I=2.159636. Mis-reading the reference as Morison C_M would turn the 30.40% error into 29.98% (opposite sign); the reference must stay C_I. |
| 3 | Chang-Yi Wang (1968) On high-frequency oscillatory viscous flows, Journal of Fluid Mechanics 32, 55-68 | 10.1017/s0022112068000583 | crossref_abstract | The equations governing high-frequency oscillatory viscous flows are investigated through the separation of the steady and the unsteady parts. All Reynolds number ranges are studied and the orders of magnitude of the steady streaming produced by the Reynolds stresses are established.The oscillating circular cylinder at low Reynolds numbers is studied through the method of inner and outer expansions. Steady recirculating cells exist near the cylinder. The results compare very well with experiments. Analytic expressions for the streamfunction and the drag coefficient are obtained.The oscillating flow towards an infinite plate is investigated in detail. The steady streaming is caused by the steady component of the Reynolds stress. The pressure gradient always causes reverse flow near the solid boundary. | Wang's high-frequency inner/outer expansion yields the large-beta series; its leading term 1+sqrt(8/pi)/sqrt(beta)=1.1595769122 differs from the exact 1.1596356513 by only 5.874e-05 (0.0051%), and the exact correction scales as 1.5964*beta^(-1/2). At beta=100 this first-order boundary-layer correction is +15.96%, far below the measured +30.40% excess. |
| 4 | H. Honji (1981) Streaked flow around an oscillating circular cylinder, Journal of Fluid Mechanics 107, 509-520 | 10.1017/s0022112081001894 | crossref_abstract | When a circular cylinder oscillates transversely in water at rest, a three-dimensional streaming flow streaked with the chains of separated dye sheets is produced over a certain range of amplitude of the oscillation. This paper reports observations of this three-dimensional flow instability. | Honji reports a 3-D streaming instability for a transversely oscillating cylinder. Our D2Q9 domain is strictly 2-D, so this 3-D instability cannot be represented; it can affect drag/higher harmonics but not by adding a 2-D in-phase potential force, so it is not a candidate explanation for the +30.4% in-phase excess. |
| 5 | A. A. Zick; G. M. Homsy (1982) Stokes flow through periodic arrays of spheres, Journal of Fluid Mechanics 115, 13-26 | 10.1017/s0022112082000627 | crossref_abstract | We treat the problem of slow flow through a periodic array of spheres. Our interest is in the drag force exerted on the array, and hence the permeability of such arrays. It is shown to be convenient to formulate the problem as a set of two-dimensional integral equations for the unknown surface stress vector, thus lowering the dimension of the problem. This set is solved numerically to obtain the drag as a function of particle concentration and packing characteristics. Results are given over the full concentration range for simple cubic, body-centred cubic and face-centred cubic arrays and these agree well with previous limited experimental, asymptotic and numerical results. | Periodic arrays alter the hydrodynamic force (Zick & Homsy). In our box ladder the LBM C_I falls -15.13% from box=12D (1.512148) to box=8D (1.283314), while the same-mask potential coefficient changes only -1.34% (1.033950 -> 1.020084). Even box=8D remains 10.67% above the exact Stokes reference, so periodic images cannot explain the +30.40% excess. |
| 6 | P. W. Bearman; M. J. Downie; J. M. R. Graham; E. D. Obasaju (1985) Forces on cylinders in viscous oscillatory flow at low Keulegan-Carpenter numbers, Journal of Fluid Mechanics 154, 337-356 | 10.1017/s0022112085001562 | crossref_abstract | This paper presents a comparison between theory and experiment for the in-line forces on cylinders of general cross-section in planar oscillatory flows of small amplitude. The theoretical analysis evaluates corrections to the standard inviscid inertial force at low Keulegan-Carpenter numbers which arise from the presence of viscous laminar boundary layers and from the development of vortex shedding. The boundary-layer contribution due to both skin friction and displacement effects is calculated to first order in the Stokes parameter β−½. The contribution to the in-line force from separation and vortex shedding, for which the results presented only apply to sharp-edged bodies, is taken from previous work on vortex shedding from isolated edges using the discrete vortex modelling technique. The resulting force has components both in phase with the fluid acceleration (inertia) and in phase with the velocity (drag).The theoretical results are compared to measurements taken in a [xcup ]-tube water channel on a number of cylinders of different cross-section including circular cylinders and sharp-edged sections. The comparisons suggest that the theory is valid for Keulegan–Carpenter numbers below about 3 and for moderately high values of the β parameter. | Bearman et al. evaluate the laminar boundary-layer correction to first order in beta^(-1/2) and state validity for KC below about 3. Our KC=1 lies in that range; the exact Stokes correction (C_I-1)*sqrt(beta)=1.5964 confirms the beta^(-1/2) order. The measured excess 30.40% is 2.21x the whole first-order correction, so boundary-layer physics alone cannot explain it. |
| 7 | Turgut Sarpkaya (1986) Force on a circular cylinder in viscous oscillatory flow at low Keulegan—Carpenter numbers, Journal of Fluid Mechanics 165, 61-71 | 10.1017/s0022112086002999 | crossref_abstract | This paper presents the in-line force coefficients for circular cylinders in planar oscillatory flows of small amplitude. The results are compared with the theoretical predictions of Stokes (1851) and Wang (1968). For two-dimensional, attached- and laminar-flow conditions the data are, as expected, in good agreement with the Stokes–Wang analysis. The oscillatory viscous flow becomes unstable to axially periodic vortices above a critical Keulegan–Carpenter number K ( K = U m T / D , U m = the maximum velocity in a cycle, T = the period of flow oscillation, and D = the diameter of the circular cylinder) for a given β (β = Re / K = D 2 / vT , Re = U m D / v , and v = the kinematic viscosity of fluid) as shown experimentally by Honji (1981) and theoretically by Hall (1984). The present investigation has shown that the Keulegan—Carpenter number at which the drag coefficient Cd deviates rather abruptly from the Stokes—Wang prediction nearly corresponds to the critical K at which the vortical instability occurs. | Sarpkaya uses exactly our similarity numbers (K=U_m*T/D, beta=Re/K=D^2/(nu*T); nominal Re=100.0=KC*beta=1.0*100.0) and reports that attached laminar 2-D data agree with the Stokes-Wang analysis. Our nominal point (KC=1, beta=100) is in that attached low-KC regime, so the Stokes reference choice is consistent; the 30.40% excess must be sought in solver/finite-Re/confinement effects. |
| 8 | Anthony J. C. Ladd (1994) Numerical simulations of particulate suspensions via a discretized Boltzmann equation. Part 1. Theoretical foundation, Journal of Fluid Mechanics 271, 285-309 | 10.1017/s0022112094001771 | crossref_abstract | A new and very general technique for simulating solid–fluid suspensions is described; its most important feature is that the computational cost scales linearly with the number of particles. The method combines Newtonian dynamics of the solid particles with a discretized Boltzmann equation for the fluid phase; the many-body hydrodynamic interactions are fully accounted for, both in the creeping-flow regime and at higher Reynolds numbers. Brownian motion of the solid particles arises spontaneously from stochastic fluctuations in the fluid stress tensor, rather than from random forces or displacements applied directly to the particles. In this paper, the theoretical foundations of the technique are laid out, illustrated by simple analytical and numerical examples; in a companion paper (Part 2), extensive numerical tests of the method, for stationary flows, time-dependent flows, and finite-Reynolds-number flows, are reported. | Ladd's momentum-exchange coupling is the method implemented by E1 (2*c_q*f_q over fluid-to-solid links). The independent discrete momentum budget F=a(t)*N_fluid-dP/dt agrees with E1 to 0.218% (D=8) and 0.171% (D=12) in the headline cosine coefficient, so the force integration factor/sign/units are self-consistent; the 30.40% gap is not an estimator bookkeeping error. |
| 9 | Zhaoli Guo; Chuguang Zheng; Baochang Shi (2002) Discrete lattice effects on the forcing term in the lattice Boltzmann method, Physical Review E 65, | 10.1103/physreve.65.046308 | openalex_abstract | We show that discrete lattice effects must be considered in the introduction of a force into the lattice Boltzmann equation. A representation of the forcing term is then proposed. With the representation, the Navier-Stokes equation is derived from the lattice Boltzmann equation through the Chapman-Enskog expansion. Several other existing force treatments are also examined. | Guo et al. show that discrete lattice effects must be included in the forcing term. Our implementation uses that source applied to fluid nodes only; the exact-momentum Guo control changes D=12 C_I by 2.625e-09, so forcing/unit implementation is excluded as the cause of the 30.40% excess. |
| 10 | Farah Rashid; Magnus Vartdal; John Grue (2011) Oscillating cylinder in viscous fluid: calculation of flow patterns and forces, Journal of Engineering Mathematics 70, 281-295 | 10.1007/s10665-010-9395-7 | openalex_abstract | Laminar and large-eddy-simulation (LES) calculations with the dynamic Smagorinsky model evaluate the flow and force on an oscillating cylinder of diameter D = 2R in otherwise calm fluid, for β = D 2/νT in the range 197–61400 and Keulegan–Carpenter number K = U m T/D in the range 0.5–8 (ν kinematic viscosity, T oscillation period, U m maximal velocity). Calculations resolving the streakline patterns of the Honji instability exemplify the local flow structures in the cylinder boundary layer (β ~ 197–300, K ~ 2) but show that the drag and inertia force are not affected by the instability. The present force calculations conform with the classical Stokes–Wang solution for all cases below flow separation corresponding to K < 2 (with β < 61400). The LES calculations of flow separation and vortical flow resolve the flow physics containing a large range of motion scales; it is shown that the energy in the temporal turbulent fluctuations (in fixed points) are resolved. Accurate calculation of the flow separation occurring for K > 2 has strong implication for the force on the cylinder. Present calculations of the force coefficients for K up to 4 and β = 11240 are in agreement with experiments by Otter (Appl Ocean Res 12:153–155, 1990). Drag coeffients when flow separation occurs are smaller than found in U-tube experiments. Inertia coefficients show strong decline for large K (up to 8) and moderate β = 1035 but is close to unity for K = 4 and β = 11240. The finest grid has 2.2 × 106 cells, finest radial Δr/R = 0.0002, number of points along the cylinder circumference of 180, Δz/R = 0.044 and a time step of 0.0005T. | Rashid et al. (beta=197-61400, K=0.5-8) report force calculations conforming to the classical Stokes-Wang solution for all K<2 below separation. Our K=1 satisfies K<2, but beta=100 sits below their lower bound 197 by a factor 2; the reference remains applicable in trend but our point is outside their verified parameter box. |

文献定量对话要点汇总：

- **stokes1851**：Stokes' exact solution gives C_I(100)=1.1596356513, i.e. 15.9636% above the inviscid potential value C_a=1; our measured 1.512148 is 30.40% above this exact value, 2.21x the entire viscous correction.
- **morison1950**：Morison's virtual-mass term assumes an ambient pressure gradient -rho*dU/dt. In a body-force-driven periodic box that Froude-Krylov term cancels with the body-force potential, so the invariant is C_I=Re(Gamma)=1.159636, not C_M=1+C_I=2.159636. Mis-reading the reference as Morison C_M would turn the 30.40% error into 29.98% (opposite sign); the reference must stay C_I.
- **wang1968**：Wang's high-frequency inner/outer expansion yields the large-beta series; its leading term 1+sqrt(8/pi)/sqrt(beta)=1.1595769122 differs from the exact 1.1596356513 by only 5.874e-05 (0.0051%), and the exact correction scales as 1.5964*beta^(-1/2). At beta=100 this first-order boundary-layer correction is +15.96%, far below the measured +30.40% excess.
- **honji1981**：Honji reports a 3-D streaming instability for a transversely oscillating cylinder. Our D2Q9 domain is strictly 2-D, so this 3-D instability cannot be represented; it can affect drag/higher harmonics but not by adding a 2-D in-phase potential force, so it is not a candidate explanation for the +30.4% in-phase excess.
- **zick1982**：Periodic arrays alter the hydrodynamic force (Zick & Homsy). In our box ladder the LBM C_I falls -15.13% from box=12D (1.512148) to box=8D (1.283314), while the same-mask potential coefficient changes only -1.34% (1.033950 -> 1.020084). Even box=8D remains 10.67% above the exact Stokes reference, so periodic images cannot explain the +30.40% excess.
- **bearman1985**：Bearman et al. evaluate the laminar boundary-layer correction to first order in beta^(-1/2) and state validity for KC below about 3. Our KC=1 lies in that range; the exact Stokes correction (C_I-1)*sqrt(beta)=1.5964 confirms the beta^(-1/2) order. The measured excess 30.40% is 2.21x the whole first-order correction, so boundary-layer physics alone cannot explain it.
- **sarpkaya1986**：Sarpkaya uses exactly our similarity numbers (K=U_m*T/D, beta=Re/K=D^2/(nu*T); nominal Re=100.0=KC*beta=1.0*100.0) and reports that attached laminar 2-D data agree with the Stokes-Wang analysis. Our nominal point (KC=1, beta=100) is in that attached low-KC regime, so the Stokes reference choice is consistent; the 30.40% excess must be sought in solver/finite-Re/confinement effects.
- **ladd1994**：Ladd's momentum-exchange coupling is the method implemented by E1 (2*c_q*f_q over fluid-to-solid links). The independent discrete momentum budget F=a(t)*N_fluid-dP/dt agrees with E1 to 0.218% (D=8) and 0.171% (D=12) in the headline cosine coefficient, so the force integration factor/sign/units are self-consistent; the 30.40% gap is not an estimator bookkeeping error.
- **guo2002**：Guo et al. show that discrete lattice effects must be included in the forcing term. Our implementation uses that source applied to fluid nodes only; the exact-momentum Guo control changes D=12 C_I by 2.625e-09, so forcing/unit implementation is excluded as the cause of the 30.40% excess.
- **rashid2010**：Rashid et al. (beta=197-61400, K=0.5-8) report force calculations conforming to the classical Stokes-Wang solution for all K<2 below separation. Our K=1 satisfies K<2, but beta=100 sits below their lower bound 197 by a factor 2; the reference remains applicable in trend but our point is outside their verified parameter box.

## ⑧ 机检与复现

- 机检结果：**23/23 通过**（pass_fraction = 1.0000，PASS_100），明细见 `data/evidence_pack_check.json`。

| # | 检查项 | 结果 |
| ---: | --- | --- |
| 1 | artifact_audit_json_exists | PASS |
| 2 | artifact_evidence_pack_exists | PASS |
| 3 | reference_fresh_scipy_matches_json | PASS |
| 4 | reference_four_way_agreement | PASS |
| 5 | declared_rounding_consistent | PASS |
| 6 | conventions_have_formula | PASS |
| 7 | convention_anchors_resolve | PASS |
| 8 | code_anchors_resolve | PASS |
| 9 | geometry_recompute_matches_verdict | PASS |
| 10 | beta_kc_a0_recompute_matches_verdict | PASS |
| 11 | harmonic_synthetic_checks_pass | PASS |
| 12 | estimator_identity_checks_pass | PASS |
| 13 | momentum_budget_audit_consistent | PASS |
| 14 | error_table_arithmetic_and_verdict_source | PASS |
| 15 | literature_at_least_5_with_quotes | PASS |
| 16 | literature_quotes_match_records_json | PASS |
| 17 | evidence_pack_required_sections | PASS |
| 18 | evidence_pack_numbers_from_json | PASS |
| 19 | evidence_pack_figures_exist | PASS |
| 20 | error_judgment_explicit | PASS |
| 21 | benchmark_source_files_unchanged | PASS |
| 22 | no_reference_or_tolerance_change | PASS |
| 23 | no_forbidden_report_reference | PASS |

复现命令：

```bash
python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/fetch_literature.py
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/run_momentum_budget_audit.py
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/build_t1_audit.py
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/build_evidence_pack.py
python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/check_evidence_pack.py
```

源文件 SHA256（证明未改基准参考/容差）：

```json
{
  "benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/case.json": "5b81030d46a14b3ea834bad7c5c2c9a2a36464b64d887d1ff70639b9110f4b10",
  "benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/verdict.json": "572e151cd84a34d9e1fbb85f1476eb5a1e1346e7d517fabfaf9fb67e1c107889",
  "benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/run.py": "e4693bbd351702f58021776b292bf4b640776482103ff428c1983a49f2eb0ab5",
  "src/tensorlbm/oscillatory_cylinder_inertia.py": "3f284f499b651f5f213b2806c3383ccba1cb2aa8db6da23c028cc811d731e48f",
  "src/tensorlbm/momentum_exchange.py": "2f91ef3e6fef91568cccd1e16cb1f04139d27fc5fef170cdff8ce01dd8018342",
  "docs/m33584/summary.json": "572e151cd84a34d9e1fbb85f1476eb5a1e1346e7d517fabfaf9fb67e1c107889",
  "docs/m33584/reference_check.json": "a94c1685a73c878341e33317745ef04f71235c7decd3f604b8985da318b5f06c"
}
```

