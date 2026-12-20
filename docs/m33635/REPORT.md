# W97 T1：振荡圆柱 β=100 的 Stokes 参考/几何/估计器审计与文献定量对话

## ① 案例介绍（物理背景、几何、参数表）

固定圆柱置于双周期 D2Q9 盒中，均匀简谐体力 a(t)=a0 cos(ωt)（二阶 Guo 源，仅施加于流体节点）驱动流体；从 Ladd 动量交换力历史提取一阶同相谐波 C_I，对标精确非定常 Stokes (1851) 圆柱解 Γ=1+4K1((1+i)k)/((1+i)k K0((1+i)k))，k=R√(ω/ν)=√(πβ/2)。

| 参数 | 值 | 公式/来源 |
|---|---|---|
| D_input / D_area / D_halfway | 24 / 23.883285 / 24.772999 | D_area=2√(A/π), D_halfway=2√((A+P/2)/π) |
| mask A / P | 448 / 68 | 独立 numpy 复算 |
| 盒 | 288×288（box=12D，双周期） | L/D_halfway=11.6256 |
| KC / β / Re（名义） | 1.0 / 100.0 / 100.0 | KC=U0T/D, β=D²/(νT), Re=KC·β |
| KC / β / Re（halfway 实测） | 0.960429 / 106.545392 / 102.329253 | verdict got 反算 |
| T / ω / a0 | 600.0 / 0.0104719755 / 4.188790e-04 | T=KC·D/u0, ω=2π/T, a0=ωu0 |
| ν / τ / Ma | 0.009600 / 0.528800 / 0.069282 | τ=0.5+3ν, Ma=u0√3 |
| δ/R / δ_cells | 0.112838 / 1.3541 格 | δ/R=2/√(πβ) |
| 步数 / 拟合窗 | 2700 步；transient 1.5 + measure 3.0 周期 | 整数周期正交最小二乘 |
| 参考精确值 / 声明值 | 1.159635651277283 / 1.1596 | 四路独立复算 |
| 实测主量 C_I(E1, D_halfway) | 1.5121480190 | verdict.json got.C_I_E1_halfway |

## ② 怎么做的（方法、流程、关键设置、工具链）

1. **参考四路独立复算**：仓内 scipy kv float64；mpmath 50 位 Bessel；DLMF 10.40.2 大 |z| 渐近级数（30 项）；DLMF 10.32.9 积分表示（scipy quad）。
2. **口径复核**：从名义参数与 verdict got 反算 β/KC/Re/a0/ν/τ/Ma/Stokes 层；独立 numpy 重建 D=24 mask 核对 A=448, P=68, D_area/D_halfway；同 mask 同域 `potential_added_mass` 计算 box=12D/8D 势流参考。
3. **估计器与力积分审计**：合成整数周期谐波回归测试；核对 `C_I_area/C_I_half=V_half/V_area`、`C_I(measured a0)` 恒等式、wet-node vs legacy、E1 vs E2；在 D=8/12 同代码路径短算例上核对离散动量收支 F=a(t)N_fluid−dP_f/dt（写入 `data/momentum_budget_audit.json`）。
4. **文献**：`fetch_literature.py` 从 Crossref/OpenAlex 按 DOI 机器拉取题录与摘要原文，落盘 `data/literature_records.json`；逐条给出引句与定量对话。
5. **机检**：`check_evidence_pack.py` 结果 23/23 通过（pass_fraction=1.0000, PASS_100）。

工具链：TensorLBM `oscillatory_cylinder_inertia`/`momentum_exchange`/`boussinesq`/`fsi_added_mass`；numpy/scipy/mpmath/matplotlib；Python 3.11。

## ③ 计算结果（数字表，程序化注入零手抄）

### 参考四路独立复算（β=100）

| 方法 | C_I | |ΔC_I| vs 高位精确 |
|---|---:|---:|
| repo_stokes_cylinder_coefficients_scipy_kv_float64 | 1.159635651277283 | 6.778e-17 |
| mpmath_besselk_50dps | 1.159635651277283 | 0.000e+00 |
| asymptotic_bessel_ratio_30terms | 1.159635651277283 | 1.077e-17 |
| integral_representation_quad | 1.159635651277283 | 6.778e-17 |

四路最大差 6.778e-17（阈值 1e-12，PASS=True）；声明取整 1.1596 相对差 3.074e-05；首阶渐近 1+√(8/π)/√β=1.1595769122（相对差 5.07e-05），精确粘性修正 +15.9636%。

### 口径与估计器审计

| 审计项 | 结果 |
|---|---|
| 几何 mask 复算 A/P/D_area/D_halfway | 448 / 68 / 23.883285 / 24.772999，vs verdict 差 0.0e+00/0.0e+00 |
| β/KC 反算 vs verdict | Δβ=0.0e+00, ΔKC=1.1e-16 |
| 直径约定对参考的敏感性 | 最大相对变化 0.4298% |
| 合成谐波回归最大误差 | 3.331e-16（PASS=True） |
| 整数周期正交性 mean(cos·sin) | 3.947e-18 |
| C_I_area/C_I_half vs V_half/V_area | 1.075892857143 vs 1.075892857143（Δ=0.0e+00） |
| C_I(measured a0) 恒等式 | Δ=0.0e+00 |
| wet-node E1 vs legacy E1 | |ΔC_I|=1.78e-15 |
| E1 vs E2 traction | 相对差 15.94% |
| 动量收支 D=8 | E1=1.483089 vs budget=1.479858（0.218%） |
| 动量收支 D=12 | E1=1.497534 vs budget=1.494977（0.171%） |
| 同 box 势流参考 c_a_raw | box=12D 1.033950；box=8D 1.020084 |
| 生产拟合残差 / 窗敏感区间 | 0.151493 / 1.506466–1.551755 |

### 逐项误差（vs 声明参考 1.1596）

| 量 | C_I | vs 精确 1.159636 | vs 声明 1.1596 | <10% | <15% | <3% |
|---|---:|---:|---:|:---:|:---:|:---:|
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

### 文献定量对话（10 篇，含原文引句）

文献记录 10 篇，含引句 10 篇（其中 Crossref/OpenAlex 摘要引句 9 篇）；完整原文引句见 `benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/evidence_pack.md` ⑦。

- **stokes1851** (10.1017/cbo9780511702266.002)：Stokes' exact solution gives C_I(100)=1.1596356513, i.e. 15.9636% above the inviscid potential value C_a=1; our measured 1.512148 is 30.40% above this exact value, 2.21x the entire viscous correction.
- **morison1950** (10.2118/950149-g)：Morison's virtual-mass term assumes an ambient pressure gradient -rho*dU/dt. In a body-force-driven periodic box that Froude-Krylov term cancels with the body-force potential, so the invariant is C_I=Re(Gamma)=1.159636, not C_M=1+C_I=2.159636. Mis-reading the reference as Morison C_M would turn the 30.40% error into 29.98% (opposite sign); the reference must stay C_I.
- **wang1968** (10.1017/s0022112068000583)：Wang's high-frequency inner/outer expansion yields the large-beta series; its leading term 1+sqrt(8/pi)/sqrt(beta)=1.1595769122 differs from the exact 1.1596356513 by only 5.874e-05 (0.0051%), and the exact correction scales as 1.5964*beta^(-1/2). At beta=100 this first-order boundary-layer correction is +15.96%, far below the measured +30.40% excess.
- **honji1981** (10.1017/s0022112081001894)：Honji reports a 3-D streaming instability for a transversely oscillating cylinder. Our D2Q9 domain is strictly 2-D, so this 3-D instability cannot be represented; it can affect drag/higher harmonics but not by adding a 2-D in-phase potential force, so it is not a candidate explanation for the +30.4% in-phase excess.
- **zick1982** (10.1017/s0022112082000627)：Periodic arrays alter the hydrodynamic force (Zick & Homsy). In our box ladder the LBM C_I falls -15.13% from box=12D (1.512148) to box=8D (1.283314), while the same-mask potential coefficient changes only -1.34% (1.033950 -> 1.020084). Even box=8D remains 10.67% above the exact Stokes reference, so periodic images cannot explain the +30.40% excess.
- **bearman1985** (10.1017/s0022112085001562)：Bearman et al. evaluate the laminar boundary-layer correction to first order in beta^(-1/2) and state validity for KC below about 3. Our KC=1 lies in that range; the exact Stokes correction (C_I-1)*sqrt(beta)=1.5964 confirms the beta^(-1/2) order. The measured excess 30.40% is 2.21x the whole first-order correction, so boundary-layer physics alone cannot explain it.
- **sarpkaya1986** (10.1017/s0022112086002999)：Sarpkaya uses exactly our similarity numbers (K=U_m*T/D, beta=Re/K=D^2/(nu*T); nominal Re=100.0=KC*beta=1.0*100.0) and reports that attached laminar 2-D data agree with the Stokes-Wang analysis. Our nominal point (KC=1, beta=100) is in that attached low-KC regime, so the Stokes reference choice is consistent; the 30.40% excess must be sought in solver/finite-Re/confinement effects.
- **ladd1994** (10.1017/s0022112094001771)：Ladd's momentum-exchange coupling is the method implemented by E1 (2*c_q*f_q over fluid-to-solid links). The independent discrete momentum budget F=a(t)*N_fluid-dP/dt agrees with E1 to 0.218% (D=8) and 0.171% (D=12) in the headline cosine coefficient, so the force integration factor/sign/units are self-consistent; the 30.40% gap is not an estimator bookkeeping error.
- **guo2002** (10.1103/physreve.65.046308)：Guo et al. show that discrete lattice effects must be included in the forcing term. Our implementation uses that source applied to fluid nodes only; the exact-momentum Guo control changes D=12 C_I by 2.625e-09, so forcing/unit implementation is excluded as the cause of the 30.40% excess.
- **rashid2010** (10.1007/s10665-010-9395-7)：Rashid et al. (beta=197-61400, K=0.5-8) report force calculations conforming to the classical Stokes-Wang solution for all K<2 below separation. Our K=1 satisfies K<2, but beta=100 sits below their lower bound 197 by a factor 2; the reference remains applicable in trend but our point is outside their verified parameter box.

## ④ 结果图

- `fig1_reference_curve.png`：精确非定常 Stokes C_I(β) 曲线、大 β 渐近、势流 1.0、声明参考 ±10% 带与实测主量。
- `fig2_geometry_conventions.png`：D=24 阶梯 mask 三直径约定 + 各几何/估计器约定 C_I 对比。
- `fig3_error_budget.png`：全部诊断臂相对 1.1596 的逐项误差与 10%/15%/3% 线。
- `fig4_momentum_budget.png`：D=8/12 E1 vs 独立离散动量收支 C_I 与残差。

未附场量云图：T1 为参考/几何/估计器审计，`run_arm` 不返回场快照，本单判据为力系数与口径，故以解析对比曲线与误差图替代；honest 披露。

## ⑤ 注意点（踩坑/局限/适用范围）

1. Production D=24 trace is not tracked in this checkout; the momentum-budget cross-check is run at D=8 (12.1 s) and D=12 (26.1 s) on the same code path, not D=24.
2. Exact unsteady Stokes is linear, unbounded and small-KC; the production point Re=100, KC=1, beta=100 and the periodic box are outside its strict assumptions, so its value cannot by itself diagnose the solver gap.
3. Staircase geometry: D_input=24, D_area=23.8833, D_halfway=24.7730; the 3.72% area-to-halfway diameter split is 7.59% in C_I (D^2 scaling), so the geometry convention alone shifts C_I by ~7.6%.
4. First-harmonic fit residual on the production force trace is 0.1515 (15.1% of signal std) and the window sensitivity range is 1.5065-1.5518; the linear-response decomposition is therefore only approximate at KC=1.
5. Literature quotes are Crossref/OpenAlex abstract/title strings fetched on 2026-12-20 (data/literature_records.json); original PDFs were not available offline. The Stokes (1851) record has a title-only quote plus the formula anchor.
6. Periodic box confinement changes both the measured C_I and the potential reference; no closed-form periodic-image correction was adopted (the same-mask/domain potential solve is reported instead).
7. No reference, tolerance, geometry convention or fit window was modified to alter the FAIL verdict.

## ⑥ 误差判定（逐项误差 + 显式回答是否 <3%）

| 关键量 | 实测 | 基准 | 相对误差 | <15%? | <3%? |
|---|---:|---:|---:|:---:|:---:|
| C_I(E1 wet-node, D_halfway) D=24 [headline] | 1.512148 | 1.1596 | +30.4026% | ✗ | ✗ |
| C_I(E1, D_area) D=24 | 1.626909 | 1.1596 | +40.2992% | ✗ | ✗ |
| C_I(E2 traction, D_halfway) D=24 | 1.753196 | 1.1596 | +51.1897% | ✗ | ✗ |
| C_I(E1, D_halfway, measured a0) D=24 | 1.525323 | 1.1596 | +31.5387% | ✗ | ✗ |
| C_I(E1, D_halfway) D=16 | 1.395845 | 1.1596 | +20.3730% | ✗ | ✗ |
| C_I(E1, D_halfway) D=24 box=8D | 1.283314 | 1.1596 | +10.6687% | ✓ | ✗ |

**是否 <3%：否。** 主量 C_I(E1,D_halfway)=1.5121480190，相对 1.1596 误差 30.4026%（vs 精确参考 30.3985%），是否 <15%：否；verdict 维持 **FAIL（honest）**。本轮未改参考值、容差、几何约定或拟合窗；审计排除了参考算术、β/KC/直径/盒口径、E1 估计器与 Guo 力积分作为 30.4% 偏差的主因。
