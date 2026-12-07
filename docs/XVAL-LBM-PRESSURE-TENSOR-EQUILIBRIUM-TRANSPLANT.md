# XVAL-LBM-PRESSURE-TENSOR-EQUILIBRIUM-TRANSPLANT

锚点 `XVAL-LBM-PRESSURE-TENSOR-EQUILIBRIUM-TRANSPLANT`（mission m18195，仓 TensorLBM）。
机器可复核产物：`artifacts/xval_pressure_tensor_equilibrium/results.json`；驱动
`development/verification/pressure_tensor_equilibrium_transplant/historical_campaign/run_xval.py`；门 `tests/test_pressure_tensor_equilibrium_xval.py`（12 passed）。
本文所有数字由 `xval/.../render_report.py` 从该 JSON **程序化注入**，无手抄。
复现：`python development/verification/pressure_tensor_equilibrium_transplant/historical_campaign/run_xval.py`（3.8 s，单核 CPU）。

## ① 问题与 ref 出处

TensorLBM 的自由能/相场链（`src/tensorlbm/phasefield/`）把 Korteweg 应力当作**显式体积力**
（`mu grad(phi)`，Guo 力项）耦合进动量方程。该形式下分布函数的二阶矩是**理想气体矩**
`cs²ρδ + ρuu`，非理想部分在力项里——因此机械压强**无法**从分布函数读回，Young–Laplace
关系只能靠事后构造压强场来"验证"（仓内 `scmc_pressure_tensor` 模块里
`laplace_physical_validation: NOT_VALIDATED` 的注记即为此）。本单做的是把 OSS 成熟实现
的相反做法移植进来并交叉对标：**把压强张量放进平衡态**。

对标对象（OSS）：`sailfish-team/sailfish` @ `b7140c580e1f4cb406dde947c8d8d5a8a6b2d79e`（LGPL3），
关键源码位置（本仓 vendor 副本 `development/verification/pressure_tensor_equilibrium_transplant/historical_campaign/ref/sailfish_src/`，
sha256 见 `ref/provenance.json`）：

| 文件:行 | 内容 |
|---|---|
| `sailfish/sym_equilibrium.py:16-49` | `free_energy_equilibrium_fluid`：`pb=ρ/3+A(-φ²/2+3φ⁴/4)`，`f_i=w_i[pb-κφ∇²φ+ρ(e_i·u)]+(3/2)w_iρ[(e_i·u)²-u²/3]+κ[wxx_i(∂xφ)²+wyy_i(∂yφ)²+wxy_i∂xφ∂yφ]`，`f_0=ρ-Σ` |
| `sailfish/sym_equilibrium.py:51-83` | `free_energy_equilibrium_order_param`：`μ=A(-φ+φ³)-κ∇²φ`，`g_i=w_i[Γμ+(e_i·u)φ+(3/2)φ((e_i·u)²-u²/3)]` |
| `sailfish/lb_binary.py:224-259` | D2Q9 的 `wi=1/3`(轴)/`1/12`(对角)，`wxx/wyy=1/3,-1/6,-1/24`，`wxy=±1/4` |
| `sailfish/templates/finite_difference_optimized.mako:46-48` | 九点各向同性 `grad`/`lap`（轴 1/3、对角 1/12 权重） |

**零手抄的落实方式**：不抄结论，而是 `derive_oss_pressure_tensor.py` 运行时打印 OSS 源码
原文（file:line）→ 转写进 sympy → 由 sympy **反推**离散二阶矩，再与连续自由能压强张量对减：

- `residual_pxx = 0`，`residual_pyy = 0`，`residual_pxy = 0`
- `Mxx - Pxx - ρu_x² = 0`，`Mxy - Pxy - ρu_xu_y = 0`
- `Σg_i = phi`，`Σg_i c_ix = phi*ux`
- 离散张量的导数系数：`Pxx: ∂xφ² = kappa/2`, `∂yφ² = -kappa/2`, `φ∇²φ = -kappa`

结论（机器证明）：OSS 的 D2Q9 平衡态二阶矩**精确**等于

```
P_ab = [pb - κ φ ∇²φ] δ_ab + κ (∂_aφ ∂_bφ - ½|∇φ|² δ_ab),    Σ_i f_i^eq c_ia c_ib = P_ab + ρ u_a u_b
```

即机械压强确实**在分布函数里**，不需要任何事后构造。

## ② 方法与实现

* 新模块 `src/tensorlbm/phasefield/pressure_tensor_equilibrium.py`（~600 行，纯 torch float64）：
  OSS 系数表、九点各向同性算子、`fluid_equilibrium` / `order_param_equilibrium`、
  `pressure_tensor` / `pressure_from_populations`（从分布函数直接测压）、
  BGK 碰撞 + 周期 pull-streaming、以及全部诊断（flat dip 积分、径向 dip 积分、`P_NN` 平整度、寄生流）。
* 双臂设计（唯一变化量 = Korteweg 应力住在哪）：
  * **A 臂（OSS 移植）**：应力在平衡态；压强 = `Σ_i f_i c_ia c_ib - ρ u_a u_b`。
  * **B 臂（本仓现行力形式对照）**：标准 BGK 平衡态 + 显式 `F = μ∇φ`（Guo 半增量）；压强只能取 `cs²ρ`。
* 淬火（φ 冻结）设定：静平衡压强是"固定序参量下力平衡"的性质，与 Cahn–Hilliard 输运无关，
  因此先把平衡态语义单独测干净（本仓 `benchmarks/free_energy_laplace` 的 quench 块同一思路）。
* 预登记：[原始预登记文件](../development/verification/pressure_tensor_equilibrium_transplant/historical_campaign/predeclared.json)（判据、阈值、臂、混淆项、敏感性计划、解释边界），阈值未在看到结果后放宽。

## ③ 参数表（无量纲）

| 量 | 值 | 说明 |
|---|---|---|
| 晶格 | D2Q9, 周期 | `ny=96, nx=8`（平界面带）；液滴 `n=2(R+5ξ)` |
| `A`（双井幅值） | 0.1（敏感性 0.05/0.1/0.2） | 自由能 `f=-Aφ²/2+Aφ⁴/4+κ|∇φ|²/2` |
| `κ`（梯度罚） | `A ξ²/2` | 与 ξ 一一对应 |
| `ξ=√(2κ/A)` | 1.0 / 1.5 / 2.0 / 3.0 / 4.0 | 界面宽度（格子） |
| `σ=(2/3)√(2κA)` | 0.0667 … 0.2667 | 解析面张力 |
| `ρ_0` | 1.0（均匀，淬火） | `cs²=1/3`；Ma=0 |
| `τ`（流体松弛） | 0.8（敏感性 0.6/0.8/1.0/1.5） | `ν=(τ-1/2)cs²` |
| `Γ`（序参量松弛） | 1.0（仅 g 平衡态闭合测试） | OSS `Gamma` |
| 半径 `R` | 10 / 12 / 16 / 24 | 曲率轴 |
| 数值 | float64, CPU, 确定式 | 无随机数（除闭合测试的伪随机场，seed 18195） |

## ④ 对照表（ref vs got）

### 4.1 平界面（A 臂）：`σ` 由 `∫(P_NN-P_TT)dn` 从**分布函数**测得

| ξ | κ | σ_ref(解析) | σ_got | 误差 | <15% | max\|dP_NN/dn\| | 闭合残差 |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.0500 | 0.066667 | 0.053629 | -19.56% | ❌ | 6.21e-03 | 1.1e-16 |
| 1.5 | 0.1125 | 0.100000 | 0.089849 | -10.15% | ✅ | 3.50e-03 | 1.1e-16 |
| 2.0 | 0.2000 | 0.133333 | 0.125214 | -6.09% | ✅ | 1.77e-03 | 1.1e-16 |
| 3.0 | 0.4500 | 0.200000 | 0.194314 | -2.84% | ✅ | 7.64e-04 | 1.7e-16 |
| 4.0 | 0.8000 | 0.266667 | 0.262325 | -1.63% | ✅ | 3.48e-04 | 1.1e-16 |

### 4.2 曲界面/液滴（A 臂）：`σ = ∫κ(∂φ/∂r)²dr` 与解析对照

| ξ | R | σ_ref | σ_got | 误差 | <15% | Δp_bulk(实测) | −σ/R(机械平衡界) |
|---|---|---|---|---|---|---|---|
| 2.0 | 10 | 0.133333 | 0.124818 | -6.39% | ✅ | 1.72e-04 | -1.33e-02 |
| 2.0 | 12 | 0.133333 | 0.124310 | -6.77% | ✅ | 8.01e-05 | -1.11e-02 |
| 2.0 | 16 | 0.133333 | 0.124858 | -6.36% | ✅ | 3.40e-05 | -8.33e-03 |
| 2.0 | 24 | 0.133333 | 0.124442 | -6.67% | ✅ | 1.05e-05 | -5.56e-03 |
| 3.0 | 10 | 0.200000 | 0.194772 | -2.61% | ✅ | 2.07e-03 | -2.00e-02 |
| 3.0 | 12 | 0.200000 | 0.194292 | -2.85% | ✅ | 4.83e-04 | -1.67e-02 |
| 3.0 | 16 | 0.200000 | 0.194328 | -2.84% | ✅ | 1.12e-04 | -1.25e-02 |
| 3.0 | 24 | 0.200000 | 0.193748 | -3.13% | ✅ | 2.93e-05 | -8.33e-03 |

`Δp_bulk` 恒为 O(1e-5…1e-3) 而 `σ/R` 为 O(1e-2)：**对称双井模型两相体相自由能相同**
（`pb(±1)=ρ/3+A/4`），体相压强差恒为零，曲率信号完全住在界面内。故本单**不**宣称任何
"Laplace 百分比"（把 `∫(P_NN-P_TT)/r dr = σ/R` 这种恒等式算成 99% 的"验证"是循环论证）。

### 4.3 B 臂（本仓现行力形式）能不能测压

| 量 | 值 |
|---|---|
| σ_ref（解析） | 0.133333 |
| σ_got（从分布函数测） | 3.544e-08 |
| 相对误差 | -100.00% ❌ |
| 分布函数压强偏离理想气体 `max|P_xx-ρ/3|` | 6.81e-07 |

结论：力形式下分布函数只携带理想气体矩 + O(F) 修正，机械压强**结构性地读不出来**（这不是精度问题，是形式问题）。
这就是移植的动机。

### 4.4 代数闭合（机器精度门）

| 门 | 阈值 | 实测 | 判定 |
|---|---|---|---|
| G1 `Σ_i f_i^eq c_ic_j - (P_ab+ρu_au_b)` | < 1e-12 | 1.7e-16 | ✅ |
| G3 `Σg_i - φ` | < 1e-12 | 4.4e-16 | ✅ |
| G3 `Σg_i c_ix - φu_x` | < 1e-12 | 1.7e-18 | ✅ |
| G2 平界面 σ（ξ≥2） | < 15% | +6.09%（最差） | ✅ |
| G2b σ < 3%（目标） | < 3% | +2.84%（ξ≥3 最差） | ❌ |
| G4 液滴 σ | < 15% | +6.77%（最差） | ✅ |

**总判定：PASS**（G2b 目标档未在 ξ=2 达到、ξ≥3 达到，见 ⑤）。

## ⑤ 收敛性与参数敏感性

1. **界面分辨率收敛（主敏感性）**：σ 误差 ξ=1 → -19.56%，ξ=1.5 → -10.15%，
   ξ=2 → -6.09%，ξ=3 → -2.84%，ξ=4 → -1.63%；
   `max|dP_NN/dn|` 同步下降 6.2e-03 → 3.5e-04。
   ξ≤1.5 欠分辨（>10% 误差）是**失败模式**，已如实计入表格而不是从样本里剔除。
2. **曲率独立性**：ξ=2 时 R=10…24 的 σ 误差 -6.77%…-6.36%；
   ξ=3 时 -3.13%…-2.61%。
   误差与 R 几乎无关 ⇒ 误差来源是界面离散（局部），不是曲率。
3. **幅值标定不变性** `A = 0.05/0.1/0.2`（固定 ξ=2）：

| A | κ | σ_ref | σ_got | 误差 |
|---|---|---|---|---|
| 0.05 | 0.100 | 0.066667 | 0.062607 | -6.09% |
| 0.10 | 0.200 | 0.133333 | 0.125214 | -6.09% |
| 0.20 | 0.400 | 0.266667 | 0.250428 | -6.09% |

   误差三行完全相同 ⇒ 方案对标量 `A` 是尺度不变（线性的），只剩几何离散误差。
4. **松弛时间 `τ`**（ξ=2, R=16, 300 步）：

| τ | max\|u\|（寄生流） | max\|Δρ\| | Δp_bulk/(σ/R) | 发散 |
|---|---|---|---|---|
| 0.6 | 2.772e-03 | 7.856e-04 | 0.0042 | no |
| 0.8 | 3.064e-03 | 1.236e-03 | 0.0047 | no |
| 1.0 | 3.790e-03 | 1.978e-03 | 0.0056 | no |
| 1.5 | 5.134e-03 | 5.475e-03 | 0.0121 | no |

   `τ` 越大寄生流越大（粘性阻尼更弱），但全部稳定、无数值发散。
5. **时间演化（τ=0.8, ξ=2, R=16）**：

| 步数 | max\|u\| | max\|Δρ\| | Δp_bulk |
|---|---|---|---|
| 0 | 3.469e-18 | 2.220e-16 | 3.40e-05 |
| 1 | 3.790e-03 | 1.978e-03 | 4.65e-05 |
| 50 | 3.064e-03 | 1.236e-03 | 3.90e-05 |
| 200 | 3.064e-03 | 1.236e-03 | 3.90e-05 |
| 800 | 3.064e-03 | 1.236e-03 | 3.90e-05 |

   寄生流在 ~50 步内到达稳态后**不增长**（800 步与 200 步逐位相同）⇒ 移植的平衡态是渐近稳定的固定点，
   残余 max|u| ≈ 3e-3 是曲界面 tanh 猜测与真实离散平衡的 O(ξ²/R²) 偏差驱动的小流。

## ⑥ 失败模式与工件

* **失败模式 1（已量化）**：ξ ≤ 1.5 界面欠分辨 → σ 低 19.6% / 10.2%，
  超过 15% 标准（ξ=1）。判据按 ξ 分档给出，不掩盖。
* **失败模式 2（结构性的）**：把 `Δp_bulk` 当 Laplace 压力跳是错的——对称双井下它恒为 0（4.2 表）。
  任何"dp·R/σ ≈ 1"的漂亮数字若来自 `∫(P_NN-P_TT)/r dr`，都是恒等式而非验证。
* **失败模式 3**：B 臂（力形式）无法测压，误差 -100.00%——不是调参能救的。
* **未覆盖**：D3Q19 分支（仅系数表不同，未实测）；φ 输运（`Γ` 的碰撞率）未做活算例；壁面边界未涉。
* 工件：
  * `artifacts/xval_pressure_tensor_equilibrium/results.json`（全部点 + 判定 + 环境）
  * `development/verification/pressure_tensor_equilibrium_transplant/historical_campaign/{predeclared.json, run_xval.py, derive_oss_pressure_tensor.py, fetch_ref.py, render_report.py, ref/*}`
  * `src/tensorlbm/phasefield/pressure_tensor_equilibrium.py`、`tests/test_pressure_tensor_equilibrium_xval.py`
  * 图：`docs/figures/xval_pte_convergence.png`、`xval_pte_fields.png`

## ⑦ 本仓 vs OSS 差异清单与移植取舍

| 维度 | sailfish (OSS) | TensorLBM（本仓现状） | 本单取舍 |
|---|---|---|---|
| 应力落点 | 压强张量进平衡态（无法向力项） | 显式 Korteweg 力 `μ∇φ` + Guo | **移植 OSS 进平衡态**（新模块并存，不改旧链） |
| 压强可测性 | `Σf_ic_ic_j-ρu_iu_j` = `P_ab` 精确 | 只有 `cs²ρ` | 采用 OSS（这是移植的全部价值） |
| 序参量方程 | `g_i` 平衡态 + `Γ` 松弛 | Cahn–Hilliard / Allen–Cahn 链（3D D3Q19） | 只移植 g 平衡态（代数闭合已验证），输运仍用本仓链 |
| 梯度/拉普拉斯 | 九点各向同性（轴 1/3, 对角 1/12） | D3Q19 各向同性算子（`isotropic_fd.py`）/ 七点 `central7` | **一致**：D2Q9 两支的权重律相同（本单测试证实 O(h²)） |
| 平衡态权重 | `wi=3×BGK`（轴 1/3、对角 1/12） | 标准 BGK 权重 | 照 OSS 取 3×，这是"压强进二阶矩"的关键 |
| 边界 | 周期性 + MW 壁面梯度 | 周期 + 固体掩码 + 多种壁面 | 本单只做周期（与对标口径一致） |
| 密度/可压 | 同一双井、ρ 由压力修正 | 同 | 一致 |
| 体相 Laplace | 对称双井 ⇒ Δp_bulk ≡ 0 | 同（旧链根本没有 p） | **不冒充** Laplace 验证；改用 σ 的独立测量 |

移植取舍（结论）：
1. **采用** OSS 的"压强张量进平衡态"作为 TensorLBM 从分布函数直接测压的默认路线；
   旧力形式链保留（它更省一次卷积，且与现有 3D 相场/壁面基础设施耦合）。
2. **不移植** OSS 的 `λ grad0` 项：D2Q9/D3Q19 上 `λ=visc(1-3cs²)=0` 恒为零（源码注释同结论），
   留着是死代码。
3. **不采信**任何把 `Δp_bulk` 当 Laplace 判据的旧结论；本仓相机账户改为 `σ`（独立于解析式）
   + `P_NN` 平整度 + 二阶矩闭合三件套。
4. **保留差异**：本仓用 3D D3Q19 生产链，OSS 的 3D 系数表未实测（未覆盖项，已登记）。
