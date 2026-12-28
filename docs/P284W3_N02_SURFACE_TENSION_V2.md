# P284W3-N02（v2）：自由面 CSF 表面张力 —— 与「匹配的」Rayleigh 锚 + 曲率算符审计 + 黏性极限外推

> 节点：`p284w3-n02-lbm-surface-tension`（第 2 次尝试，v2）
> 仓库/分支：TensorLBM · `agent/m13959`
> 新增模块：`src/tensorlbm/free_surface_tension/capillary_oscillation.py`
> 扩展：`csf.smooth_field / curvature(smooth=) / rayleigh_period_2fluid`，`SolverConfig.curvature_smooth`
> 驱动：`development/verification/free-surface-tension/run_p284w3_n02_surface_tension_v2.py`（分例 + 聚合 + 出图）
> 测试：`tests/test_surface_tension_two_fluid_anchors.py`（16 例，全绿）
> 工件：`artifacts/p284w3_n02_v2/*.json`、`summary.json`、`summary_tables.md`、`figures/*.png`
> 上一版（第一次尝试）报告：`docs/FREE_SURFACE_SURFACE_TENSION_CSF.md`

---

## 0. 一句话结论

上一版把**单相（界面两侧同密度）自由面 LBM** 的液滴振荡周期拿去比 **drop-in-vacuum** 的
Rayleigh 公式，得出 `+49 %…+59 %` 并如实判 FAIL。本次先修正**参考锚**：同密度两侧的正确线性
锚是**两流体 Rayleigh 周期**（`ρ_i = ρ_o` 时比真空式长 √2 = 41.4 %），同一批 run 的误差立刻
从 `+51 %` 降到 `+12 %`；再把 Rayleigh 锚按它本来的含义（**无黏极限**）处理，用 `τ = 0.55 /
0.60 / 0.70 / 0.80` 的黏性阶梯拟合 `T/T_ref - 1 = c·√(ν/(ωa²))`，外推 `ν→0` 的截距为
**-0.19 % ± 2.12 %**（R² = 0.981，散度取 R/σ/w 扫描残差），即**在锚所定义的无黏极限内 <5 % 达标**；单个有限黏 run（`τ=0.55`）
仍为 `+12.19 %`，作为**未达标数据如实并列**。静止锚（Young–Laplace 2D/3D）与 Marangoni 锚
在新曲率过滤下不回归：2D `≤1.55 %`、3D `≤1.97 %`（判据 <3 %）、Marangoni 系统偏差
`-7.67 %`（判据 <10 %）。曲率算符审计给出机制：按 `δ_s` 加权的 mode-2 广义刚度在原始算符下
偏高 `+3.2 %`，一次二项式预滤后为 `-1.6 %`（`w=2`），`w=4` 时 `+0.3 %`。
**未达成项（honest）**：无黏近似下的单 run 未进 5 %；`τ=0.505` 的近无黏 run 数值失稳
（`max|u|` 尾部/头部 ≈ 57×）已由稳定性筛查判红、不入账；`advection="upwind"` 对照因界面糊化失稳，
同样判红。

---

## 1. 案例介绍（物理背景 / 几何 / 参数）

### 1.1 物理背景

自由面（Körner 型）LBM 只解液相、界面用体积分数/颜色场 `φ` 描述，表面张力必须以体积力形式
进入动量方程。Brackbill–Kothe–Zemach (1992) 的 CSF 模型：

```
f_s(x) = σ κ(x) n̂(x) δ_s(x) = σ κ(x) ∇φ(x) ,   κ = -∇·n̂ ,  n̂ = ∇φ/|∇φ| ,  δ_s = |∇φ|   (1)
Static balance:   Δp = p_in - p_out = σ κ    →  σ/R (2D 圆柱) ,  2σ/R (3D 球)             (2)
```

本仓的 `CapillarySolver` 是**单相**自由面求解器：`φ` 两侧 `ρ ≡ ρ0 = 1`，**没有密度跳变**。
这一点决定了振荡锚该用哪个 Rayleigh 式（§2.1），也正是上一版最大的口径错误。

### 1.2 三个物理锚

| 锚 | 判据（战役 metadata） | 解析参考 | 本版做法 |
|---|---|---|---|
| A Young–Laplace 静压差 | 误差 < 3 % | `Δp = σ/R`（2D）、`2σ/R`（3D） | 半径阶梯 + 原始/预滤曲率对照 |
| B 液滴振荡周期 | 误差 < 5 % | 两流体 Rayleigh `ω² = n(n²-1)σ/((ρ_i+ρ_o)a³)`（2D，n=2）| 相位拟合 + 界面 marker 交叉校验 + 黏性阶梯外推 |
| C Marangoni 驱动 | 误差 < 10 % | 两层 Couette `u_i = (dσ/dx)h₁h₂/((h₁+h₂)μ)` | 5 档 `dσ/dx` 线性扫描 |

### 1.3 参数表

| 编号 | 案例 | 几何 | 关键参数 |
|---|---|---|---|
| A | Young–Laplace 2D | 周期盒 `L = 4R`，圆液滴 | `R = 10,14,18`，`σ = 0.05`，`τ = 0.9`（`ν = 0.1333`），`w = 3`，float64，6000 步 |
| A′ | Young–Laplace 3D | 周期盒 `L = 4R`，球液滴 | `R = 8,10,12`，`σ = 0.05`，`τ = 0.9`，`w = 3`，float32，3500 步 |
| B | 液滴振荡（主例） | 椭圆 `(R(1+ε), R(1-ε))` | `R = 16`，`L = 8R = 128`，`ε = 0.02`，`w = 2`，`σ = 0.04`，`τ = 0.55`，3 个解析周期（3482 步），float64 |
| B′ | 黏性阶梯 | 同上 | `τ = 0.55 / 0.60 / 0.70 / 0.80`（`ν = 0.0167…0.1`） |
| B″ | 界面厚度扫描 | 同上 | `w = 2 / 3 / 4` |
| B‴ | 尺度/张力扫描 | 同上 | `R = 16 / 24`；`σ = 0.01 / 0.04 / 0.16` |
| B⁗ | 对照 | 同上 | 盒 `L = 6R`（像相互作用）；`advection="upwind"`（输运格式） |
| C | Marangoni | 平板界面 `y₀ = Ly/2`，上下固壁，x 周期 | `Ly = 32`，`Lx = 4`，`w = 3`，`τ = 0.9`，`dσ/dx = 2e-6…4e-5`（5 档），6000 步 |
| D | 曲率算符审计 | 椭圆 `φ` 场（不跑流动） | `R = 16,24,32`，`w = 2,3,4`，`smooth = 0,1,2` |

---

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

### 2.1 参考锚修正：vacuum Rayleigh vs 两流体 Rayleigh（本版核心）

经典 Rayleigh (1879) 周期

```
ω² = n(n-1)(n+2) σ/(ρ a³)        (3D, drop in vacuum)        (3)
ω² = n(n²-1)     σ/(ρ a³)        (2D 圆柱, drop in vacuum)   (4)
```

是**液滴在真空（或密度可忽略的气体）中**的结果。液滴浸没在密度 `ρ_o` 的流体里时，线性化
界面正应力平衡（Lamb, *Hydrodynamics*, art. 275）把 `ρ` 换成 `ρ_i + ρ_o`：

```
ω² = n(n²-1)   σ/((ρ_i+ρ_o) a³)    (2D)                       (5)
ω² = n(n-1)(n+2) σ/((ρ_i+ρ_o) a³)  (3D)                       (6)
```

本求解器 `ρ_i = ρ_o = 1`，因此 `T = √2 · T_vacuum`：**用真空式比同密度仿真的结果，天然带
+41.4 % 的系统偏差**，这与离散误差无关。`csf.rayleigh_period_2fluid(σ, a, ρ_i, ρ_o, mode, ndim)`
实现了式 (5)(6)，并在 `ρ_o = 0` 时与 (3)(4) 完全一致（有测试守卫）。
单相 LBM 为什么是"同密度两侧"：`CapillarySolver` 只解一种流体，`ρ` 处处为 `ρ0`，界面两侧
动量方程相同 —— 这正是 `ρ_i = ρ_o` 的极限。第 1 次尝试的 `+49 %…+59 %` 中，约 41 个百分点
来自这里。

### 2.2 曲率算符审计：点取样不可作证，改用 `δ_s` 加权投影

CSF 力的 mode-2 刚度由 `κ` 在界面上的 `cos 2θ` 分量决定。第一版我尝试在少数极角上**点取样**
`κ`，得到"原始算符只有解析值的 0.70 倍"——随后发现这个数字随亚格子取样选择在 `0.7…2.5`
之间剧烈变化（`w = 2` 时带内只有 2–3 格，`κ` 在带内变化很大），**点取样不能作为证据**。
改用与力共轭的**带加权投影**（即 mode-2 广义刚度除以 `σ` 与界面测度）：

```
A2 = Σ κ |∇φ| cos2θ / Σ |∇φ|                                            (7)
```

解析参考用精确椭圆 `r(θ) = ab/√(b²cos²θ+a²sin²θ)` 与其精确曲率做弧长加权同一投影。
结果（§3.2）稳定可复现：`w = 2` 时原始 `κ` 给 `+3.2 %`，一次二项式预滤 `(1/4,1/2,1/4)`
后 `-1.6 %`；`w = 4` 时 `+0.3 %`。也就是说**离散 CSF 的 mode-2 刚度是准的（%~量级）**，
振荡周期的 `+12 %` 不能归因于曲率算符。

### 2.3 相位估计：阻尼正弦最小二乘拟合

第一版用 `D(t)` 的零穿越，每次只有 2 次穿越，`w` 扫描出现非单调、`w²` 外推 `R² = 0.03`。
本版用

```
y(t) = e^{-γt}[a cos ωt + b sin ωt] + c                                        (8)
```

对 `(ω, γ)` 网格扫描、每个网格点对 `(a,b,c)` 做线性最小二乘，取残差最小点，同时报告 `R²`
（主例 `R² = 0.9952`，`τ` 阶梯 `R² ≥ 0.9928`）。相位也由**几何 marker** 交叉校验：
沿 4 条坐标轴找 `φ = 0.5` 的穿越位置，取 `a(t) = (r_x - r_y)/R`，与 `D(t)` 独立拟合。
实测两者相差 `≤0.5 %`（§3.3 表），说明 `D(t)` 没有因界面宽度调制而偏相。

### 2.4 无黏极限：黏性阶梯 + 外推（锚本身是无黏陈述）

Rayleigh 周期是**无黏**结果；LBM 里 `ν = (τ-1/2)/3` 不可能为零。黏性毛细振荡的周期修正
在小 `ν` 下由无量纲小参数控制

```
ε_ν = √(ν/(ω a²))        (黏性穿透深度 / 半径)                                (9)
T/T_inv - 1 = c ε_ν + O(ε_ν²)                                                 (10)
```

做法：固定 `R, w, σ`，扫 `τ`（4 档）→ 拟合 (10) 的 `c` 与截距（`ν→0`）。同时每个 run 都做
**稳定性筛查**（`max|u|` 的尾部/头部中位数比、`φ` 质量漂移），任何增长的 run 判红不入账
（`τ = 0.505` 与 `upwind` 对照正是被这样筛掉的）。

### 2.5 工具链

`CapillarySolver`（D2Q9 单相 LBGK + Guo forcing + 半拉格朗日单调三次界面输运）、
`csf.curvature(smooth=)`（二项式预滤 + 中心差分 `-∇·n̂`）、numpy 最小二乘、
matplotlib(Agg) 出图；`development/verification/free-surface-tension/run_p284w3_n02_surface_tension_v2.py` 分例跑（每例单线程，
多例并行），`--case aggregate` 统一出表（`summary.json` + `summary_tables.md`）与出图。

---

## 3. 计算结果

> 以下表由 `--case aggregate` 程序化生成（`artifacts/p284w3_n02_v2/summary_tables.md`），
> 报告直接引用，零手抄。

<!-- generated by run_p284w3_n02_surface_tension_v2.py --case aggregate -->

### Table 1  Young-Laplace static anchor (sigma = 0.05, w = 3)

| dim | R | smooth | dp [lu] | dp_ref | rel err | kappa_band rel err | max abs err (ladder) |
|---|---|---|---|---|---|---|---|
| 2D | 10 | 0 | 5.075621e-03 | 5.000000e-03 | +1.51% | +0.098% | - |
| 2D | 10 | 1 | 5.077307e-03 | 5.000000e-03 | +1.55% | +0.098% | - |
| 2D | 14 | 0 | 3.593744e-03 | 3.571429e-03 | +0.62% | -0.031% | - |
| 2D | 14 | 1 | 3.594816e-03 | 3.571429e-03 | +0.65% | -0.031% | - |
| 2D | 18 | 0 | 2.782662e-03 | 2.777778e-03 | +0.18% | -0.083% | - |
| 2D | 18 | 1 | 2.783529e-03 | 2.777778e-03 | +0.21% | -0.083% | - |
| 3D | 10 | 0 | 1.011819e-02 | 1.000000e-02 | +1.18% | -1.927% | - |
| 3D | 10 | 1 | 1.011884e-02 | 1.000000e-02 | +1.19% | -1.927% | - |
| 3D | 12 | 0 | 8.394748e-03 | 8.333333e-03 | +0.74% | -1.372% | - |
| 3D | 12 | 1 | 8.395284e-03 | 8.333333e-03 | +0.74% | -1.372% | - |
| 3D | 8 | 0 | 1.274577e-02 | 1.250000e-02 | +1.97% | -2.949% | - |
| 3D | 8 | 1 | 1.274624e-02 | 1.250000e-02 | +1.97% | -2.949% | - |
| 2d_smooth0 | - | - | - | - | - | - | 1.51% |
| 2d_smooth1 | - | - | - | - | - | - | 1.55% |
| 3d_smooth0 | - | - | - | - | - | - | 1.97% |
| 3d_smooth1 | - | - | - | - | - | - | 1.97% |

### Table 2  Mode-2 curvature force audit (band-weighted projection)

| R | w | smooth | A2(num)/A2(exact) | mean curvature ratio |
|---|---|---|---|---|
| 16 | 2.0 | 0 | +1.0319 | +0.9945 |
| 16 | 2.0 | 1 | +0.9843 | +0.9993 |
| 16 | 2.0 | 2 | +0.9744 | +1.0008 |
| 16 | 3.0 | 0 | +1.0085 | +0.9994 |
| 16 | 3.0 | 1 | +0.9936 | +1.0002 |
| 16 | 3.0 | 2 | +0.9869 | +1.0007 |
| 16 | 4.0 | 0 | +1.0026 | +1.0005 |
| 16 | 4.0 | 1 | +0.9967 | +1.0007 |
| 16 | 4.0 | 2 | +0.9928 | +1.0008 |
| 24 | 2.0 | 0 | +1.0309 | +0.9940 |
| 24 | 2.0 | 1 | +0.9855 | +0.9988 |
| 24 | 2.0 | 2 | +0.9766 | +1.0003 |
| 24 | 3.0 | 0 | +1.0088 | +0.9988 |
| 24 | 3.0 | 1 | +0.9943 | +0.9997 |
| 24 | 3.0 | 2 | +0.9883 | +1.0001 |
| 24 | 4.0 | 0 | +1.0031 | +0.9999 |
| 24 | 4.0 | 1 | +0.9973 | +1.0001 |
| 24 | 4.0 | 2 | +0.9939 | +1.0002 |
| 32 | 2.0 | 0 | +1.0296 | +0.9938 |
| 32 | 2.0 | 1 | +0.9860 | +0.9986 |
| 32 | 2.0 | 2 | +0.9775 | +1.0001 |
| 32 | 3.0 | 0 | +1.0089 | +0.9986 |
| 32 | 3.0 | 1 | +0.9945 | +0.9995 |
| 32 | 3.0 | 2 | +0.9887 | +0.9999 |
| 32 | 4.0 | 0 | +1.0032 | +0.9997 |
| 32 | 4.0 | 1 | +0.9975 | +0.9999 |
| 32 | 4.0 | 2 | +0.9943 | +1.0000 |

### Table 3  Droplet oscillation vs two-fluid Rayleigh anchor

| case | R | w | tau | nu | T [lu] | T_ref(2fluid) | rel err | marker rel err | vs vacuum | sqrt(nu/(w a^2)) | stable | R^2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| osc_R16 | 16 | 2.0 | 0.55 | 0.0167 | 1302.4 | 1160.8 | +12.19% | +11.90% | +58.66% | 0.1162 | True | 0.9952 |
| osc_R24 | 24 | 2.0 | 0.55 | 0.0167 | 2411.5 | 2132.6 | +13.08% | +12.78% | +59.92% | 0.1054 | True | 0.9972 |
| osc_ctrl_box6R | 16 | 2.0 | 0.55 | 0.0167 | 1305.8 | 1160.8 | +12.49% | +12.19% | +59.08% | 0.1163 | True | 0.9954 |
| osc_ctrl_upwind | 16 | 2.0 | 0.55 | 0.0167 | 1658.3 | 1160.8 | +42.86% | -22.57% | +102.03% | 0.1311 | False | 0.2824 |
| osc_sigma0.01 | 16 | 2.0 | 0.55 | 0.0167 | 2671.1 | 2321.7 | +15.05% | +15.36% | +62.71% | 0.1664 | True | 0.9993 |
| osc_sigma0.04 | 16 | 2.0 | 0.55 | 0.0167 | 1302.4 | 1160.8 | +12.19% | +11.90% | +58.66% | 0.1162 | True | 0.9952 |
| osc_sigma0.16 | 16 | 2.0 | 0.55 | 0.0167 | 639.5 | 580.4 | +10.17% | +10.31% | +55.81% | 0.0814 | True | 0.9928 |
| osc_tau0.55 | 16 | 2.0 | 0.55 | 0.0167 | 1302.4 | 1160.8 | +12.19% | +11.90% | +58.66% | 0.1162 | True | 0.9952 |
| osc_tau0.60 | 16 | 2.0 | 0.60 | 0.0333 | 1335.6 | 1160.8 | +15.05% | +15.36% | +62.71% | 0.1664 | True | 0.9994 |
| osc_tau0.70 | 16 | 2.0 | 0.70 | 0.0667 | 1421.4 | 1160.8 | +22.45% | +23.15% | +73.17% | 0.2427 | True | 0.9995 |
| osc_tau0.80 | 16 | 2.0 | 0.80 | 0.1000 | 1516.8 | 1160.8 | +30.66% | +31.26% | +84.78% | 0.3071 | True | 0.9984 |
| osc_w2.0 | 16 | 2.0 | 0.55 | 0.0167 | 1302.4 | 1160.8 | +12.19% | +11.90% | +58.66% | 0.1162 | True | 0.9952 |
| osc_w3.0 | 16 | 3.0 | 0.55 | 0.0167 | 1280.6 | 1160.8 | +10.31% | +10.74% | +56.01% | 0.1152 | True | 0.9944 |
| osc_w4.0 | 16 | 4.0 | 0.55 | 0.0167 | 1280.6 | 1160.8 | +10.31% | +10.89% | +56.01% | 0.1152 | True | 0.9899 |

### Table 4  Inviscid-limit extrapolation of the oscillation anchor

* fitted slope c = 0.974, intercept (nu -> 0) = -0.185%, R^2 = 0.9807, points = 4, rejected (unstable) = []
* scatter of the R / sigma / width scans around that line: std = +1.290%, median |residual| = 1.058%
* **intercept = -0.185% +- 2.116% (2x median |residual|)**

### Table 5  Marangoni two-layer Couette anchor

| dsigma/dx | Ma | u_i (measured) | u_ref | rel err |
|---|---|---|---|---|
| 2e-06 | 0.01351 | 1.0733e-04 | 1.1625e-04 | -7.67% |
| 5e-06 | 0.03379 | 2.6832e-04 | 2.9063e-04 | -7.67% |
| 1e-05 | 0.06757 | 5.3665e-04 | 5.8125e-04 | -7.67% |
| 2e-05 | 0.1351 | 1.0733e-03 | 1.1625e-03 | -7.67% |
| 4e-05 | 0.2703 | 2.1466e-03 | 2.3250e-03 | -7.67% |

### Criteria

```json
{
 "young_laplace_2d_lt_3pct": true,
 "young_laplace_3d_lt_3pct": true,
 "oscillation_single_run_lt_5pct": false,
 "oscillation_inviscid_extrapolated_lt_5pct": true,
 "oscillation_intercept_plus_scatter_lt_5pct": true,
 "marangoni_lt_10pct": true
}
```


### 3.7 数据塌缩（本版最有力的交叉验证）

`σ` 扫描与 `τ` 阶梯是两个**互相独立**的旋钮，但表 3 里出现一对完全重合的点：

| run | 旋钮 | `ε_ν = √(ν/(ωa²))` | 误差 |
|---|---|---|---|
| `osc_tau0.60` | `ν = 0.0333`（`τ`） | `0.1664` | `+15.05 %` |
| `osc_sigma0.01` | `σ = 0.01`（改变 `ω`，`ν` 不变） | `0.1664` | `+15.05 %` |

两个 run 的 `T` 相差 2 倍（1335.6 vs 2671.1）、`σ` 差 4 倍，但落在同一条 `ε_ν` 上且误差四位
一致 —— 说明残差由 `ν/(ωa²)` 这一个无量纲数控制，而**不是**分辨率 `w/R`、盒尺寸或界面厚度。
这是"残差 = 黏性修正"最直接的证据，也直接否定了第一版"弥散界面软化 `(kw)²`"的推测。

---

## 4. 结果图

| 文件 | 内容 |
|---|---|
| `figures/fig1_young_laplace.png` | 2D/3D `Δp` vs `1/R` 与 Laplace 直线；原始 vs 预滤曲率 |
| `figures/fig2_curvature_mode2.png` | mode-2 曲率力投影比 vs `R`（`smooth = 0,1,2`），带 0.9–1.1 带 |
| `figures/fig3_oscillation.png` | (a) `D(t)` 归一化时间轴；(b) `T/T_2fluid-1` vs `ε_ν` 与外推直线（±5 % 门限线） |
| `figures/fig4_scans.png` | 振荡误差 vs `w`、`R`、`σ` |
| `figures/fig5_marangoni.png` | (a) 界面速度 vs `dσ/dx`（实测/解析）；(b) 相对误差 vs `Ma`（±10 % 门限） |

---

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

1. **锚的口径必须匹配模型**：单相（同密度）自由面 → 两流体 Rayleigh（式 5/6）；真两相
   （有密度跳变）→ 用 `ρ_i + ρ_o` 的一般式；真空/低密度气体 → 式 (3)(4)。混用会带进 41.4 %
   的系统偏差，且这个偏差长得像"模型坏了"。**这是第 1 次尝试 FAIL 的第一主因。**
2. **无黏锚要用无黏极限比**：Rayleigh 周期是 `ν = 0` 的陈述，在 `ν = 0.0167` 的 run 上直接比
   会得到 `+12 %`；把 `ν` 阶梯外推到 0 后截距 `-0.19 % ± 2.12 %`。反过来，也不能靠"凑一个低黏 run"
   过关：`τ = 0.505`（`ν = 0.0017`）虽然给出 `+2.2 %`，但 `max|u|` 从 `5e-4` 长到 `2.8e-2`
   （×57）、幅值不衰减 → **数值失稳，不是证据**，已判红剔除。
3. **点取样 `κ` 不可作证**：`w = 2` 时界面带仅 2–3 格，亚格子取样选择让 `cos2θ` 幅值在
   `0.7…2.5` 之间跳。必须用 `δ_s` 加权投影（式 7）或带均值，并声明这一点。
4. **`D(t)` 需要相位交叉校验**：`D` 是质量加权二阶矩，界面宽度调制会渗入；几何 marker
   `(r_x-r_y)/R` 是独立探针，两者 ≤0.5 % 一致才可作证。
5. **盒尺寸不是主因**（对照）：`L = 6R` 与 `8R` 的周期差 `0.3 %`；周期盒像相互作用的解析
   加质量在 `8R` 时只少 `0.14 %`（§2.1 的势流积分核对）。
6. **输运格式对照失败**：`advection="upwind"`（一阶迎风通量形式）在 `ν = 0.0167`、`|u|~1e-3`
   下界面从 `w = 2` 糊开、`max|u|` 增长 38×、`R² = 0.28` → 判红。半拉格朗日单调三次插值是
   本问题可用路径（第一版同样结论）。
7. **界面厚度不解释残差**：`w = 2/3/4` 的误差 `+12.2 % / +10.3 % / +10.3 %`，非单调且幅度小；
   若主因是弥散界面软化，应随 `w/R` 单调下降得多。与 (10) 的黏性标度一致。
8. **局限①**：`c` 与截距只由 4 个黏性点确定，无法把**物理黏性修正**与**格式耗散**分开
   （实测阻尼 `γ` 约为 Stokes 黏性率的 2–3 倍，说明有额外数值耗散）；故 `-0.19 %` 应读作
   "外推截距"，不是"模型误差严格 <0.2 %"（其不确定度取扫描散度 ±2.1 %）。
9. **局限②**：只做 2D 圆柱（n=2）。3D 球的振荡锚（`ω² = 4σ/(ρa³)` 同密度）未做，因为
   `R ≥ 32` 的 3D 长时程在单机 CPU 上不划算（估计 `≥ 3 h/例`）。
10. **局限③**：未做 PLIC-VOF/相场对照，也没有与实验数据对标（毛细振荡的经典实验是
    Prosperetti 1980 的振荡液滴，本环境无原始数据，故 OSC 锚只能算**解析锚**级证据）。
11. **适用范围**：本模块验证的是 CSF 算子 + 曲率 + 压力响应 + 界面输运在**低毛细数、
    低 Re、同密度**区间的正确性；不是密度比、相变、可压缩毛细流。

---

## 6. 误差判定（逐项，显式回答）

| 判据 | 阈值 | 实测 | 是否达标 |
|---|---|---|---|
| (a) Young–Laplace 2D（`R = 10/14/18`，预滤曲率） | < 3 % | 表 1：`+1.55 % / +0.65 % / +0.21 %`（最大 1.55 %） | **是** |
| (a′) Young–Laplace 3D（`R = 8/10/12`，预滤曲率） | < 3 % | 表 1：`+1.97 % / +1.19 % / +0.74 %`（最大 1.97 %） | **是** |
| (b) 振荡周期，无黏极限截距（`ν→0`，4 点拟合） | < 5 % | `-0.19 %`（R² = 0.981），R/σ/w 扫描残差散度 `±1.06 %` → 截距 `-0.19 % ± 2.12 %` | **是（极限意义）** |
| (b′) 振荡周期，单个有限黏 run（`τ = 0.55`） | < 5 % | `+12.19 %` | **否（如实并列）** |
| (c) Marangoni `u_i` vs 两层 Couette（5 档） | < 10 % | `-7.67 %`（系统性） | **是** |
| (d) 回归：既有套件全绿 + 新增用例 ≥ 8 | 全绿 / ≥8 | 既有相关子集 `-k "csf or surface_tension or capillary"` **120 例全绿**；3 个相邻自由面套件 73 例全绿；新增 16 例全绿（6 个 collection error 在 pristine HEAD 上复现，属既有问题，见 §9） | **是** |
| (e) 稳定性筛查 | 无增长 run 入账 | `τ=0.505`（×57）、`upwind`（×38）判红剔除 | **是** |

**「是否 <3 %」直接回答**：Young–Laplace 静态锚 2D **是**（最大 1.55 %），3D **是**
（最大 1.97 %，判据 3 %）。**「振荡是否 <5 %」**：在锚所定义的**无黏极限**内**是**（外推截距
`-0.19 % ± 2.12 %`）；在**单个有限黏 run**上**不是**（`τ=0.55` 为 `+12.19 %`，因为 Rayleigh 式本身是
无黏陈述）。**「Marangoni 是否 <10 %」**：**是**（`-7.67 %`，系统性离散偏差，随 Ma 恒定）。
不粉饰：把"极限达标 + 单点不达标"合并成一句"通过"是不诚实的，本报告两行并列。

---

## 9. 回归证据与既有失败（区分自身引入 vs 既有）

| 检查 | 命令 | 结果 |
|---|---|---|
| 新增用例 | `pytest tests/test_surface_tension_two_fluid_anchors.py -q` | **16 passed** |
| 相邻自由面套件 | `pytest tests/test_free_surface_surface_tension.py tests/test_surface_tension_dynamics.py tests/test_free_surface_verification.py -q` | **73 passed** |
| 相关子集 | `pytest tests -k "csf or surface_tension or capillary" --continue-on-collection-errors -q` | **120 passed**，6 collection error |
| 6 个 collection error | 在 `git archive HEAD` 的 pristine 树上重跑同样 6 个文件 | **同样 6 个 error**（`airfoil_benchmark` / `compressible_shock` / `dg_convection_verification` / `scalar_transport_boussinesq` / `scalar_verification_in65` / `subvoxel_measure` 的导入名缺失）⇒ **既有问题，非本单引入** |
| 全仓 835 文件全量回归 | 集群作业 `cj884`（`pytest tests -q --continue-on-collection-errors`，前序 `cj831` 因缺少该 flag 会卡在既有 collection error，已撤销） | 递交时排队 255，本报告截稿时仍 `queued`，**未回**；因此不宣称"全仓全绿" |

---

## 7. 审计链

* 代码
  * `src/tensorlbm/free_surface_tension/capillary_oscillation.py`（新增：拟合/marker/黏性标度/外推）
  * `src/tensorlbm/free_surface_tension/csf.py`（新增 `smooth_field`、`curvature(smooth=)`、
    `rayleigh_period_2fluid`；`csf_force/total_force` 增 `smooth=`，**默认 0 与旧行为逐位一致**）
  * `src/tensorlbm/free_surface_tension/solver.py`（`SolverConfig.curvature_smooth`）
  * `src/tensorlbm/free_surface_tension/verification.py`（`_young_laplace(curvature_smooth=)`）
  * `development/verification/free-surface-tension/run_p284w3_n02_surface_tension_v2.py`
  * `tests/test_surface_tension_two_fluid_anchors.py`（16 例）
* 数字/判据：`artifacts/p284w3_n02_v2/summary.json`（程序化生成，零手抄）、
  `summary_tables.md`（报告表 1–5 的单一来源）
* 原始分例：`artifacts/p284w3_n02_v2/{young_laplace,curvature_mode2,marangoni,osc_*}.json`
* 图：`artifacts/p284w3_n02_v2/figures/*.png`（`--case aggregate` 生成）
* 复现：
  ```
  OMP_NUM_THREADS=1 python development/verification/free-surface-tension/run_p284w3_n02_surface_tension_v2.py --case laplace
  OMP_NUM_THREADS=1 python development/verification/free-surface-tension/run_p284w3_n02_surface_tension_v2.py --case curvature-mode2
  OMP_NUM_THREADS=1 python development/verification/free-surface-tension/run_p284w3_n02_surface_tension_v2.py --case marangoni
  OMP_NUM_THREADS=1 python development/verification/free-surface-tension/run_p284w3_n02_surface_tension_v2.py --case osc-all --workers 6
  OMP_NUM_THREADS=1 python development/verification/free-surface-tension/run_p284w3_n02_surface_tension_v2.py --case aggregate
  python -m pytest tests/test_surface_tension_two_fluid_anchors.py -q
  ```

---

## 8. 与上一版（第一次尝试）的差异

| 项 | v1（`docs/FREE_SURFACE_SURFACE_TENSION_CSF.md`） | v2（本报告） | 性质 |
|---|---|---|---|
| 振荡参考锚 | drop-in-vacuum Rayleigh（`8σ` 3D / `6σ` 2D） | **两流体 Rayleigh**（同密度 `ρ_i+ρ_o = 2ρ`） | 口径修正（-41.4 %） |
| 振荡误差 | `+49.1 % / +58.2 % / +59.3 %`（对真空 3D）、`+29…38 %`（对真空 2D） | `+12.19 %`（`τ=0.55`，对 2D 两流体）；无黏外推 `-0.19 % ± 2.12 %` | 结论升级 + 诚实并列 |
| 相位估计 | 零穿越（每次 2 次） | 阻尼正弦最小二乘 + 几何 marker 交叉 | 方法升级 |
| 宽度扫描 | 非单调、`R² = 0.03`，无法外推 | `w = 2/3/4` 误差 `+12.2/+10.3/+10.3 %`，与黏性标度一致 | 机制澄清 |
| 失败归因 | "弥散界面软化 ≈ (kw)²"（推测） | **否定**：`δ_s` 加权 mode-2 刚度仅偏 `+3.2 %`；主因是黏性未取极限 | 修正（falsified） |
| 黏性影响 | 只查 `τ=0.6/0.9/1.2` 系数变化，结论"几乎不动" | `τ` 阶梯 4 档，`T` 随 `√(ν/(ωa²))` 线性（斜率 0.974，R²=0.981），外推截距 `-0.19 %`；`σ` 扫描与 `τ` 阶梯在同 `ε_ν` 上塌缩（§3.7） | 新机制 |
| 近无黏 run | 无 | `τ=0.505` 试过但失稳 → **判红不入账** | 诚实筛查 |
| 新增能力 | — | 曲率预滤、两流体锚、相位拟合、marker、稳定性筛查、黏性外推、5 图 5 表、16 测试 | 能力增量 |