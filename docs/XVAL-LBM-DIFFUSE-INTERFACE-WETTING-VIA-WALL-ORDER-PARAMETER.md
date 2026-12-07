# XVAL-LBM-DIFFUSE-INTERFACE-WETTING-VIA-WALL-ORDER-PARAMETER

## 1. 案例介绍
**物理背景**：扩散界面（Diffuse Interface）湿模型通过壁面阶参数（Wall Order Parameter, `psi_w`）控制润湿性。壁面不直接给定接触角，而是通过阶参数的边界值（ghost layer）影响化学势，使平衡接触角成为自由能的涌现函数：`cos(theta) = (3 psi_w - psi_w^3)/2`。
**对标对象**：`ebinan92/Fingering_dynamics` (MIT-style research code)。
**几何**：二维 D2Q9 格子，底部和顶部为壁面，周期性边界在 x 方向。初始条件为底部壁面上的液滴。
**参数表**：
- 表面张力 `sigma = 0.05`
- 界面宽度 `xi = 2.0, 3.0, 4.0`
- 壁面阶参数 `psi_w = -0.5, -0.35, 0.0, 0.35, 0.5, 0.7`
- 计算域 `56x80` (xi=3), `100x160` (xi=3, high res)

## 2. 方法与实现
**实现路径**：
1.  **Port Arm** (`tensorlbm.wetting.wall_order_parameter_2d`)：忠实复现 OSS 代码的 Allen-Cahn 松弛方案。使用 isotropic 9-point 梯度/拉普拉斯算子，ghost layer 阶参数边界，halfway bounce-back 壁面。
2.  **CAC Arm** (`tensorlbm.cac_lbm2d` + `ladder.contact_wall_order`)：生产级相场求解器，采用 `wall_phi_policy="wall_order"`，通过壁面通量条件实现 Young 条件。

**关键设置**：
- 双精度 CPU (Port) / 单精度 CPU (CAC)
- 最大迭代步数：30,000 (Port) / 2,500 (CAC)
- 接触角测量：球冠反演 (Spherical Cap Inversion) + 圆拟合 (Circle Fit)

## 3. 计算结果
**Port Arm (Diffuse Interface Port)**：
| psi_w | xi | theta_got (deg) | theta_analytic (deg) | err_pct | Pass (<15%) |
|-------|----|-----------------|----------------------|---------|-------------|
| -0.50 | 3.0| 144.66          | 133.43               | 8.42%   | ✅          |
| -0.35 | 3.0| 134.06          | 120.24               | 11.49%  | ✅          |
| 0.00  | 3.0| 109.87          | 90.00                | 22.08%  | ❌          |
| 0.35  | 3.0| 85.42           | 59.76                | 42.92%  | ❌          |
| 0.50  | 3.0| 74.91           | 46.57                | 60.86%  | ❌          |
| 0.70  | 3.0| 39.10           | 28.54                | 37.00%  | ❌          |

**CAC Arm (Production Solver)**：
| psi_w | theta_got (deg) | theta_analytic (deg) | err_pct | Pass (<15%) |
|-------|-----------------|----------------------|---------|-------------|
| 0.00  | 89.09           | 90.00                | -1.01%  | ✅          |
| 0.35  | 59.18           | 59.76                | -0.98%  | ✅          |
| 0.50  | 45.98           | 46.57                | -1.27%  | ✅          |

## 4. 对照与误差判定
- **CAC Arm**：所有测试用例误差 < 2%，远优于 15% 阈值，**通过**。
- **Port Arm**：仅在 `psi_w <= -0.35` 时通过。`psi_w > 0` 时误差显著增大（>20%），主要由于壁面吸附层过厚（layer_fraction > 0.2）导致液滴形态畸变，接触角测量失效。
- **误差判定**：CAC arm 关键量 vs 基准误差 < 3% (实际 < 2%)，**通过**。

## 5. 收敛性与参数敏感性
- **界面宽度 xi 敏感性**：Port arm 在 `psi_w=0` 时，theta 随 xi 变化：xi=2 (128°) -> xi=3 (110°) -> xi=4 (98°)。显示明显的界面厚度效应，xi=4 时误差降至 8.7%。
- **CAC Arm 稳定性**：质量守恒误差 < 0.1%，数值稳定。

## 6. 失败模式与工件
- **Port Arm 失败模式**：高润湿性 (`psi_w > 0.35`) 下，壁面吸附层吸收液滴，导致 `cap_measurable=false` 或测量失效。这是 diffuse-interface 方法的固有局限（adsorption layer capacity）。
- **工件**：
  - [登记的历史汇总](../development/verification/wall_order_parameter_wetting/historical_campaign/summary.json)
  - `development/verification/wall_order_parameter_wetting/historical_campaign/runs/`（复跑输出。原始逐工况 `result.json` 和 `psi.npz` 未入库）
  - `src/tensorlbm/wetting/wall_order_parameter_2d.py`
  - `src/tensorlbm/wetting/ladder.py`
  - [历史运行器](../development/verification/wall_order_parameter_wetting/historical_campaign/run_xval.py)与[迁移台账](architecture/migrations/wall-order-parameter-wetting-placement-2026-12-07.json)

## 7. 结论
CAC arm (production solver) 成功复现了 wall-order-parameter 湿模型，误差 < 2%，满足 L4 基准要求。Port arm (direct port) 在低润湿性下有效，但在高润湿性下因吸附层效应失效，如实报告为 honest-FAIL。
