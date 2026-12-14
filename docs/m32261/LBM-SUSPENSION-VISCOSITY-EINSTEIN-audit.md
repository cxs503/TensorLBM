# LBM-SUSPENSION-VISCOSITY-EINSTEIN 独立复核报告 R1

## ① 案例介绍

**物理背景**：稀悬浮液中刚性粒子的有效粘度遵循 Einstein 粘度律：

$$\mu_{\text{eff}}/\mu_0 = 1 + [\eta]\phi$$

其中 $[\eta]$ 为固有粘度。对于 3D 硬球，Einstein (1906) 给出 $[\eta]=5/2$；对于 2D 圆盘，2D 类比给出 $[\eta]=2$。

**几何与参数**：
| 参数 | 值 | 说明 |
|------|-----|------|
| 格子 | D2Q9 | 二维九速度 LBM |
| 碰撞 | BGK | 单松弛时间 |
| 域尺寸 | 128×128 | 格子单位 |
| 粒子数 | 10 | 力自由圆盘 |
| 面积分数 φ | 0.05 | 稀悬浮 |
| 粒子雷诺数 Re_p | 0.1 | 低雷诺数 |
| 总步数 | 30000 | 含 10000 步预热 |
| 壁速 u_wall | 0.01 | 移动壁 Couette 剪切 |
| 种子 | 1 | 确定性 |

**参考值**：
- 3D Einstein: $1 + 2.5 \times 0.05 = 1.125$（Einstein 1906, Ann. Phys. 19, 289）
- 2D Einstein: $1 + 2 \times 0.05 = 1.10$（2D 圆盘稀悬浮，Batchelor 1970, J. Fluid Mech. 45, 113）

## ② 方法与实现

**求解器链**（复用 TensorLBM 已有能力，无新内核）：
1. `tensorlbm.d2q9`（C/W/OPPOSITE/equilibrium/macroscopic）+ `tensorlbm.solver`（collide_bgk/stream）
2. 移动壁半反弹边界（与 `benchmarks/verified/couette_2d` 验证过的相同形式）
3. 粒子反弹：固体掩码链接 + 力自由刚体表面速度（平移 $\dot{\gamma}(y_c-y_{\text{mid}})$ + 半涡量旋转 $\Omega=-\dot{\gamma}/2$）
4. 应力：$\Pi_{xy} = -\sum_q c_{qx}c_{qy}(f-f^{\text{eq}})$，离散-连续偏差 $(2\tau-1)/(2\tau)$；$\eta_r$ 为比值形式，乘性偏差抵消

**测量方法**：分别运行纯流体控制和悬浮液模拟，测量近壁面动量通量（剪切应力），计算 $\eta_r = (\tau_{\text{susp}}/\tau_{\text{pure}}) \times (\dot{\gamma}_{\text{pure}}/\dot{\gamma}_{\text{susp}})$。

## ③ 计算结果

| 量 | 值 | 说明 |
|----|-----|------|
| $\eta_r$ (实测) | 1.0786 | 有效粘度比 |
| $\phi_{\text{lattice}}$ | 0.05011 | 格子面积分数 |
| $\tau_{\text{pure}}$ (校正) | 2.6280e-05 | 纯流体剪切应力 |
| $\tau_{\text{susp}}$ (校正) | 2.8131e-05 | 悬浮液剪切应力 |
| 纯流体 tau 误差 | 1.39e-9 % | 应力测量自洽 |
| 悬浮液剖面 R² | 0.99984 | 近线性 Couette 剖面 |
| 粒子力/长度 | -8.99e-07 | 接近力自由条件 |

## ④ 对照表

| 量 | 参考值 | 实测值 | 相对误差 | 判定 |
|----|--------|--------|----------|------|
| $\eta_r$ vs 2D Einstein | 1.1000 | 1.0786 | 1.94% | ✅ < 10% |
| $\eta_r$ vs 3D Einstein | 1.1250 | 1.0786 | 4.12% | ✅ < 10% |

**误差判定**：关键量 $\eta_r$ 对 2D 核对值 1.10 的相对误差为 1.94%，**< 3%**（满足高精度要求）；对 3D 设计值 1.125 的相对误差为 4.12%，**< 10%**（满足容差要求）。

## ⑤ 收敛性与敏感性

1. **网格敏感性**（原 verdict 报告）：64×64/N=4/5000 步 → $\eta_r=1.0815$（rel_err 1.68% vs 2D），与 128×128 结果差 0.3%，均 PASS。
2. **构型敏感性**（原 verdict 报告）：不同种子 seed=2 → $\eta_r=1.1325$（rel_err 2.96% vs 2D），构型散布约 5%（小尺度 N=4 阻塞较高）。
3. **纯流体控制**：tau 误差 1.39e-9%（数值零），速度剖面 R²=1.0（完美线性），证明应力测量自洽。

## ⑥ 失败模式与工件路径

**独立复核结果**：PASS。独立重跑（cj11718）与原 verdict.json 结果 bit-for-bit 一致（eta_r=1.078616698918201，rel_error_2d=0.019439364619817434）。

**造假检测**：无。git diff 显示仅新增 8 个文件，无修改现有代码/参考值/放宽容差。

**工件路径**：
- `runs/LBM-SUSPENSION-VISCOSITY-EINSTEIN-rerun/results.json`（重跑结果）
- `runs/LBM-SUSPENSION-VISCOSITY-EINSTEIN-rerun/stdout.txt`（控制台输出）
- `benchmarks/LBM-SUSPENSION-VISCOSITY-EINSTEIN/audit.json`（本复核报告）
- `docs/m32261/LBM-SUSPENSION-VISCOSITY-EINSTEIN-audit.md`（本文档）

**局限**：未重跑网格收敛研究和粒子数收敛研究（仅单网格 128×128/N=10）。Einstein 极限要求 $\phi \to 0$，φ=0.05 已属稀悬浮但高阶项 $O(\phi^2)$ 可能贡献约 $O(0.0025)$ 量级。
