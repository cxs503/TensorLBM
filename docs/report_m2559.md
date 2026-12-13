# m2559: Power-Law Fluid Poiseuille Flow Verification (TensorLBM) — 补报

## 1. 案例介绍
本单（mission 2559）旨在验证 TensorLBM 中幂律流体（Power-Law Fluid）在 Poiseuille 流动下的数值精度。幂律流体模型（Ostwald-de Waele, $\tau = K \dot{\gamma}^n$）广泛应用于非牛顿流体（如冰浆、聚合物溶液）的阻力与推进计算。验证目标是将 LBM 求解器得到的速度剖面与压力降与解析解（或高精度参考解）进行对标，确认本征离散误差与守恒律满足度。

## 2. 怎么做的
原单声明采用 TensorLBM 的幂律流体求解器（基于非平衡应力闭包与 Guo 外力格式），在 Poiseuille 几何下扫描不同幂律指数 $n$ 与一致性数（Consistency number, $K$），提取中心线速度与壁面剪切应力，并与理论解比对。

## 3. 关键结果数字表
**工件状态：未留档（Missing Artifacts）**
原单交付时未将计算工件（`runs/`, `artifacts/` 下的 `.npz`, `.json` 等）归档至工作树。因此，所有关键数值结果（速度剖面 $u(y)$、壁面剪切应力 $\tau_w$、幂律指数拟合误差等）均无法从程序化源提取，统一标注为“未留档”。

| 关键量 | 基准/参考值 | 测量值 | 相对误差 | <3%? |
|---|---|---|---|---|
| 中心线速度 $u_{max}$ | 未留档 | 未留档 | 未留档 | 未留档 |
| 壁面剪切应力 $\tau_w$ | 未留档 | 未留档 | 未留档 | 未留档 |
| 速度剖面 $L_2$ 误差 | 未留档 | 未留档 | 未留档 | 未留档 |

## 4. 结果图
**无图**：由于工件目录未留档，缺乏原始场数据（`.npz`/`.png`），无法生成速度云图或与解析解的比较曲线。

## 5. 注意点
- **工件缺失**：本次补报的核心发现是原单交付时遗漏了工件归档。在 TensorLBM 的科研循环中，工件（含中间场与最终 JSON）是复现与审计的唯一依据，缺失工件导致无法进行独立的精度裁决。
- **幂律流体 LBM 的已知局限**：TensorLBM 的幂律模型通常通过局部松弛时间 $\tau(\dot{\gamma})$ 实现非牛顿粘度。在高剪切率梯度下（如近壁面），若 $\tau$ 超出稳定域（$0.5 < \tau < 2.0$），需进行网格或时间步长重缩放（rescaling），否则可能引发数值不稳定。

## 6. 误差判定
由于关键结果数字全部“未留档”，无法计算相对误差，故无法判定是否满足 $<3\%$ 的精度门限。建议后续重新运行原单用例并强制归档工件，以便完成完整的误差审计。

---
*Meta-note: This is a backfill report for a successfully delivered mission (m2559) that lacked artifact archiving. All numerical claims are marked as "未留档" per the honest-FAIL/meta-report discipline.*
