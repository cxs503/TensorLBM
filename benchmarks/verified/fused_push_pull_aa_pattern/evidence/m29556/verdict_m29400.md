# 交差核验报告：XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN (m29400)

## ① 案例介绍
**物理背景**：二维 Taylor-Green 涡衰减 (D2Q9 BGK)。该算例是 LBM 验证的"Hello World"，具有闭式解析解 (Krueger et al. 2017, Ch.13)。
**几何与参数**：周期性边界，网格 n ∈ {32, 48, 64}，马赫数 Ma=0.02，无量纲粘度 ν=1/6 (τ=1.0)，初始速度幅值 u_max=0.02。
**验证目标**：核验 `fused_push_pull` (AA-pattern 融合推挽) 内核与标准 `ab` (stream+collide) 参考在浮点精度内的等价性，以及两者相对于解析解的精度。

## ② 怎么做
**方法/流程**：
1. 使用 `benchmarks/verified/fused_push_pull_aa_pattern/run.py` 独立复跑算例。
2. 对每个网格尺寸运行 `ab` 和 `fused_push_pull` 两个臂 (arm)。
3. 计算宏观量 (ρ, ux, uy) 相对于闭式解的相对 L2 误差。
4. 检查质量守恒 (相对漂移) 和粘度反演误差。
5. 运行两个负向控制 (negative controls)：粘度+25% 偏置、镜像初场，验证门限有效性。
**工具链**：TensorLBM (PyTorch backend)，matplotlib 绘图，`verify.py` 机器裁判。

## ③ 计算结果
| 指标 | 目标/门限 | 实测值 (n=64) | 判定 |
|---|---|---|---|
| ux 相对 L2 误差 (ab) | < 3% | 0.1121% | ✅ PASS |
| uy 相对 L2 误差 (ab) | < 3% | 0.1121% | ✅ PASS |
| ux 相对 L2 误差 (fused) | < 3% | 0.1121% | ✅ PASS |
| uy 相对 L2 误差 (fused) | < 3% | 0.1121% | ✅ PASS |
| 状态等价性 max|f_fused - collide(ab)| | < 1e-12 | 3.33e-16 | ✅ PASS |
| 跨臂速度相对 L2 | < 1e-10 | 3.07e-14 | ✅ PASS |
| 质量相对漂移 | < 1e-12 | 2.65e-14 | ✅ PASS |
| 收敛阶 (ab) | ≥ 1.0 | 2.063, 2.182 | ✅ PASS |
| 收敛阶 (fused) | ≥ 1.0 | 2.063, 2.182 | ✅ PASS |
| 负向控制 (nu+25%) | ≥ 15% | 32.39% | ✅ PASS |
| 负向控制 (mirror_x) | ≥ 15% | 193.65% | ✅ PASS |

## ④ 结果图
(见下方嵌入的 fig1/fig2/fig3)

## ⑤ 注意点
- **AA-pattern 核心**：利用碰撞算子守恒性，在 pull 阶段实时重构 post-collision 分布，无需显式存储中间场。单缓冲模式需先物化 pull 结果以避免 per-node 更新的数据竞争 (hazard)。
- **边界条件**：半反弹 (halfway bounce-back) 在融合循环内表达，严格守恒质量。
- **局限**：当前验证仅覆盖周期性边界与无外力 Taylor-Green 衰减。含壁面/外力的工程算例需额外验证。

## ⑥ 误差判定
关键量 ux/uy 相对 L2 误差实测 **0.1121%**，显式回答：**是，< 3%** (且远低于 15% 业主门限)。状态等价性在机器精度 (3.3e-16) 内，证明 fused_push_pull 与标准 stream+collide 数学等价。

---
*核验人：board-audit (m29556) | 基准：tensor_benchmark_cases (XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN)*
