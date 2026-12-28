# BENCH-LBM-NEBB-POISEUILLE-2D 独立复核报告 (m35818)

## ① 案例介绍
**物理背景**：二维通道流动，由均匀体积力驱动，采用力修正 NEBB（非平衡边界条件）壁面闭合。稳态速度剖面应与无滑移壁面行上的封闭形式泊肃叶解匹配。
**几何与参数**：
- 通道行数 `ny` = 10, 18, 26
- 体积力 `Gx` = 0.001
- 运动粘度 `nu` = 0.2
- 参考值：`u_max = Gx * H^2 / (8 * nu)`，其中 `H = ny - 1`（壁面行上的无滑移平面）。对于 `ny=18`，`H=17`，`u_max = 0.180625`。

## ② 方法与实现
**Arm A (NEBB)**：使用 `tensorlbm.nebb_bodyforce.BodyForceChannel` (D2Q9, NumPy float64)。力修正 NEBB 壁面闭合 + Guo 体积力。无滑移平面位于壁面行上，参考剖面为 `u(y) = Gx/(2*nu) * y * (H-y)`，`H=ny-1`。
**Arm B (D3Q19)**：使用 `tensorlbm.gpu_core_path.GPUCorePathSolver` (D3Q19, torch float64, eager)。Guo  forcing + 半滑移反弹。半滑移 BB 将无滑移平面置于壁面行外半个网格处，参考剖面使用 `H=ny-2`。驱动方式与 Arm A 相同体积力 `Gx=0.001`。

## ③ 计算结果
| 臂 | ny | H | u_max (got) | u_max (ref) | max_rel_global | 步数 |
|---|---|---|---|---|---|---|
| A | 10 | 9 | 0.05000000 | 0.05000000 | 3.206e-14 | 1401 |
| B | 10 | 8 | 0.03994999 | 0.03937500 | 1.460e-02 | 1000 |
| A | 18 | 17 | 0.18000000 | 0.18000000 | 1.144e-13 | 4401 |
| B | 18 | 16 | 0.15994986 | 0.15937500 | 3.608e-03 | 3600 |
| A | 26 | 25 | 0.39000000 | 0.39000000 | 1.701e-13 | 9201 |
| B | 26 | 24 | 0.35994937 | 0.35937500 | 1.600e-03 | 7800 |

## ④ 结果对照与误差判定
- **Arm A (NEBB)**：所有 `ny` 下的 `max_rel_global` 均在 `1e-13` 量级，远低于 `1e-12` 的机器精度目标。PASS。
- **Arm B (D3Q19)**：所有 `ny` 下的 `max_rel_global` 均在 `1.6%` 以下，远低于 `3%` 的拉伸目标和 `15%` 的容差。PASS。
- **核心案例 nuance**：`ny=18` 时 `H=17` 为奇数，抛物线峰值落在网格节点之间。离散封闭形式最大值为 `Gx*(H^2-1)/(8*nu) = 0.18`。求解器复现离散封闭形式剖面的精度为机器精度（`max_rel_global ~1e-13`）。离散与连续 `u_max` 之间 `0.35%` 的差距是网格效应，而非求解器误差，远低于 `15%` 的容差和 `3%` 的拉伸。

## ⑤ 注意点
- **网格效应**：对于奇数 `H`，离散网格无法精确捕捉连续抛物线的顶点。这是数值离散的自然结果，不影响验证结论。
- **半滑移 BB 约定**：Arm B 使用 `H=ny-2` 的参考约定，与半滑移反弹条件的物理位置一致。
- **复现性**：独立重跑结果与上轮（m35806）完全一致，`verdict` 为 PASS。

## ⑥ 失败模式与工件路径
- **失败模式**：无。所有臂和所有 `ny` 均通过验证。
- **工件路径**：
  - `benchmarks/LBM-NEBB-POISEUILLE-2D/case.json`
  - `benchmarks/LBM-NEBB-POISEUILLE-2D/run.py`
  - `benchmarks/LBM-NEBB-POISEUILLE-2D/results.json`
  - `benchmarks/LBM-NEBB-POISEUILLE-2D/verdict.json`
  - `benchmarks/LBM-NEBB-POISEUILLE-2D/fig_profile.png`
  - `benchmarks/LBM-NEBB-POISEUILLE-2D/fig_convergence.png`
  - `benchmarks/LBM-NEBB-POISEUILLE-2D/audit.json`
