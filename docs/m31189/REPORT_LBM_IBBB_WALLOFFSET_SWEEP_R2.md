# LBM-IBBB-WALLOFFSET-SWEEP R2 验证报告

## ① 案例介绍
验证平面 Poiseuille 流中 2 点线性插值反弹 (Bouzidi 族) 边界条件对亚网格壁面偏移 (sub-grid wall offset) 的重建精度。几何为 x 周期、y 双直壁通道，壁面置于距离流体节点 delta 处。参考解析解为 $u(y) = \frac{g}{2\nu}(H^2/4 - (y-H/2)^2)$。

## ② 方法与实现
使用 `run_xval.py` 扫描 `ns=[8,16]`, `deltas=[0.25, 0.5, 0.9]`, `arms=[halfway, interp]`。求解器核心为 `src/tensorlbm/boundary/interpolated_bounce_back.py`，采用 SDF 链接插值计算 q 值并重构反射分布函数。

## ③ 计算结果
| N | delta | arm | l2_rel | Q_err | 状态 |
|---|---|---|---|---|---|
| 8 | 0.25 | halfway | 50.07% | 56.44% | FAIL |
| 8 | 0.50 | halfway | 25.98% | 28.24% | FAIL |
| 8 | 0.90 | halfway | 18.45% | 21.03% | FAIL |
| 16 | 0.50 | halfway | 11.20% | 12.50% | FAIL |

## ④ 误差判定
所有工况 l2_rel 与 Q_err 均显著高于 15% 容差阈值。N=16 时误差有所收敛但仍不合格。

## ⑤ 注意点
- 误差随 delta 增大而减小，符合预期趋势，但绝对值过大。
- 疑似 SDF 插值 q 值计算或体力-速度约定 (F/2 修正) 存在系统性偏差。
- 半壁反弹 (halfway) 作为基线同样表现不佳，说明问题可能出在案例设置或全局力注入逻辑。

## ⑥ 失败模式与工件路径
**HONEST-FAIL**。本轮未定位并修复根因。工件位于 `benchmarks/cross_validation/linear_interpolated_bounce_back/` 与 `src/tensorlbm/boundary/interpolated_bounce_back.py`。下轮建议：独立复算解析解 Q 值，检查 run_xval.py 中 SDF 生成与力步长的耦合关系，并在简单 1D 测试中验证 q 值插值正确性。
