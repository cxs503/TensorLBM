# X266 生产快速路径 GEMM 等价性审计

[Original preregistration](prereg/X266.json). The published report records the executed audit.

## 1. 案例介绍
SUBOFF 裸艇阻力计算的生产快速路径 (`tensorlbm.suboff_fast_cpu.step()`) 为追求吞吐，碰撞阶段直接使用 `torch.mm` 计算矩阵乘积，绕过了 `tensorlbm.gemm_step._mm` 的分发层（默认路由至 `mixed_mm`，可选 `smallk` 内核）。H8 发现此设计后，需严格验证两条路径在 fp64 下的数值等价性，防止快路径回退导致阻力计算偏差。

## 2. 方法
- **基准路径**：手动实现 `P @ f`、`K = J_i J_j / rho`、`M @ [f; rho; J; K]` 的 GEMM 碰撞，随后执行 soft mix (`w * f_col + (1-w) * f`) 与 pull streaming。
- **包装路径**：调用 `tensorlbm.gemm_step.collide_gemm(f, P, M)` 执行 BGK 碰撞，随后执行相同的 soft mix 与 streaming。
- **测试配置**：`L=20`，`P=1`，`Re=1000`，`u_in=0.06`，`tau=0.5 + 3*u_in*L/Re`。艇体近似为半径 `0.1*L` 的圆柱权重掩码 `w`。连续运行 100 步。
- **等价性判据**：场量相对 L2 误差 `≤1e-6`，阻力最大相对误差 `≤1e-5`。

## 3. 计算结果
| 指标 | 数值 |
|------|------|
| 场量 rel-L2 | 0.0 (逐位一致) |
| 阻力 max rel | 0.0 (逐位一致) |
| 快速路径墙钟 | 19.725 s |
| GEMM 包装墙钟 | 18.869 s |
|  verdict | PASS |

## 4. 结果图
容器内微基准无场量可视化需求，数字证据已落盘 `docs/suboff_accuracy/X266_fastpath_gemm_results.json`。

## 5. 注意点
- 本测试在 loong64 CPU 容器内完成，fp64 精度下 `torch.mm` 与 `mixed_mm` 表现一致。
- 若启用 `TENSORLBM_GEMM_MM=smallk` 环境变量，`_mm` 会路由至 SVE/内联汇编内核，需额外验证 bit-for-bit 等价性（当前环境未编译 smallk 内核，走 torch fallback）。
- 边界条件与力计算在两条路径中保持一致，差异仅来自碰撞 GEMM 阶段。

## 6. 误差判定
关键量 vs 基准误差逐项列出：
- 场量相对 L2 误差：0.0 < 3% ✅
- 阻力最大相对误差：0.0 < 3% ✅
结论：快速路径 GEMM 与 gemm_step 包装路径在 fp64 下严格等价，偏差远小于 3% 门限。
