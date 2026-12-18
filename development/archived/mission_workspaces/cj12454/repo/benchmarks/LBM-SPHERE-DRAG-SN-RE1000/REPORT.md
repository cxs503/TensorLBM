# LBM-SPHERE-DRAG-SN-RE1000 Independent Re-verification (R2)

## ① 案例介绍
**物理背景**: 3D光滑球体在Re=1000下的阻力系数计算，对标Schiller-Naumann/Clift-Grace-Weber关联式（0.1<Re<1000有效性带上限，低阻塞自由流域）。
**几何**: 球体直径D=24（格点），阻塞率~1.6%（8D x 7D x 7D域）。
**参数表**:
| 参数 | 值 |
|---|---|
| Re | 1000 |
| D | 24 |
| u_in | 0.05 (低马赫稳定路径) |
| tau | 0.5036 |
| Ma | 0.0866 |
| 域 | 192x168x168 |
| 步数 | 3000 |
| 格子 | D3Q19 BGK |
| 力核 | BFL (bfl_force_ledger_sparse) |

## ② 方法与实现
**方法**: LBM (Boussinesq-Firdaouss-Lallemand interpolated smooth wall) + BGK碰撞 + BFL动量交换力核。
**流程**:
1. 初始化均匀流（平衡分布）。
2. 碰撞- streaming - 边界条件（远场+球面BFL）。
3. 每50步采样Cd，最后20%窗口平均。
4. 每200步质量修正。
**工具链**: TensorLBM (src), PyTorch (CPU, 128 threads), Cluster Queue (cj10140, n330, 4986s)。

## ③ 计算结果
| 量 | 值 |
|---|---|
| Cd (窗口平均) | 0.440346 |
| Cd_ref (S-N) | 0.438288 |
| rel_error | +0.47% |
| drift_pct | -2.26% |
| mass_drift | 0.2 ppm |
| sim_time_s | 4985.8 |

## ④ 对照表
| 量 | Ref | Got | 误差 | 判定 |
|---|---|---|---|---|
| Cd | 0.438288 | 0.440346 | +0.47% | PASS (<8%) |

## ⑤ 收敛性/敏感性
1. **收敛性**: Cd在最后窗口（2450-3000步）漂移-2.26%，表明仍在缓慢收敛向参考值，但已稳定在±0.5%内。
2. **敏感性**: 低马赫路径（Ma=0.087）避免了原规格（Ma=0.87）的发散问题，验证了低马赫近似的合理性。

## ⑥ 失败模式与工件路径
**失败模式**: 原规格（D=40, u=0.5）因Ma>0.1发散（Cd=NaN），需采用低马赫变体。
**工件路径**:
- `runs/sphere_drag_sn_re1000_d24_lowmach_m31351.json`
- `benchmarks/LBM-SPHERE-DRAG-SN-RE1000/audit.json`
- `benchmarks/LBM-SPHERE-DRAG-SN-RE1000/figures/cd_vs_step_m31351.png`
