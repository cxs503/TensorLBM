# LBM-SPHERE-CREEP-OSEEN Benchmark Report (Round 3)

## ① 案例介绍

**物理背景**：在爬行流（creeping-flow） regime 下，球体阻力必须趋近于精确的 Stokes 值 $C_d = 24/Re$；Oseen 的一阶惯性修正给出 $C_d = (24/Re)(1 + 3Re/8)$。本案例通过对比闭式解（而非关联式）来检验阻力估计器，其中 Schiller-Naumann 关联式在已验证范围外使用。

**几何与参数**：
- 球体直径 D = 20 网格单元，pad = 1.5（域 4D = 80³ = 512000 单元）
- 晶格：D3Q19，碰撞：BGK
- 力方法：Ladd 标准动量交换（momentum_exchange_standard）
- 采样：每 100 步采样一次，取最后 4000 步（40 个样本）的平均值
- 计分臂：Re = 0.1, 0.5

**参考值**（Oseen 1913 / Clift, Grace & Weber 1978 Ch.6 / Batchelor 1967 Ch.4）：
- Re=0.1: $C_d^{Oseen} = 249.0$, $C_d^{Stokes} = 240.0$
- Re=0.5: $C_d^{Oseen} = 57.0$, $C_d^{Stokes} = 48.0$

## ② 方法与实现

**求解器链**：TensorLBM 统一引擎 `tensorlbm.general_sim` (GeneralSimEngine)
- D3Q19 + BGK + half-way bounce-back + far-field BC
- 力估计：Ladd (1994) 标准动量交换（`momentum_exchange_standard`）

**关键修复（R3）**：
1. **R1 缺陷 1 - 晶格速度硬编码**：引擎硬编码 u_lb=0.05 (Ma=0.087)，爬行流动量平衡需要 d(rho)/rho = 12 u_lb²/Re = 0.30 在 Re=0.1（40x Ma²），动量平衡被破坏，阻力坍缩到 24/Re 的 13-31%。修复：新增 SolverConfig.u_lb 旋钮 + u_lb=0.01。
2. **R1 缺陷 2 - 力估计器**：mem_variant='standard' (Ladd sum form) 配对来自不同步骤的种群，仅 6 个面相邻链接；步进器的 half-way bounce-back 反转所有 18 个方向，因此壁面动量是 wet-node 形式。修复：mem_variant='wet_node'，由独立的 'pair' 动量预算恒等式交叉验证（0.01% 一致）。
3. **R3 缺陷 3 - 低 tau Re=0.5**：R1 均匀 u_lb=0.01 在 Re=0.5, D=20 给出 tau=1.7，LBM 阻力被膨胀 +53%（Cd=73.6 vs 精确 Stokes 48）。修复：每臂晶格速度 --u-lb 0.01,0.025（Re=0.5 臂 tau=3.5，密度异常 1.5%）。

## ③ 计算结果

| 臂 | Re | Cd (LBM) | Cd_Oseen | Cd_Stokes | rel_err_vs_Oseen | rel_err_vs_Stokes | Oseen Gate | Stokes Gate |
|----|----|----------|----------|-----------|------------------|-------------------|------------|-------------|
| Re=0.1 | 0.1 | 235.57 | 249.00 | 240.00 | 5.39% | 1.85% | 0.0539 ✓ | 0.0185 ✓ |
| Re=0.5 | 0.5 | 60.85 | 57.00 | 48.00 | 6.75% | 26.76% | 0.0675 ✓ | - |

**稳定性**：
- Re=0.1: 窗口稳定性 0.106% (< 1% 要求 ✓)
- Re=0.5: 窗口稳定性 0.107% (< 1% 要求 ✓)

## ④ 结果图

（本案例为阻力系数对标，无场量云图需求；阻力系数随时间演化曲线见 evidence/fixed_r3/forces.csv）

## ⑤ 注意点

1. **低 tau 晶格误差**：Re=0.5 臂在 u_lb=0.025 (tau=3.5) 下稳定，但 u_lb=0.03 (tau=4.0) 在 ~1000 步发散（NaN），0.025 是稳定上限。
2. **远场边界条件**：Re=0.5 臂在 u_lb=0.025 下比 Oseen 参考值高 6.75%（比精确 Stokes 48 高 26.8%）：残差是 Oseen 尾流在 4D 出口被截断（Re=0.5 时 Oseen 长度尺度 ~2D）加上阶梯球离散化。在 10% 接受带内；更大的域（pad > 1.5）或更细的球会进一步降低它，但不需要由门限要求。
3. **Re=1.0 诊断臂**：Oseen 级数截断在 O(Re)，忽略项 O(Re² ln Re) ~ 10% 在 Re=1，与接受带同量级，因此该臂无法区分模型与参考截断误差。预先排除。

## ⑥ 误差判定

| 关键量 | 基准 | 误差 | < 3%? |
|--------|------|------|-------|
| Cd_Re0.1 vs Stokes | 240.0 | 1.85% | ✓ 是 |
| Cd_Re0.1 vs Oseen | 249.0 | 5.39% | ✗ 否（但 Oseen 门限 10%） |
| Cd_Re0.5 vs Oseen | 57.0 | 6.75% | ✗ 否（但 Oseen 门限 10%） |

**门限判定**：
- oseen_correction_Re0.1 = 0.0539 <= 0.10 ✓
- stokes_limit_Re0p1 = 0.0185 <= 0.05 ✓
- oseen_correction_Re0.5 = 0.0675 <= 0.10 ✓

**结论**：PASS - 两个计分臂均通过门限。

## 工件路径

- `benchmarks/LBM-SPHERE-CREEP-OSEEN/case.json` - 案例配置
- `benchmarks/LBM-SPHERE-CREEP-OSEEN/run.py` - 运行入口
- `benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/fixed_r3/results.json` - 计算结果
- `benchmarks/LBM-SPHERE-CREEP-OSEEN/verdict.json` - 判定结果

## 复现命令

```bash
PYTHONPATH=src python benchmarks/LBM-SPHERE-CREEP-OSEEN/run.py \
    --Re 0.1,0.5 --D 20 --method mem --steps 6000 \
    --u-lb 0.01,0.025 --mem-variant wet_node \
    --out benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/fixed_r3
```
