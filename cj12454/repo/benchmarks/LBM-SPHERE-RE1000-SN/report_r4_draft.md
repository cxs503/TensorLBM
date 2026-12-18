# LBM-SPHERE-RE1000-SN R3 (mission 30608) — Solver Fix Report

## ① 案例介绍 (Case Introduction)

**物理背景**: 3D 光滑球体绕流，Re = U·D/ν = 1000（Schiller-Naumann 关联式有效窗口边缘，亚临界涡街尾流）。时间平均阻力系数 C_D = F_D/(0.5·ρ·U²·π·D²/4) 与标准球体阻力关联式对比。

**参考值**: Schiller & Naumann (1935), C_D = 24/Re·(1+0.15·Re^0.687)，在 Re=1000 处 = 0.4383（环境内复算，非转录）。交叉验证：Re=100 处 = 1.0917，与仓内已验证 sphere_re100 B1 锚点 Cd=1.09 一致。

**几何/参数表**:
| 参数 | 值 |
|------|-----|
| Re | 1000 |
| ρ | 1.0 |
| 晶格 | D3Q19 |
| 碰撞 | MRT (collide_mrt3d_low_memory) |
| 壁面 | BFL 插值反弹 (sub-cell q) |
| 力估计 | Ladd 动量交换 (per-link ledger) |
| 远场 | Dirichlet clamp (hard) / non-eq (noneq) |
| D (球径) | 24 lu |
| τ | 0.5036 |
| u_lb | 0.05 |
| 域 | (up+down)·D × 2·lat·D × 2·lat·D |

## ② 方法与实现 (Method & Implementation)

**R3 修正内容** (mission 30608):

1. **域方向 bug 修复** (`build_domain`): 修复前 x/z 尺寸互换——流向 (x) 仅 `2·lat·D` 而非 `(up+down)·D`，导致尾流下游空间不足（仅 `lat·D` 而非 `down·D`），且球体在 z 方向偏心。修复后流向正确为 `(up+down)·D`，球体在 y/z 方向居中。

2. **固体掩码约定修复**: 修复前使用 wet-node 约定 `r2 <= (R-0.5)²`，在 BFL 壁面 (R) 与固体区域 (R-0.5) 之间留下 0.5 格流体泄漏层。修复后使用仓内 BFL 约定 `r2 < R²`，固体区域与 BFL 壁面一致。

**回归单元测试** (`tests/test_lbm_sphere_re1000_sn_r3.py`):
- `test_build_domain_flow_axis_length`: 验证流向长度 = (up+down)·D
- `test_build_domain_transverse_centred`: 验证球体在 y/z 方向居中
- `test_solid_mask_covers_bfl_wall`: 验证固体掩码覆盖 (R-0.5, R] 壳层

三个测试在修复前代码上全部 FAIL，修复后全部 PASS。

## ③ 计算结果 (Computational Results)

**R4 运行** (D=24, 16000 steps, 128 threads, cluster n330):

| 量 | 值 |
|----|-----|
| C_D (mean, last-20% window) | [待填] |
| C_D (prev window) | [待填] |
| drift (%) | [待填] |
| C_D (std) | [待填] |
| Re_eff | 1000.0 |
| τ | 0.5036 |
| 域 (lu) | [144, 144, 192] |
| 步数 | 16000 |
| 发散? | [待填] |
| 质量漂移 (ppm) | [待填] |
|  shedding 周期 (steps) | [待填] |
| 发展后 shedding 周期数 | [待填] |

## ④ 结果图 (Result Figures)

- `figures/cd_vs_step_r4.png`: Cd vs step（含参考线与 8% 门限带）
- `figures/convergence_r4.png`: 窗口平均 Cd vs 窗口起点（收敛性检查）

## ⑤ 注意点 (Notes & Limitations)

1. **分辨率限制**: D=24 时边界层约 0.72 格，欠分辨。BFL sub-cell 壁面无法完全捕捉，导致有效体"更胖"，形式阻力高估。
2. **稳定性**: τ=0.5036 仅高于 0.5 稳定极限 0.0036，长时运行可能发散。R2 证据显示 D=24/5k 和 D=16/12k 发散。
3. **尾流域**: down=5D 远小于规格的 >=20D，Re=1000 涡街可能与出口交互。
4. **稳态判据**: 需要 >=5 个 shedding 周期（发展后），drift < 1e-3。

## ⑥ 误差判定 (Error Assessment)

| 量 | ref | got | 误差 | <8%? |
|----|-----|-----|------|------|
| C_D | 0.4383 | [待填] | [待填] | [待填] |

**是否 <3%**: [待填]（无 3% 基准，8% 为门限）
