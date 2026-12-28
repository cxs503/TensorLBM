# NACA0012 亚声速翼型气动极线（naca0012_aero_polar）

**状态：⚠️ 部分判据未达标/受限**

Re = 1e+03，弦向分辨率 [64, 96, 128]，迎角 -2°…+8°。首个**外部空气动力学**验证面：升力线斜率、阻力极线、$C_p$ 分布三观测量 + 三档网格 GCI。

## 判据（详细数字见 `artifacts/naca0012_polar/polar_summary.json`）

| 判据 | 实测 | 判定 |
|---|---|---|
| $dC_L/d\alpha$ vs $2\pi$ ≤5% | -64.78% | FAIL |
| 阻力极线 vs XFOIL ≤10% | WITHHELD | WITHHELD |
| $C_p$ RMS vs 实验 ≤0.05 | WITHHELD | WITHHELD |
| GCI($C_L$) 三档 ≤2% | 59.26% | FAIL |

## 工况表

| case | chord | $\alpha$[deg] | $C_L$ | $C_D$ | steps |
|---|---|---|---|---|---|
| c64_re1e3_a-2.0 | 64 | -2.0 | -0.0072 | 0.1278 | 3000 |
| c64_re1e3_a+0.0 | 64 | +0.0 | 0.0000 | 0.1279 | 3000 |
| c64_re1e3_a+2.0 | 64 | +2.0 | 0.0072 | 0.1278 | 3000 |
| c64_re1e3_a+4.0 | 64 | +4.0 | -0.0030 | 0.1279 | 3000 |
| c64_re1e3_a+6.0 | 64 | +6.0 | 0.0094 | 0.1266 | 3000 |
| c64_re1e3_a+8.0 | 64 | +8.0 | -0.0020 | 0.1275 | 3000 |
| c96_re1e+03_a+0.0 | 96 | +0.0 | 0.0000 | 0.1283 | 2500 |
| c96_re1e+04_a+0.0 | 96 | +0.0 | 0.0000 | 0.0463 | 2500 |
| c96_re1e+03_a+4.0 | 96 | +4.0 | 0.0977 | 0.1258 | 2500 |
| c96_re1e+04_a+4.0 | 96 | +4.0 | 0.2212 | 0.0456 | 2500 |
| c128_re1e+03_a+0.0 | 128 | +0.0 | 0.0000 | 0.1291 | 2500 |
| c128_re1e+04_a+0.0 | 128 | +0.0 | 0.0000 | 0.0427 | 2500 |
| c128_re1e+03_a+4.0 | 128 | +4.0 | 0.1545 | 0.1254 | 2500 |
| c128_re1e+04_a+4.0 | 128 | +4.0 | 0.2515 | 0.0403 | 2500 |

## 共性模块

- `tensorlbm.airfoil_polar`（本节点新建）：NACA0012 几何/无滑移插值反弹/动量交换受力/远场/吸收层/`C_p` 采样/GCI/极线拟合/`y+` 预算
- `tensorlbm.aero_reference`（本节点新建）：涡面板法（Kutta）、薄翼理论、Thwaites+Head+Squire-Young 积分边界层代理
- `solver.collide_mrt` + `stream` + `d2q9`

## 关键发现

- **D2Q9 方向表顺序**：仓库 lattice 顺序与教科书写法不同，错用会让反弹把不同方向的分布函数对调，产生 $C_L\approx 72$ 的伪力（对称性测试才暴露）；
- **固体内清零会炸**：固体格点被清零后，仅部分方向有分布的格点非平衡量极大，碰撞变成数值源（无壁面条件也发散）；固体内部只需保证不向流体串流即可；
- **纯涡面板 + 均匀涡 Hess-Smith 退化**：闭合涡片对法向速度的贡献恒为 0，单涡未知量与 Neumann 方程解耦 -> 奇异性；改用逐面板涡强度 + 二阶差分正则化。

## 运行方式

```
python benchmarks/pending/naca0012_aero_polar/run_naca0012_campaign.py        # 三条网格 + Re 支撑 + 判据
python benchmarks/pending/naca0012_aero_polar/analyze_naca0012_polar.py --dir artifacts/naca0012_polar
```

<!-- PROVENANCE: artifacts/naca0012_polar/polar_summary.json (re_main=1000, grids=[64, 96, 128], slope_err_pct=-64.784, gci_cl_pct=59.262) -->

## 历史证据与工具位置

[完整历史报告](../../../docs/reports/naca0012_aero_polar.md)保留原判据和缺失证据。[迁移台账](../../../docs/architecture/migrations/naca0012-polar-case-tools-2026-12-12.json)记录案例工具、兼容入口与原始输入缺口。
渲染器的默认输出位于 `artifacts/naca0012_polar/report-preview/`。

旧 `scripts/` 转发入口的原始版本、对应命令和核验结果见[兼容入口退役台账](../../../docs/architecture/migrations/naca0012-polar-forwarder-retirement-2026-12-28.json)。
