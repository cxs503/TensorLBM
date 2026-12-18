# LBM-IBBB-WALLOFFSET-SWEEP

强制平面 Poiseuille 亚网格壁偏移扫描：2 点线性插值反弹（Bouzidi 族）vs 精确解析剖面。
x 周期、y 双直壁通道，壁面置于亚网格距离 delta 处（H=(N-1)+2*delta），D2Q9/BGK，
tau=0.8 (nu=0.1)，u_max_target=0.02，delta in {0.25, 0.5, 0.9}，N in {8, 16}，
两臂：halfway（生产算子 `bounce_back_cells`，对照）与 interp
（`tensorlbm.boundary.interpolated_bounce_back_2d`，受试）。

## 一键复现

```
PYTHONPATH=src python3 benchmarks/LBM-IBBB-WALLOFFSET-SWEEP/run.py
```

内部复用 `benchmarks/cross_validation/linear_interpolated_bounce_back/run_xval.py`
（未另起炉灶）。新运行默认把 `results.json`、`table.csv` 和 `comparison.json` 写到
`outputs/ibb_walloffset_sweep/`，可用 `--out` 指定其他目录。案例目录现存的 `artifacts/` 和 `comparison.json` 保存 R1 历史结果。
全扫描 12 配置约 2.5 min CPU（本地 <10 min，无需集群）。

## 参考值（独立复算，零手抄）

- u_max = g*H^2/(8*nu) = 0.02（g 按 H 反解，构造恒等式）
- Q = g*H^3/(12*nu) = 0.106667（N=8, delta=0.5：H=8.0, g=2.5e-4, nu=0.1）
- 精确剖面离散节点和 = 0.107500，相对连续 Q 的求积偏差 +0.78%（N=8，O(h^2)）

## R1 判定（2026-12-09）

**FAIL**（honest-FAIL，详见 `verdict.json`）：

- 主判据 l2_rel（interp 臂，参考配置 N=8, delta=0.5）= 32.26% > 15% 容差
- u_max 相对误差 22.0%；Q 相对误差 36.1%（离散和口径）/ 31.7%（梯形连续通量口径）
- 12 配置 interp 臂 l2_rel 介于 18.78%–44.82%，全部超差

失败模式：两臂共有常数有效宽度偏移 ~+0.7 格（剖面=精确抛物线+常数偏移，
Couette 型伪分量）。halfway 对照臂在 delta=0.5（壁恰在 half-way 面、几何偏移
按构造为 0）仍 l2_rel=25.98%、delta_eff=+0.7142。同一简单力源在仓内
`lbmconfig_poiseuille` 基准中仅 0.26% 误差（力源排除）；wrap-floor purge 开/关
剖面逐位相同（purge 排除）。常数偏移两臂共有 → 指向 harness 的固体行全交换
反弹 + 亚网格 SDF 几何组合（run_xval.py 层面），而非
`interpolated_bounce_back_2d` 算子本身。本单数字与仓内历史证据
`benchmarks/cross_validation/linear_interpolated_bounce_back/evidence/`
（historical/results.json、2026-11-25-cpu-quick.json，primary_gate=failed）完全复现。

下一步（建议另立求解器审计单）：受控几何上对账 `bounce_back_cells`（固体行全交换）
与 `lbmconfig_poiseuille` 流体行 wall-buffer 两种无滑移实现的有效壁位置，
定位常数 +0.7 偏移来源后复跑本基准。

## 文件

- `case.json` — 案例规格（机器入表）
- `run.py` — 一键复现入口
- `comparison.json` — 逐量对照（ref/got/rel_error，程序化生成）
- `verdict.json` — R1 判定
- `artifacts/` — 全扫描 results.json / table.csv（n8、n16 分批原始输出）
- `fig_profiles.png` / `fig_delta_eff.png` / `fig_sweep.png` — 报告图
