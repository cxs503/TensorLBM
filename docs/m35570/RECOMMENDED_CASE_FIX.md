# m35570 · 建议的 case 修正（未落盘：目标文件在本单 EDIT_WHITELIST 之外）

> 本单 EDIT_WHITELIST = `docs/`, `artifacts/`；下列文件位于 `benchmarks/` 与 `src/`，**未修改**。
> 这里给出可机械执行的修正清单与验证命令，由 case owner 决定是否采纳。

## 为什么要改（证据）

| 证据 | 数值 |
|---|---|
| legacy 估计器（整条记录全局极值）误差随网格**不降反升** | D20 +24.51 % → D28 +36.04 % → D40 +35.07 % → D48 +46.99 % |
| 同一记录改用"丢弃 9 周期 + 逐周期中位数" | D20 +19.72 % → D28 +19.87 % → D40 +4.74 % → D48 +7.95 % |
| 库默认 5 周期窗口下基频拟合仍被增长段拉低（D40） | drop5 +2.74 % vs drop9 +4.35 % |
| 库内基频估计器在含瞬态窗口上给出假性完美值（D28 新算例） | 库内 cl_amp 1.0024（+0.24 %），同记录逐周期中位数 +19.87 % |
| 交付工件 Δp 误差口径混用（Δp/(0.5ρU²) vs 论文 Δp/(ρU²)） | 工件 110–121 %；正确口径 +4.24 %（D40） |

## 建议改动（按文件）

1. `benchmarks/verified/cylinder/re100_dfg/run.py`
   - 第 55 / 208 / 308 行的 `transient_periods` 默认 `5.0` → `9.0`（或加入包络稳定检测：
     以最后 6 个周期中位数为基准、包络连续落在 ±5% 内的首个周期为窗口起点）。
   - 聚合结果里的 `cl_amp` 改用**逐周期半峰峰值的中位数**（`cl_amp_stats["amp_peakpick_median"]`），
     基频值仅作交叉校验；两法分歧 > 10% 时置 `cl_amp_warning` 并拒绝给出判级数值。
2. `src/tensorlbm/validation/cylinder_dfg.py`
   - 第 454 行 `out["amp"] = best[0]`：当 `peakpick_excess_pct > fundamental_tolerance_pct`
     （第 456 行已有该判据）时不应继续把基频值作为主结果；建议改报 `amp_peakpick_median`
     或 `status="unresolved"`（`amp=nan`），以免含瞬态窗口给出假性通过。
   - 第 175 行 `CaseConfig.transient_periods` 默认 `5.0` → `9.0`。
3. `benchmarks/verified/cylinder/re100_dfg/artifacts/level_*.json` + `result.json`
   - 用新协议重跑（或用 `docs/m35570/dfg_isolation.py score` 对冻结 `*.series.npz` 重新打分），
     同时修正 Δp 误差口径（对照 `dp_half_rho_u2` 带 4.92–5.00）。
4. `benchmarks/pending/cylinder_re100_dfg/validation_status.json`
   - 第 20 行 `"lbm_validation_pass": false`：在重算后按 5% 矩阵容差重新裁定
     （本单实测 D40 修正后 +4.74 %，D48 +7.95 %）。
   - 若采纳"3% 声明"，需同时把 `u_mean` 降到 0.06（Ma_max ≤ 0.16）：
     本单实测 D40+u0.06 四量全部 < 3%（C_L +1.63 %、
     C_D -0.54 %、St +1.19 %、
     Δp +2.29 %）。

## 验证命令（改完后）

```bash
PYTHONPATH=src python3 docs/m35570/dfg_isolation.py score \
  --series frozen_D40_u0833=benchmarks/verified/cylinder/re100_dfg/artifacts/level_D40_u0833.series.npz:40:0.0833:0.05 \
  --out /tmp/rescore.json
PYTHONPATH=src python3 -m pytest docs/m35570/test_dfg_isolation.py -q
```
