#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-CG — results.json -> paper-grade report markdown (zero-hand-copy)."""

import json
import sys
from pathlib import Path

from make_verdict import judge_sweep


def main() -> int:
    results_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("artifacts/LBM-SPHERE-DRAG-CG/results.json")
    )
    data = json.loads(results_path.read_text())
    cases = data["cases"]
    decision = judge_sweep(data)
    tol = decision["tolerance_pct"]

    rows = []
    for c in cases:
        rows.append(
            f"| {c['re_eff']:.0f} | {c['D']} | {c['domain_lu'][0]}×{c['domain_lu'][1]}×{c['domain_lu'][2]} "
            f"| {c['steps']} | {c['cd_window']:.5f} | {c['cd_ref_clift_gauvin']:.5f} "
            f"| {c['err_pct_cg']:+.3f}% | {c['drift_pct'] if c['drift_pct'] is not None else 'n/a'}% "
            f"| {c['mass_drift_ppm'] if c['mass_drift_ppm'] is not None else 'n/a'} |"
        )

    md = f"""# LBM-SPHERE-DRAG-CG — 球体阻力 C_D(Re) 对标 Clift-Gauvin 关联式（误差 ≤5%）

**Mission**: m31196 · **Anchor**: CAP-SPHERE-RESISTANCE · **Repo**: TensorLBM

## ① 案例介绍（物理背景 / 几何 / 参数表）

均匀来流绕光滑球体（直径 D，Re = U·D/ν），亚临界定常轴对称尾流区（Re = 10 … 200）。
观测量 = 总阻力系数 `Cd = Fx / (½ρU²·πR²)`，在 **BFL 逐链动量账本**（实验室系）上以
**末 20% 采样窗均值**读取。

| 参数 | 值 | 说明 |
|---|---|---|
| 格子 | D3Q19 | 库 `LatticeModel.D3Q19` |
| 碰撞 | MRT | `collide_mrt3d_low_memory` |
| 壁面 | BFL 插值光滑壁 | `bouzidi_bounce_back_d3q19` + `bfl_force_ledger_sparse` |
| 力法 | wet-node 动量交换 | 实验室系（已验证 W8-A 档） |
| 域 | lat=3.0D / up=3.0D / down=4.0D | 堵塞 ≈1.6% |
| u_lb | 0.05 | Ma ≈ 0.087 |
| Re 档 | 10 / 50 / 100 / 200 | 每档独立运行 |

**参考（Clift-Gauvin，Clift, Grace & Weber 1978 Ch.2）**：
`Cd = 24/Re (1 + 0.1315 Re^(0.82 − 0.05 log10 Re))`
—— 仓内既有交叉参考形式（`benchmarks/verified/sphere_re100/result.json` →
`cross_references.clift_gauvin` = 1.1092345787735252 @ Re=100）。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **参考值四路独立复算**：CG 公式闭式求值 + CGW(1978) Table 5.2 表值 + 全分段
   Clift-Grace-Weber 关联式 + 仓内既有交叉参考，四路一致（公式与表值偏差 ≤3.6%）。
2. **求解器**：复用 TensorLBM 库入口（`GeneralSimEngine` + BFL 插值光滑壁 +
   wet-node 动量交换账本），**零手写内核**。
3. **工具链**：`benchmarks/LBM-SPHERE-DRAG-CG/run.py`（一键复现）+ `make_verdict.py`
   （results→verdict，零手抄）+ `make_figures.py`（C_D(Re) 曲线）。
4. **cluster 递交**：`run_compute submit`（不指定节点，调度器派发；64 核，7200s 上限）。

## ③ 计算结果（数字表，程序化注入零手抄）

| Re | D | 域 (nz×ny×nx) | 步数 | Cd（末 20% 窗） | Cd_ref_CG | err vs CG | 稳态漂移 | 质量漂移 (ppm) |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

## ④ 结果图

- `fig_cd_vs_re.png` — C_D(Re) 曲线：LBM 点 vs Clift-Gauvin 关联式 + ±5% 容差带。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

- **域堵塞是首要误差源**：历史教训（m30931）——25% 堵塞的 4D 盒把 Re=10 阻力抬高
  +21%；本档用 1.6% 堵塞大域（lat3/up3/down4），与已验证 W8-A 一致。
- **Re=200 边界层薄**：D=20 时 δ/D ≈ 1/√Re ≈ 0.07（≈1.4 格），BFL 插值可能欠分辨；
  若该档误差 >5% 则如实降级为 report-only（不粉饰）。
- **tau 稳定性**：Re=200 时 tau=0.5+3·u_lb·D/Re = 0.515，距 BGK 极限 0.5 仅 3%；
  MRT 碰撞更稳，但需盯 divergence 标志。
- **适用范围**：本 benchmark 验证 Re=10…200 亚临界球绕流阻力；高 Re（>300，尾流
  非定常）或可压缩效应需另设案例。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | 基准（CG 公式） | 实测 | 相对误差 | 是否 <5% |
|---|---|---|---|---|
{chr(10).join(f"| Cd (Re={c['re_eff']:.0f}) | {c['cd_ref_clift_gauvin']:.5f} | {c['cd_window']:.5f} | {c['err_pct_cg']:+.3f}% | {'✓' if row['within_5pct'] else '✗'} |" for c, row in zip(cases, decision["rows"]))}

**整体判定**：`{decision["verdict"]}`。要求覆盖 Re `10, 50, 100, 200`，各档误差 ≤{tol:g}% 且无发散。
"""
    out = results_path.parent / "REPORT.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f"report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
