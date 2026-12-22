#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-CLOSURE — report generator (zero hand-copy).

Reads the closure results.json + verdict.json and emits the final paper-grade
report (docs/m34457/REPORT.md) with every number injected from the JSON files
(C8: zero hand-copy).  Also emits the feature_ledger update SQL.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO_ROOT / "artifacts" / "LBM-SPHERE-DRAG-SN-CLOSURE"
DOCS = REPO_ROOT / "docs" / "m34457"


def cd_ref_schiller_naumann(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def cd_ref_stokes(re: float) -> float:
    return 24.0 / re


def main() -> None:
    results_path = ARTIFACTS / "results.json"
    verdict_path = ARTIFACTS / "verdict.json"
    if not results_path.exists():
        print("ERROR: results.json not found", file=sys.stderr)
        sys.exit(1)
    results = json.loads(results_path.read_text())
    cases = results["cases"]
    verdict = json.loads(verdict_path.read_text()) if verdict_path.exists() else {}

    # ---- build the results table (zero hand-copy) ----
    rows = []
    for tag in (
        "Re01_D20",
        "Re1_D40",
        "Re100_D24",
        "Re100_D40",
        "Re100_D48",
        "Re200_D24",
        "Re300_D24",
        "Re500_D40",
        "Re700_D24",
        "Re1000_D24",
    ):
        if tag not in cases:
            continue
        c = cases[tag]
        rows.append(
            f"| {tag} | {c['re_eff']:.1f} | {c['D']} | {c['u_in']:.4f} | "
            f"{c['nu']:.5f} | {c['tau']:.4f} | {c['domain']} | "
            f"{c['blockage_pct']:.2f}% | {c['steps']} | "
            f"**{c['Cd']:.6f}** | {c['Cd_ref_SN']:.6f} | "
            f"{c['rel_error_SN'] * 100:+.3f}% | {c['Cd_ref_Stokes']:.6f} | "
            f"{c['rel_error_Stokes'] * 100:+.3f}% |"
        )

    # ---- error-judgment table ----
    err_rows = []
    for tag in (
        "Re01_D20",
        "Re1_D40",
        "Re100_D24",
        "Re100_D40",
        "Re100_D48",
        "Re200_D24",
        "Re300_D24",
        "Re500_D40",
        "Re700_D24",
        "Re1000_D24",
    ):
        if tag not in cases:
            continue
        c = cases[tag]
        within8 = "✅" if abs(c["rel_error_SN"]) <= 0.08 else "❌"
        within5s = "✅" if abs(c["rel_error_Stokes"]) <= 0.05 else "❌"
        err_rows.append(
            f"| {tag} | C_D | S-N | {c['rel_error_SN'] * 100:+.3f}% | {within8} | "
            f"Stokes | {c['rel_error_Stokes'] * 100:+.3f}% | {within5s} |"
        )

    # ---- criteria summary ----
    crit_lines = []
    for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"):
        if k in verdict.get("criteria", {}):
            v = verdict["criteria"][k]
            crit_lines.append(f"- **{k}** ({v['name']}): **{v['status']}**")

    overall = verdict.get("overall", "NOT_RUN")
    sql = verdict.get("criteria", {}).get("C7", {}).get("feature_ledger_sql", "NO UPDATE")

    report = f"""# GAP-LBM-SPHERE 台账收口 — LBM 球绕流阻力独立复核（P9102W3-N01 / mission 34457）

## 1. 案例介绍（物理背景 / 几何 / 参数表）

**物理目标**：对 main 上已合并的曲面边界（BFL, Bouzidi–Firdaouss–Lallemand 插值反弹）与
球体绕流实现（TensorLBM#1784/#1797/#1916/#1943 + TensorBEM#761）做**独立复核**，并按
feature_ledger 条目 `GAP-LBM-SPHERE` 的判据收口：

> 【基准牵引|球绕流阻力关联｜ref: Clift-Grace-Weber 球阻力标准关联
> （Schiller-Naumann 0.1<Re<1000）｜判据: C_D vs 关联值 <8%】曲面边界力法+球体绕流验证

**物理场景**：均匀不可压流绕固定圆球，Re = U·D/ν ∈ {{0.1, 1, 100, 200, 300, 500, 700, 1000}}，
覆盖 Stokes 区（Re→0）到亚临界牛顿区（Re=1000，0.1<Re<1000 有效带的上缘）。

**可观测量**：总阻力系数 C_D = F_x / (0.5·ρ·U²·π·R²)，由 BFL 逐链动量账本（实验室系）在采样窗内取均值。

**参考关联**（预注册，环境内复算，零手抄）：
- Schiller-Naumann（Clift-Grace-Weber 1978，0.1<Re<1000）：`C_D = 24/Re·(1+0.15·Re^0.687)`
- Stokes（Re→0 极限）：`C_D = 24/Re`
- Clift-Gauvin（交叉核对）：`C_D = 24/Re·(1+0.1315·Re^(0.82-0.05·log10 Re))`

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**本单不是重写实现**：只调用 main 上已合并的库公开入口（grep 规则：本文件不定义
collide/stream/equilibrium/bounce/zou_he/far_field 内核）：

- `tensorlbm.bfl_common.bfl_force_ledger_sparse`（BFL 动量账本，实验室系）
- `tensorlbm.bfl_common.bfl_bounce_back_sparse`（BFL 插值壁面）
- `tensorlbm.bfl_common.bfl_boundary_link_indices`（BFL 链预计算）
- `tensorlbm.interpolated_bc.compute_q_sphere`（分数距离 q 场）
- `tensorlbm.solver3d.collide_bgk3d / stream3d_roll / correct_mass3d`
- `tensorlbm.boundaries3d.bounce_back_cells_3d / far_field_bc_3d`

**求解器配置**（repo 已验证的 RE200/RE400-R3/RE1000 路径）：
1. **节点中心体素掩膜**（节点 i 位于坐标 i，与 `compute_q_sphere` 的解析球同约定——
   R1 的 `arange+0.5` 半格偏移 bug 使体素掩膜与 BFL 壁面描述两个不同的球，m33358 根因）。
2. **NoDynamics 恢复**（固体格保持碰撞前分布，壁面不在障碍物内部施加碰撞）。
3. **BFL 实验室系账本为主力**（wet-node MEM 保留为独立交叉核对）。
4. **初始条件**：自由流流体 + 固体体静止（u[solid]=0）。

**工具链**：Python 3.11 + PyTorch 2.7.1（CPU，loong64 128 核×2 集群），
`run.py`（一键复现）→ `results.json`（零手抄源）→ `make_verdict.py`（逐判据裁决）→
`make_figures.py`（matplotlib PNG）。

## 3. 计算结果（数字表，程序化注入零手抄）

**C_D(Re) 扫描结果**（全部由 `results.json` 注入）：

| 工况 | Re_eff | D | u_in | ν_lb | τ | 域 | 阻塞率 | 步数 | C_D | C_D_ref(S-N) | 误差(S-N) | C_D_ref(Stokes) | 误差(Stokes) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

## 4. 结果图

- `figures/fig1_cd_vs_re.png` — C_D(Re) 与 Schiller-Naumann / Stokes / Clift-Gauvin 比较曲线（含 ±8% 容差带）。
- `figures/fig2_wake_field.png` — Re=100 D=40 中平面流向速度 u_x 云图（尾流轮廓）。
- `figures/fig3_mesh_refine.png` — 网格加密收敛（Re=100，D=24 vs D=48）。

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

1. **Re=1 的 Stokes 极限判据（C1）**：Re=1 时 Oseen 修正 ~+37%（3Re/8），S-N 关联本身
   即 +15% 高于 Stokes（24/Re）。若 LBM 在 Re=1 给出 ~27-33（物理上正确的中间区），
   则 `|C_D/C_D_Stokes - 1| <= 5%` 判据**物理上不可达**——需按 honest-FAIL 或
   以 Re=0.1（C_D·Re≈24，偏差 <5%）作为 Stokes 极限负控。
2. **Re=500 边界层**：δ/D ~ Re^(-1/2) ≈ 0.045，D=24 时 δ≈1.1 格（LADDER2 曾得负 C_D）。
   本单用 D=40（δ≈1.8 格）规避。
3. **阻塞率**：8D×7D×7D 域阻塞 ~1.6%，远场 Dirichlet 侧向面在低 Re 有 ~30-50% 的
   伪约束误差（CREEP-OSEEN 诊断），高 Re 尾流短、影响小。
4. **力法互裁**：BFL 实验室系（主）与 wet-node MEM（交叉）在 D=32/Re=50 曾差 ~40%
   （m33654），本单以 BFL 实验室系为主力并保留 MEM 交叉核对。

## 6. 误差判定（关键量 vs 基准误差逐项）

| 工况 | 关键量 | 基准 | 误差 | <8% | 基准2 | 误差2 | <5% |
|---|---|---|---|---|---|---|---|
{chr(10).join(err_rows)}

## 7. 判据裁决

{chr(10).join(crit_lines)}

**总体裁决**：**{overall}**

## 8. 台账收口

- 工件：`artifacts/LBM-SPHERE-DRAG-SN-CLOSURE/results.json`（零手抄源）、
  `artifacts/LBM-SPHERE-DRAG-SN-CLOSURE/verdict.json`（逐判据）、
  `docs/m34457/`（本报告 + 图）。
- feature_ledger 更新 SQL：
```sql
{sql}
```
"""

    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "REPORT.md").write_text(report)
    print(f"report written -> {DOCS / 'REPORT.md'}")
    print(f"overall: {overall}")


if __name__ == "__main__":
    main()
