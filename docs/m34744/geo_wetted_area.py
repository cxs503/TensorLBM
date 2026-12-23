#!/usr/bin/env python3
"""m34744 — 几何湿面积 A(Δx) 网格族分析（H1/H3 判别器，本地可复现）。

对 SUBOFF AFF-3（with_sail）在网格族 L ∈ {96,112,128,160,192} 上：
  1. 体素化（阶梯）湿面积 A(Δx) = _voxel_wetted_area(mask, dx=1)
  2. 解析裸艇湿面积 A_bare(L) = suboff_analytic_wetted_area(L)
  3. Richardson 外推 A_ext（最细两档，p=1 阶梯一阶）
  4. 线性度：|A(Δx)-A_ext|/A_ext vs Δx=1/L（H3 P3a / C4）
  5. 单调性：A(Δx) 随 L 增大是否单调下降（H1 P1a）
  6. 力收敛：F(Δx)=Cd_mix50(Δx)·½U²·A(Δx)（H1 P1b，用归档 Cd）

输出：docs/m34744/geo_results.json（零手抄源）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tensorlbm.suboff_cad import (  # noqa: E402
    SuboffHullType,
    build_suboff_mask,
    suboff_analytic_wetted_area,
)
from src.tensorlbm.suboff_resistance import _voxel_wetted_area  # noqa: E402

# 归档 mix50 口径 Cd（result.json::formal_mix50_verdict_FAIL.tiers）
ARCHIVED_CD_MIX50 = {
    96: 0.042648661292759835,
    112: 0.04448487172275888,
    128: 0.045862176545034064,
}
# 归档 standard 口径 Cd（result.json::e2_standard_verdict_PASS.tiers）
ARCHIVED_CD_STD = {
    96: 0.0385703619256417,
    112: 0.04076867077371583,
    128: 0.04239577341027158,
}
CF_REF = 0.041995047327036086  # Blasius 1.328/sqrt(1000)
U_LB = 0.05  # 格点速度（result.json::configuration）
GRID_FAMILY = [96, 112, 128, 160, 192]


def domain_for_L(L: int) -> tuple[int, int, int]:
    """归档阶梯域公式：nx=6L, ny=nz=round(2.117·L)（L96/112/128 与归档一致）。"""
    nx = 6 * L
    ny = int(round(2.117 * L))
    return nx, ny, ny


def tight_domain_for_L(L: int) -> tuple[int, int, int]:
    """紧凑域（仅含艇体+帆，A(Δx) 与全域相同，用于加速）。"""
    nx = int(round(1.6 * L))
    ny = int(round(1.2 * L))
    return nx, ny, ny


def compute_A(L: int, tight: bool = False) -> dict:
    nx, ny, nz = tight_domain_for_L(L) if tight else domain_for_L(L)
    t0 = time.time()
    mask, stats = build_suboff_mask(
        hull_type=SuboffHullType.WITH_SAIL,
        nx=nx, ny=ny, nz=nz,
        length=float(L),
        device="cpu",
    )
    dt = time.time() - t0
    A = _voxel_wetted_area(mask, dx=1.0)
    A_bare = suboff_analytic_wetted_area(float(L))
    return {
        "L": L,
        "domain": [nx, ny, nz],
        "A_stair": A,
        "A_bare_analytic": A_bare,
        "solid_cells": stats["solid_cells"],
        "appendage_solid_cells": stats["appendage_solid_cells"],
        "build_seconds": round(dt, 3),
    }


def richardson_A_ext(A_fine: float, A_coarse: float, r: float, p: float = 1.0) -> float:
    """A_ext = A_fine + (A_fine - A_coarse)/(r^p - 1)，r = L_fine/L_coarse。"""
    return A_fine + (A_fine - A_coarse) / (r ** p - 1.0)


def main() -> None:
    tight = "--tight" in sys.argv
    out = Path(__file__).resolve().parent / "geo_results.json"
    rows = []
    for L in GRID_FAMILY:
        rows.append(compute_A(L, tight=tight))
        print(f"L={L:4d}  A_stair={rows[-1]['A_stair']:.4f}  "
              f"A_bare={rows[-1]['A_bare_analytic']:.4f}  "
              f"({rows[-1]['build_seconds']}s)", flush=True)

    # --- 单调性（H1 P1a）---
    A_seq = [r["A_stair"] for r in rows]
    mono_decreasing = all(A_seq[i] > A_seq[i + 1] for i in range(len(A_seq) - 1))

    # --- Richardson 外推 + 线性度（H3 P3a / C4）---
    # 用最细两档 (L192, L160) 外推；r = 192/160 = 1.2
    Af = rows[-1]["A_stair"]
    Ac = rows[-2]["A_stair"]
    r = rows[-1]["L"] / rows[-2]["L"]
    A_ext = richardson_A_ext(Af, Ac, r, p=1.0)
    # 外推不确定度：用 (L160,L128) 外推对比
    A_ext_alt = richardson_A_ext(rows[-2]["A_stair"], rows[-3]["A_stair"],
                                 rows[-2]["L"] / rows[-3]["L"], p=1.0)
    ext_uncertainty_pct = abs(A_ext - A_ext_alt) / A_ext * 100.0

    linearity = []
    for row in rows:
        dx = 1.0 / row["L"]
        rel = abs(row["A_stair"] - A_ext) / A_ext
        linearity.append({"L": row["L"], "dx": dx, "rel_dev": rel})
    # 线性度：rel_dev vs dx 的相关系数（应 ≈ -1 或 +1，|r|>0.99）
    dxs = np.array([x["dx"] for x in linearity])
    rels = np.array([x["rel_dev"] for x in linearity])
    corr = float(np.corrcoef(dxs, rels)[0, 1]) if len(dxs) > 2 else float("nan")

    # --- 力收敛（H1 P1b，用归档 mix50 Cd）---
    force = []
    for row in rows:
        L = row["L"]
        if L in ARCHIVED_CD_MIX50:
            Cd = ARCHIVED_CD_MIX50[L]
            F = Cd * 0.5 * U_LB ** 2 * row["A_stair"]
            force.append({"L": L, "Cd_mix50": Cd, "A_stair": row["A_stair"],
                          "F": F, "err_pct": (Cd / CF_REF - 1.0) * 100.0})
    F_vals = [f["F"] for f in force]
    F_spread_pct = (max(F_vals) - min(F_vals)) / (sum(F_vals) / len(F_vals)) * 100.0 if F_vals else float("nan")

    # --- 用 A_ext 归一化后的 Cd 误差（H3 P3b）---
    aext_norm = []
    for f in force:
        Cd_aext = f["Cd_mix50"] * f["A_stair"] / A_ext
        aext_norm.append({"L": f["L"], "Cd_Aext": Cd_aext,
                          "err_pct": (Cd_aext / CF_REF - 1.0) * 100.0})

    result = {
        "case": "suboff_sail_resistance_m34744_geo",
        "tight_domain": tight,
        "grid_family": GRID_FAMILY,
        "rows": rows,
        "H1_P1a_mono_decreasing": bool(mono_decreasing),
        "A_seq": A_seq,
        "richardson": {
            "A_ext": A_ext,
            "A_ext_alt": A_ext_alt,
            "r_fine_coarse": r,
            "p": 1.0,
            "uncertainty_pct": ext_uncertainty_pct,
            "C4_uncertainty_le_1pct": bool(ext_uncertainty_pct <= 1.0),
        },
        "H3_P3a_linearity": {
            "points": linearity,
            "corr_dx_reldev": corr,
            "C4_linear_abs_corr_gt_0.99": bool(abs(corr) > 0.99),
        },
        "H1_P1b_force_convergence": {
            "force_rows": force,
            "F_spread_pct": F_spread_pct,
        },
        "H3_P3b_Aext_normalization": aext_norm,
        "cf_ref": CF_REF,
        "u_lb": U_LB,
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nwrote {out}")
    print(f"H1 P1a mono_decreasing = {mono_decreasing}")
    print(f"H3 P3a corr(dx,rel_dev) = {corr:.5f}  (|r|>0.99 => linear)")
    print(f"C4 A_ext uncertainty = {ext_uncertainty_pct:.4f}%  (<=1% => {ext_uncertainty_pct<=1.0})")
    print(f"H1 P1b F spread = {F_spread_pct:.4f}%")
    print("A_ext-normalized Cd err:", {x['L']: round(x['err_pct'],3) for x in aext_norm})


if __name__ == "__main__":
    main()
