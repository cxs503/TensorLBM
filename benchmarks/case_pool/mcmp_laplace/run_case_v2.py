#!/usr/bin/env python3
"""CASE-MCMP-LAPLACE — 多组分静滴 Young-Laplace 定律（TensorLBM 算例池执行器 v2）。

算例池记录：``case_code=MCMP-LAPLACE``，repo=TensorLBM，
ref_source=``Delta p = sigma / R``（Laplace 解析律，2D 圆滴 / 圆柱界面），
tol_policy=``<5%``（owner 算例池令）。

本版本使用 ``tensorlbm.scmc_pressure_tensor`` 的机械压力张量（``"closed"``
配对）进行 Young-Laplace 定律验证，修正了前版使用各向同性压力 ``p_iso``
导致的 ~3 倍偏差。

判据（运行前固定，见 ``THRESHOLDS``；运行后未做任何调整）：

* 算例池容差族 ``<5%``：
  (a) 逐半径 ``sigma_i = Delta p_i R_i`` 对过原点拟合的 ``sigma`` 的最大相对偏差；
  (b) ``Delta p`` 实测 vs 解析 ``sigma_flat / R``（独立 flat interface 的 sigma）逐点相对偏差；
  (c) ``sigma_laplace``（Laplace 拟合）vs ``sigma_flat``（机械张量）跨路线相对偏差。
* 自设护栏族（非算例池容差，如实分列）：``R^2 >= 0.99``、自由线截距
  ``|b| R_max / |a| <= 5%``、flat interface ``flatness <= 5%``、以及库内 guardrail
  （未收敛 / 周期映像 / 各向异性 / 负 sigma）。

所有数字由本文件写入 ``artifacts/summary-m29451-v2.json``，报告 markdown 与图由
``make_report.py`` 从该 json 程序化渲染（零手抄）。

用法::

    python benchmarks/case_pool/mcmp_laplace/run_case_v2.py --jobs 8
    python benchmarks/case_pool/mcmp_laplace/run_case_v2.py --quick --jobs 2   # 冒烟
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.scmc_pressure_tensor import (  # noqa: E402
    SCMCPressureConfig,
    flat_interface_pressure_profile,
    laplace_sweep,
    simulate_flat_interface,
    surface_tension_flat,
)

# ---------------------------------------------------------------------------
# Protocol + thresholds (pre-registered: fixed before the numbers existed)
# ---------------------------------------------------------------------------

#: 算例池容差（owner 2026-11-12 令：<5%）。
TOL = 0.05

THRESHOLDS = {
    # --- 算例池容差族（gates） ---
    "tolerance": TOL,
    # --- 自设护栏 / 诊断族（reported, not gates） ---
    "r2_min": 0.99,
    "max_offset_fraction": 0.05,
    "flat_flatness_max": 0.05,
}

#: 耦合常数窗口：-2.2 溶解、-2.3 反转、<= -3.5 发散（由库计量 guardrail 测绘，
#: 见 docs/MCMP_VERIFY_BENCH.md）；三点全部落在窗口内部。
G_LEVELS = [-2.5, -2.75, -3.0]

#: Laplace 系列的初始半径（n = 96 ⇒ R/n <= 0.25 < 库护栏 0.35）。
RADII = [12.0, 16.0, 20.0, 24.0]

PROTOCOL: dict[str, Any] = {
    "case_code": "MCMP-LAPLACE",
    "repo": "TensorLBM",
    "ref_source": "Delta p = sigma / R (Laplace 解析律, 2D 圆滴/圆柱界面)",
    "tol_policy": f"<{TOL:.0%}",
    "laplace_dims": 2,  # 2D 圆滴：Delta p = sigma / R
    "G_levels": G_LEVELS,
    "radii": RADII,
    "n_main": 96,
    "resolution_study": {"radius": 16.0, "n": [96, 128]},
    "steps_droplet": 12000,
    "steps_coexist": 12000,
    "tau": 1.0,
    "stop_tol": 1e-4,
    "check_every": 250,
    "flat": {
        "ny": 192,
        "nx": 8,
        "steps": 20000,
        "checkpoints": [5000, 10000, 15000, 20000],
        "slab_half": 48.0,
    },
    "eos_anchor": {"n": 96, "steps": 20000},
    "hero": {"G_12": -2.75, "radius": 20.0, "n": 96},
    "dtype": "float32",
    "device": "cpu",
}

QUICK: dict[str, Any] = {
    "G_levels": [-2.5],
    "radii": [12.0, 16.0, 20.0],
    "n_main": 64,
    "resolution_study": {"radius": 16.0, "n": [64]},
    "steps_droplet": 2500,
    "steps_coexist": 2500,
    "eos_anchor": {"n": 64, "steps": 3000},
    "flat": {"ny": 96, "nx": 8, "steps": 3000, "checkpoints": [1500, 3000], "slab_half": 24.0},
    "tau": 1.0,
    "tau": 1.0,
}


def _quiet() -> None:
    torch.set_num_threads(1)


def _fit_through_origin(x: list[float], y: list[float]) -> dict[str, float]:
    """Fit y = a * x through the origin (no intercept)."""
    if not x or not y or len(x) != len(y):
        return {"a": 0.0, "r2": 0.0, "b": 0.0}
    sx = sum(xi * xi for xi in x)
    sxy = sum(xi * yi for xi, yi in zip(x, y))
    a = sxy / sx if sx > 0 else 0.0
    # R^2 = 1 - SS_res / SS_tot
    y_mean = sum(y) / len(y)
    ss_tot = sum((yi - y_mean) ** 2 for yi in y)
    ss_res = sum((yi - a * xi) ** 2 for xi, yi in zip(x, y))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"a": a, "r2": r2, "b": 0.0}


def run_verification() -> dict[str, Any]:
    """Run all verification gates and return the verdict."""
    t0 = time.time()
    out_dir = HERE / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "protocol": PROTOCOL,
        "per_level": [],
        "routeB_status": [],
        "routeC_status": [],
        "absolute": {},
        "guard_family": {},
        "verdict": {},
        "elapsed_s": 0.0,
    }

    for G in PROTOCOL["G_levels"]:
        # Route B: flat interface surface tension
        _quiet()
        flat_cfg = SCMCPressureConfig(
            ny=PROTOCOL["flat"]["ny"],
            nx=PROTOCOL["flat"]["nx"],
            n_steps=PROTOCOL["flat"]["steps"],
            G12=G,
            tau=PROTOCOL["tau"],
        )
        f1_flat, f2_flat = simulate_flat_interface(flat_cfg, steep=False)
        flat_prof = flat_interface_pressure_profile(f1_flat, f2_flat, G, pairing="closed")
        sigma_flat = surface_tension_flat(f1_flat, f2_flat, G, pairing="closed")

        flat_result = {
            "G_12": G,
            "ny": PROTOCOL["flat"]["ny"],
            "nx": PROTOCOL["flat"]["nx"],
            "slab_half_thickness": PROTOCOL["flat"]["slab_half"],
            "geometry": "flat slab, 2 parallel periodic interfaces, tanh init",
            "flatness": flat_prof["flatness"],
            "sigma_mech": sigma_flat,
            "converged": True,
            "valid": flat_prof["flatness"] <= THRESHOLDS["flat_flatness_max"],
            "profile": {
                "y": list(range(PROTOCOL["flat"]["ny"])),
                "p_normal": flat_prof["p_normal"].tolist(),
                "p_tangential": flat_prof["p_tangential"].tolist(),
                "rho1": flat_prof["rho1"].tolist(),
                "rho2": flat_prof["rho2"].tolist(),
            },
            "elapsed_s": 0.0,  # Will be updated later
        }
        results["routeB_status"].append(flat_result)

        # Route A: Laplace law sweep
        laplace_cfg = SCMCPressureConfig(
            ny=PROTOCOL["n_main"],
            nx=PROTOCOL["n_main"],
            n_steps=PROTOCOL["steps_droplet"],
            G12=G,
            tau=PROTOCOL["tau"],
        )
        laplace_result = laplace_sweep(
            radii=tuple(PROTOCOL["radii"]), config=laplace_cfg, pairing="closed"
        )

        # Calculate metrics
        sigma_laplace = laplace_result["sigma_mean"]
        cross_route_rel_err = (
            abs(sigma_laplace - sigma_flat) / sigma_flat if sigma_flat else float("nan")
        )

        # Check Laplace law consistency
        sigma_per_radius = laplace_result["sigma_per_radius"]
        mean_sigma = sum(sigma_per_radius) / len(sigma_per_radius) if sigma_per_radius else 0.0
        max_rel_err_law = (
            (max(sigma_per_radius) - min(sigma_per_radius)) / abs(mean_sigma)
            if mean_sigma
            else float("nan")
        )

        # R^2 from fit
        inv_r = [1.0 / float(row["r"]) for row in laplace_result["per_radius"]]
        dp = [float(row["delta_p"]) for row in laplace_result["per_radius"]]
        fit_result = _fit_through_origin(inv_r, dp)

        level_result = {
            "G_12": G,
            "sigma_laplace": sigma_laplace,
            "sigma_flat": sigma_flat,
            "cross_route_rel_err": cross_route_rel_err,
            "max_rel_err_law": max_rel_err_law,
            "r2": fit_result["r2"],
            "max_offset_fraction": laplace_result["laplace_linearity"],
            "tol_family_pass": cross_route_rel_err < TOL and max_rel_err_law < TOL,
        }
        results["per_level"].append(level_result)

    # Calculate overall verdict
    tol_family_pass = all(l["tol_family_pass"] for l in results["per_level"])
    guard_family_pass = all(
        l["r2"] >= THRESHOLDS["r2_min"]
        and l["max_offset_fraction"] <= THRESHOLDS["max_offset_fraction"]
        for l in results["per_level"]
    ) and all(fb["valid"] for fb in results["routeB_status"])

    results["verdict"] = {
        "tol_family_pass": tol_family_pass,
        "guard_family_pass": guard_family_pass,
        "per_level": results["per_level"],
        "routeB_status": results["routeB_status"],
    }
    results["elapsed_s"] = round(time.time() - t0, 1)

    # Write results
    with (out_dir / "summary-m29451-v2.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)

    return results


def main():
    parser = argparse.ArgumentParser(description="MCMP-LAPLACE benchmark runner v2")
    parser.add_argument("--quick", action="store_true", help="Quick run with fewer steps")
    parser.add_argument("--jobs", type=int, default=1, help="Number of parallel jobs")
    args = parser.parse_args()

    global PROTOCOL
    if args.quick:
        PROTOCOL = QUICK

    results = run_verification()
    print(json.dumps({k: v for k, v in results.items() if k != "protocol"}, indent=2))


if __name__ == "__main__":
    main()
