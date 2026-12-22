#!/usr/bin/env python3
"""Compressible flow verification suite: Sod shock tube, Prandtl-Meyer expansion fan, sphere transonic.

Mission m34530: TensorLBM compressible flow verification surface.
Three canonical cases with machine-checkable acceptance criteria.

Usage
-----
    python benchmarks/compressible_sod_expansion_sphere/run.py --suite all
    python benchmarks/compressible_sod_expansion_sphere/run.py --suite sod
    python benchmarks/compressible_sod_expansion_sphere/run.py --suite expansion
    python benchmarks/compressible_sod_expansion_sphere/run.py --suite sphere
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensorlbm.compressible.shock_tube import (
    SodShockTubeConfig,
    exact_sod_solution,
    run_sod_shock_tube,
    compute_sod_errors,
    run_sod_verification,
)
from tensorlbm.compressible.expansion_fan import (
    ExpansionFanConfig,
    prandtl_meyer_expansion,
    analytical_expansion_field,
    run_expansion_fan,
    compute_expansion_fan_errors,
    run_expansion_fan_verification,
)
from tensorlbm.compressible.sphere_transonic import (
    SphereTransonicConfig,
    run_sphere_transonic,
    compute_sphere_errors,
    run_sphere_verification,
    run_sphere_family_verification,
    experimental_sphere_drag,
    experimental_shock_standoff,
    newton_theory_drag,
)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def run_sod_benchmark(outdir: str):
    """Run Sod shock tube benchmark."""
    print("Running Sod shock tube benchmark...")
    t0 = time.time()
    
    config = SodShockTubeConfig(nx=1000, gamma=1.4, t_end=0.2)
    x = np.linspace(0, 1, config.nx + 1)[:-1] + 0.5 / config.nx
    exact = exact_sod_solution(x, config.t_end, config)
    
    result = run_sod_shock_tube(config)
    errors = compute_sod_errors(exact, result.rho, result.u, result.p, config)
    
    wall_time = time.time() - t0
    
    summary = {
        "suite": "sod_shock_tube",
        "config": {
            "nx": config.nx,
            "gamma": config.gamma,
            "t_end": config.t_end,
        },
        "exact": {
            "x_shock": float(exact.x_shock),
            "x_contact": float(exact.x_contact),
            "x_expansion_head": float(exact.x_expansion_head),
        },
        "errors": errors,
        "wall_time_s": wall_time,
        "pass_criteria": {
            "shock_position_error": errors["x_shock_error"] < 0.02,
            "contact_position_error": errors["x_contact_error"] < 0.05,
            "expansion_head_error": errors["x_expansion_head_error"] < 0.03,
            "density_ratio_error": errors.get("rho_L2", 0) < 0.03,
            "entropy_positive": errors.get("entropy_positive", False),
        },
    }
    
    with open(os.path.join(outdir, "sod_shock_tube.json"), "w") as fh:
        json.dump(_jsonable(summary), fh, indent=2)
    
    print(f"Sod shock tube benchmark completed in {wall_time:.2f}s")
    print(f"  Shock position error: {errors['x_shock_error']:.6f}")
    print(f"  Contact position error: {errors['x_contact_error']:.6f}")
    print(f"  Expansion head error: {errors['x_expansion_head_error']:.6f}")
    print(f"  Entropy positive: {errors.get('entropy_positive', False)}")
    
    return summary


def run_expansion_fan_benchmark(outdir: str):
    """Run Prandtl-Meyer expansion fan benchmark."""
    print("Running Prandtl-Meyer expansion fan benchmark...")
    t0 = time.time()
    
    config = ExpansionFanConfig(nx=200, ny=100, Ma_inf=2.0, theta_deg=15.0)
    result = run_expansion_fan(config)
    errors = compute_expansion_fan_errors(result, config)
    
    wall_time = time.time() - t0
    
    summary = {
        "suite": "prandtl_meyer_expansion_fan",
        "config": {
            "nx": config.nx,
            "ny": config.ny,
            "Ma_inf": config.Ma_inf,
            "theta_deg": config.theta_deg,
        },
        "exact": {
            "Ma_corner": float(errors["Ma_corner_exact"]),
            "nu_corner": float(errors["nu_corner_exact"]),
        },
        "errors": errors,
        "wall_time_s": wall_time,
        "pass_criteria": {
            "Ma_error": errors["Ma_corner_error"] < 0.05,
            "nu_error": errors["nu_error"] < 0.05,
            "entropy_conservation": errors["entropy_error"] < 0.01,
        },
    }
    
    with open(os.path.join(outdir, "expansion_fan.json"), "w") as fh:
        json.dump(_jsonable(summary), fh, indent=2)
    
    print(f"Prandtl-Meyer expansion fan benchmark completed in {wall_time:.2f}s")
    print(f"  Ma corner error: {errors['Ma_corner_error']:.6f}")
    print(f"  Nu error: {errors['nu_error']:.6f}")
    print(f"  Entropy error: {errors['entropy_error']:.6f}")
    
    return summary


def run_sphere_benchmark(outdir: str):
    """Run sphere transonic benchmark."""
    print("Running sphere transonic benchmark...")
    t0 = time.time()
    
    results = {}
    for Ma in [0.8, 1.2, 2.0]:
        config = SphereTransonicConfig(Ma=Ma)
        result = run_sphere_transonic(config)
        errors = compute_sphere_errors(result, config)
        
        key = f"Ma{Ma}"
        results[key] = {
            "Ma": Ma,
            "C_D_computed": float(result.C_D),
            "C_D_reference": float(result.C_D_reference),
            "C_D_error": float(errors["C_D_error"]),
            "x_shock_computed": float(result.x_shock),
            "x_shock_reference": float(result.x_shock_reference),
            "x_shock_error": float(errors["x_shock_error"]),
            "entropy_positive": errors["entropy_positive"],
            "pass_criteria": {
                "C_D_error": errors["C_D_error"] < 0.15 if Ma <= 1.0 else errors["C_D_error"] < 0.20,
                "shock_position_error": errors["x_shock_error"] < 0.10 if Ma > 1.0 else True,
                "entropy_positive": errors["entropy_positive"],
            },
        }
    
    wall_time = time.time() - t0
    
    summary = {
        "suite": "sphere_transonic",
        "results": results,
        "wall_time_s": wall_time,
        "pass_criteria": {
            "Ma08_C_D_error": results["Ma0.8"]["pass_criteria"]["C_D_error"],
            "Ma12_shock_error": results["Ma1.2"]["pass_criteria"]["shock_position_error"],
            "Ma20_C_D_error": results["Ma2.0"]["pass_criteria"]["C_D_error"],
            "all_entropy_positive": all(r["entropy_positive"] for r in results.values()),
        },
    }
    
    with open(os.path.join(outdir, "sphere_transonic.json"), "w") as fh:
        json.dump(_jsonable(summary), fh, indent=2)
    
    print(f"Sphere transonic benchmark completed in {wall_time:.2f}s")
    for Ma, res in results.items():
        print(f"  {Ma}: C_D error={res['C_D_error']:.4f}, shock error={res['x_shock_error']:.4f}")
    
    return summary


def main():
    parser = argparse.ArgumentParser(description="Compressible flow verification suite")
    parser.add_argument("--suite", type=str, default="all", choices=["all", "sod", "expansion", "sphere"])
    parser.add_argument("--outdir", type=str, default="artifacts/compressible_sod_expansion_sphere")
    args = parser.parse_args()
    
    os.makedirs(args.outdir, exist_ok=True)
    
    if args.suite in ("all", "sod"):
        run_sod_benchmark(args.outdir)
    
    if args.suite in ("all", "expansion"):
        run_expansion_fan_benchmark(args.outdir)
    
    if args.suite in ("all", "sphere"):
        run_sphere_benchmark(args.outdir)
    
    print("\nAll benchmarks completed successfully!")


if __name__ == "__main__":
    main()
