#!/usr/bin/env python3
"""X331: boundary-condition sensitivity measurement (Q4 follow-up).

Runs the production SUBOFF soft-geometry chain with four different boundary
condition variants at L=20/Re=1000 in the container (micro-case, 200 steps).

Arm definitions:
  A1 (baseline): equilibrium inlet + copy outlet + free-slip walls
  A2 (zero-gradient outlet): equilibrium inlet + convective outlet + free-slip walls
  A3 (freestream sides): equilibrium inlet + copy outlet + freestream walls
  A4 (mixed): equilibrium inlet + convective outlet + freestream walls

Usage:
    python tools/suboff_accuracy/x331_boundary_condition_sensitivity.py [--L L] [--steps N] [--dtype fp64|fp32]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    obstacle_force,
    rollout,
)
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    initial_field,
)


def _to_json(obj):
    """Convert torch tensors and other non-serializable types to JSON-safe types."""
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return float(obj.item())
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _to_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_to_json(v) for v in obj]
    elif isinstance(obj, (bool, int, float, str, type(None))):
        return obj
    return str(obj)


def compute_stationarity(probes, solid, cfg, geom) -> dict:
    """Compute stationarity diagnostics from probe force history."""
    if len(probes) < 4:
        return {"stationary": False, "n_blocks": 0, "ci95_pct": None,
                "split_pct": None, "trend_pct": None}

    # Compute per-probe C_T from x-component of force
    n = len(probes)
    cd_vals = []
    for p in probes:
        fx_vec = obstacle_force(p, solid)
        fx_scalar = fx_vec[0]  # x-component
        cd = float(cfg.drag_coefficient(fx_scalar, r_over_l=geom.params.r_over_l))
        cd_vals.append(cd)

    cd_arr = torch.tensor(cd_vals, dtype=torch.float64)
    mean_cd = float(cd_arr.mean())

    if abs(mean_cd) < 1e-15:
        return {"stationary": False, "n_blocks": 0, "ci95_pct": None,
                "split_pct": None, "trend_pct": None}

    # Split test: first half vs second half
    mid = n // 2
    if mid < 2:
        return {"stationary": False, "n_blocks": 0, "ci95_pct": None,
                "split_pct": None, "trend_pct": None}

    first_half = float(cd_arr[:mid].mean())
    second_half = float(cd_arr[mid:].mean())
    split_pct = abs(second_half - first_half) / abs(first_half) * 100.0

    # Trend test: linear fit slope * window_length
    x = torch.arange(n, dtype=torch.float64)
    x_mean = float(x.mean())
    y_mean = float(cd_arr.mean())
    slope = float(((x - x_mean) * (cd_arr - y_mean)).sum() / ((x - x_mean) ** 2).sum())
    trend_pct = abs(slope * n) / abs(first_half) * 100.0

    # CI95: block averaging with 2-FTT blocks
    ftt = cfg.L / cfg.u_in
    block_size = max(2, int(2 * ftt))
    n_blocks = n // block_size
    if n_blocks >= 8:
        block_means = []
        for i in range(n_blocks):
            start = i * block_size
            end = start + block_size
            block_means.append(float(cd_arr[start:end].mean()))
        block_arr = torch.tensor(block_means, dtype=torch.float64)
        ci95 = 1.96 * float(block_arr.std(unbiased=True)) / (abs(mean_cd) if mean_cd != 0 else 1e-30) * 100.0
    else:
        ci95 = None

    stationary = (split_pct <= 2.0) and (trend_pct <= 1.0)

    return {
        "split_pct": round(split_pct, 4),
        "trend_pct": round(trend_pct, 4),
        "n_blocks": n_blocks,
        "ci95_pct": round(ci95, 4) if ci95 is not None else None,
        "stationary": stationary,
        "mean_cd": round(mean_cd, 8),
    }


def run_arm(L, steps, inlet, outlet, walls, dtype=torch.float64):
    """Run one arm of the boundary-condition sensitivity study."""
    cfg = SuboffAdConfig(
        L=L, n_steps=steps, re=1000.0, u_in=0.06, device="cpu", dtype="float64",
        solver="eager", checkpoint=False, init="rest",
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, epsilon=cfg.epsilon, device="cpu", dtype=dtype)
    w = geom.fluid_weight(cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=dtype, device="cpu")
    f0 = initial_field(w, cfg)

    t0 = time.perf_counter()
    result = rollout(
        f0, steps, cfg.tau, None,
        inlet=inlet, outlet=outlet, walls=walls,
        checkpoint=False, return_probes=True, probe_start=0,
    )
    t_wall = time.perf_counter() - t0

    f, probes = result
    solid = 1.0 - w

    # Compute C_T from probe forces
    cd_vals = []
    for p in probes:
        fx_vec = obstacle_force(p, solid)
        fx_scalar = fx_vec[0]  # x-component
        cd = float(cfg.drag_coefficient(fx_scalar, r_over_l=geom.params.r_over_l))
        cd_vals.append(cd)

    cd_arr = torch.tensor(cd_vals, dtype=torch.float64)
    mean_cd = float(cd_arr.mean())

    # Stationarity diagnostics
    stationarity = compute_stationarity(probes, solid, cfg, geom)

    return {
        "L": float(L),
        "steps": int(steps),
        "dtype": "float64",
        "grid": [int(cfg.grid.nx), int(cfg.grid.ny), int(cfg.grid.nz)],
        "tau": float(cfg.tau),
        "t_wall_s": round(t_wall, 4),
        "mean_cd": round(mean_cd, 8),
        "cd_std": round(float(cd_arr.std()), 8),
        "cd_min": round(float(cd_arr.min()), 8),
        "cd_max": round(float(cd_arr.max()), 8),
        "n_probes": len(probes),
        "stationarity": stationarity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", type=float, default=20.0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--dtype", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--output", default="docs/suboff_accuracy/X331_boundary_condition_sensitivity.json")
    args = parser.parse_args()

    dtype = torch.float64 if args.dtype == "fp64" else torch.float32

    # Define the four boundary condition arms
    arms = {
        "A1_baseline": {
            "inlet": InletSpec(ux=0.06, rho0=1.0, method="equilibrium"),
            "outlet": OutletSpec(method="copy"),
            "walls": WallSpec(method="free-slip"),
            "description": "equilibrium inlet + copy outlet + free-slip walls",
        },
        "A2_zero_grad_outlet": {
            "inlet": InletSpec(ux=0.06, rho0=1.0, method="equilibrium"),
            "outlet": OutletSpec(method="convective", u_conv=0.06),
            "walls": WallSpec(method="free-slip"),
            "description": "equilibrium inlet + convective outlet + free-slip walls",
        },
        "A3_freestream_sides": {
            "inlet": InletSpec(ux=0.06, rho0=1.0, method="equilibrium"),
            "outlet": OutletSpec(method="copy"),
            "walls": WallSpec(method="freestream", ux=0.06),
            "description": "equilibrium inlet + copy outlet + freestream walls",
        },
        "A4_mixed": {
            "inlet": InletSpec(ux=0.06, rho0=1.0, method="equilibrium"),
            "outlet": OutletSpec(method="convective", u_conv=0.06),
            "walls": WallSpec(method="freestream", ux=0.06),
            "description": "equilibrium inlet + convective outlet + freestream walls",
        },
    }

    results = {}
    for arm_name, arm_cfg in arms.items():
        print(f"Running {arm_name}: {arm_cfg['description']}")
        result = run_arm(
            L=args.L,
            steps=args.steps,
            inlet=arm_cfg["inlet"],
            outlet=arm_cfg["outlet"],
            walls=arm_cfg["walls"],
            dtype=dtype,
        )
        result["description"] = arm_cfg["description"]
        results[arm_name] = result
        print(f"  mean_cd={result['mean_cd']:.8f}, stationary={result['stationarity']['stationary']}")

    # Compute relative sensitivities vs A1 baseline
    a1_cd = results["A1_baseline"]["mean_cd"]
    sensitivities = {}
    for arm_name, result in results.items():
        if arm_name == "A1_baseline":
            sensitivities[arm_name] = 0.0
        else:
            rel_sens = (result["mean_cd"] - a1_cd) / abs(a1_cd) * 100.0
            sensitivities[arm_name] = round(rel_sens, 6)

    output = {
        "lane": "X331",
        "kind": "hypothesis",
        "target": None,
        "hypothesis": "边界条件变体对 L=20/Re=1000 的 C_T 影响 < 2%",
        "L": args.L,
        "steps": args.steps,
        "dtype": args.dtype,
        "arms": results,
        "sensitivities_vs_A1_pct": sensitivities,
        "max_sensitivity_pct": max(abs(v) for v in sensitivities.values()),
        "all_stationary": all(r["stationarity"]["stationary"] for r in results.values()),
        "prereg": "prereg/X331.json",
        "date": "2027-01-01T08:00:00Z",
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(_to_json(output), f, indent=2, ensure_ascii=False)
    print(f"\nResults written to {out_path}")
    print(f"Max sensitivity vs A1: {output['max_sensitivity_pct']:.4f}%")
    print(f"All stationary: {output['all_stationary']}")


if __name__ == "__main__":
    main()
