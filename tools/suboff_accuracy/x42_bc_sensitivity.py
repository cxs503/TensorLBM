"""Q4: Boundary condition variant sensitivity for SUBOFF drag.

Four-arm factorial at L=20/Re=1000/u_in=0.06:
  A: inlet=equilibrium, outlet=copy
  B: inlet=zouhe, outlet=copy
  C: inlet=equilibrium, outlet=convective
  D: inlet=zouhe, outlet=convective

Walls: free-slip for all arms.
Soft geometry: eps=0.5.
Steps: 1200 (6 FTT warmup + 6 FTT sampling).

Hypothesis (X42): All pairwise C_T differences < 2% relative.
Falsification: Any pairwise difference > 2%.

Usage: python tools/suboff_accuracy/x42_bc_sensitivity.py [--device cpu]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# Ensure the src directory is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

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
    SuboffGrid,
    initial_field,
)


@dataclass
class BcConfig:
    """Boundary condition configuration for one arm."""

    inlet_method: str = "equilibrium"  # "equilibrium" or "zouhe"
    outlet_method: str = "copy"  # "copy" or "convective"
    u_conv: float | None = None  # convective speed (None = use inlet.ux)
    wall_method: str = "free-slip"


def make_specs(cfg: BcConfig, u_in: float, rho0: float) -> tuple:
    """Create InletSpec, OutletSpec, WallSpec from BcConfig."""
    inlet = InletSpec(ux=u_in, rho0=rho0, method=cfg.inlet_method)
    if cfg.outlet_method == "convective":
        u_c = cfg.u_conv if cfg.u_conv is not None else u_in
        outlet = OutletSpec(method="convective", u_conv=u_c)
    else:
        outlet = OutletSpec(method="copy")
    walls = WallSpec(method=cfg.wall_method)
    return inlet, outlet, walls


def run_arm(
    geom: SuboffAdGeometry,
    bc_cfg: BcConfig,
    n_steps: int,
    u_in: float,
    rho0: float,
    tau: float,
    device: str = "cpu",
    dtype_str: str = "float64",
    init: str = "rest",
) -> dict:
    """Run one BC arm and return C_T statistics."""
    dev = torch.device(device)
    dt = getattr(torch, dtype_str)

    inlet, outlet, walls = make_specs(bc_cfg, u_in, rho0)

    # Get grid dimensions
    grid = geom.grid
    nz, ny, nx = grid.nz, grid.ny, grid.nx

    # Create initial field
    w = geom.fluid_weight(nz, ny, nx, dtype=dt, device=dev)
    f0 = initial_field(w, SuboffAdConfig(L=geom.grid.length, u_in=u_in, rho0=rho0, init=init))

    # Run rollout
    soft = geom  # weight_mode="sdf" (default)
    f, probes = rollout(
        f0,
        n_steps,
        tau,
        None,
        soft=soft,
        inlet=inlet,
        outlet=outlet,
        walls=walls,
        return_probes=True,
        probe_start=0,
    )

    # Compute C_T from probes (momentum exchange force)
    solid_weight = 1.0 - w  # (nz, ny, nx)
    n_warmup = n_steps // 2  # 6 FTT warmup
    n_sample = n_steps - n_warmup  # 6 FTT sampling

    # Collect force samples from the sampling window
    forces = []
    for probe in probes[n_warmup:]:
        fx, fy, fz = obstacle_force(probe, solid_weight)
        forces.append(fx.item())

    if len(forces) < 2:
        return {"C_T": None, "n_samples": 0, "error": "insufficient samples"}

    forces = np.array(forces)
    ct_mean = float(np.mean(forces))
    ct_std = float(np.std(forces))
    ct_ci95 = 1.96 * ct_std / math.sqrt(len(forces)) if len(forces) > 1 else 0.0

    # Stationarity check: two-half mean difference
    half = len(forces) // 2
    if half > 0:
        half1_mean = float(np.mean(forces[:half]))
        half2_mean = float(np.mean(forces[half:]))
        half_diff_pct = abs(half2_mean - half1_mean) / max(abs(ct_mean), 1e-15) * 100
    else:
        half_diff_pct = None

    # Flow-through calculation
    L = geom.grid.length
    ft_steps = L / u_in  # flow-through in steps
    ftt_total = n_steps / ft_steps
    ftt_warmup = n_warmup / ft_steps
    ftt_sample = n_sample / ft_steps

    return {
        "C_T": ct_mean,
        "C_T_std": ct_std,
        "C_T_ci95": ct_ci95,
        "C_T_ci95_pct": ct_ci95 / max(abs(ct_mean), 1e-15) * 100 if ct_mean != 0 else None,
        "half_diff_pct": half_diff_pct,
        "n_samples": len(forces),
        "ftt_total": ftt_total,
        "ftt_warmup": ftt_warmup,
        "ftt_sample": ftt_sample,
        "stationary": (
            half_diff_pct is not None
            and half_diff_pct < 2.0
            and ct_ci95 / max(abs(ct_mean), 1e-15) * 100 < 1.0
        )
        if ct_mean != 0
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Q4 BC sensitivity for SUBOFF")
    parser.add_argument("--L", type=float, default=20.0, help="Hull length in lattice units")
    parser.add_argument("--re", type=float, default=1000.0, help="Reynolds number")
    parser.add_argument("--u_in", type=float, default=0.06, help="Inlet velocity")
    parser.add_argument("--rho0", type=float, default=1.0, help="Reference density")
    parser.add_argument("--eps", type=float, default=0.5, help="Soft geometry epsilon")
    parser.add_argument("--steps", type=int, default=1200, help="Total steps")
    parser.add_argument("--device", type=str, default="cpu", help="Device: cpu or cuda")
    parser.add_argument("--dtype", type=str, default="float64", help="Dtype: float64 or float32")
    parser.add_argument("--init", type=str, default="rest", help="Initial field: rest or uniform")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    args = parser.parse_args()

    # Validate
    assert args.init in ("rest", "uniform"), f"init must be 'rest' or 'uniform', got {args.init!r}"
    assert args.dtype in ("float64", "float32"), (
        f"dtype must be 'float64' or 'float32', got {args.dtype!r}"
    )

    # Compute tau
    tau = 0.5 + 3.0 * args.u_in * args.L / args.re

    # Create grid and geometry
    grid = SuboffGrid.big(args.L)
    geom = SuboffAdGeometry(
        grid,
        mults=None,
        epsilon=args.eps,
        device=args.device,
        dtype=getattr(torch, args.dtype),
    )

    print(f"Grid: {grid.nz}x{grid.ny}x{grid.nx}, L={args.L}, tau={tau:.6f}")
    print(f"FTT (steps): {args.L / args.u_in:.1f}")
    print(f"Soft geometry: eps={args.eps}")
    print(f"Device: {args.device}, dtype: {args.dtype}")
    print()

    # Define 4 BC arms
    arms = {
        "A_eq_copy": BcConfig(inlet_method="equilibrium", outlet_method="copy"),
        "B_zouhe_copy": BcConfig(inlet_method="zouhe", outlet_method="copy"),
        "C_eq_convective": BcConfig(
            inlet_method="equilibrium", outlet_method="convective", u_conv=args.u_in
        ),
        "D_zouhe_convective": BcConfig(
            inlet_method="zouhe", outlet_method="convective", u_conv=args.u_in
        ),
    }

    # Run all arms
    results = {}
    for name, bc_cfg in arms.items():
        print(f"Running arm {name} ({bc_cfg.inlet_method}/{bc_cfg.outlet_method})...")
        t0 = time.time()
        result = run_arm(
            geom,
            bc_cfg,
            args.steps,
            args.u_in,
            args.rho0,
            tau,
            device=args.device,
            dtype_str=args.dtype,
            init=args.init,
        )
        elapsed = time.time() - t0
        result["elapsed_s"] = elapsed
        result["inlet_method"] = bc_cfg.inlet_method
        result["outlet_method"] = bc_cfg.outlet_method
        results[name] = result
        print(
            f"  C_T={result.get('C_T'):.8f}, samples={result.get('n_samples', 0)}, "
            f"stationary={result.get('stationary')}, elapsed={elapsed:.1f}s"
        )
        print()

    # Compute pairwise relative differences
    ct_values = {name: r.get("C_T") for name, r in results.items() if r.get("C_T") is not None}
    pairwise = {}
    arm_names = sorted(ct_values.keys())
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            n1, n2 = arm_names[i], arm_names[j]
            c1, c2 = ct_values[n1], ct_values[n2]
            denom = abs(c1) if abs(c1) > 1e-15 else abs(c2)
            rel_diff = abs(c2 - c1) / denom * 100
            pairwise[f"{n1}_vs_{n2}"] = {
                "c1": c1,
                "c2": c2,
                "rel_diff_pct": rel_diff,
                "falsifies_hypothesis": rel_diff > 2.0,
            }

    # Overall verdict
    max_rel_diff = max(p["rel_diff_pct"] for p in pairwise.values()) if pairwise else None
    hypothesis_falsified = (
        any(p["falsifies_hypothesis"] for p in pairwise.values()) if pairwise else None
    )

    # Build output
    output = {
        "lane": "X42",
        "task_key": "theme-suboff-0102-0015-58",
        "hypothesis": "BC variant changes tail-window C_T by < 2% relative",
        "falsification_condition": "Any pairwise BC difference > 2% relative",
        "config": {
            "L": args.L,
            "re": args.re,
            "u_in": args.u_in,
            "rho0": args.rho0,
            "eps": args.eps,
            "steps": args.steps,
            "tau": tau,
            "device": args.device,
            "dtype": args.dtype,
            "init": args.init,
        },
        "arm_results": results,
        "pairwise_differences": pairwise,
        "max_rel_diff_pct": max_rel_diff,
        "hypothesis_falsified": hypothesis_falsified,
        "verdict": "FALSIFIED"
        if hypothesis_falsified
        else ("PASS" if hypothesis_falsified is False else "INCONCLUSIVE"),
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # Print summary
    print("=" * 60)
    print("Q4 BC SENSITIVITY SUMMARY")
    print("=" * 60)
    print(f"Config: L={args.L}, Re={args.re}, u_in={args.u_in}, eps={args.eps}, steps={args.steps}")
    print()
    print("Arm C_T values:")
    for name, r in results.items():
        ct = r.get("C_T")
        if ct is not None:
            print(f"  {name}: C_T={ct:.8f}, stationary={r.get('stationary')}")
        else:
            print(f"  {name}: C_T=NaN (error: {r.get('error', 'unknown')})")
    print()
    print("Pairwise relative differences:")
    for pair, data in pairwise.items():
        flag = " ** FALSIFIES **" if data["falsifies_hypothesis"] else ""
        print(f"  {pair}: {data['rel_diff_pct']:.4f}%{flag}")
    print()
    print(f"Max relative difference: {max_rel_diff:.4f}%")
    print(f"Hypothesis falsified: {hypothesis_falsified}")
    print(f"Verdict: {output['verdict']}")
    print("=" * 60)

    # Write output
    output_path = args.output or "docs/suboff_accuracy/X42_bc_sensitivity.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nOutput written to {output_path}")

    return 0 if hypothesis_falsified is False else 1


if __name__ == "__main__":
    sys.exit(main())
