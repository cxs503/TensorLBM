#!/usr/bin/env python3
"""X100: Container-internal staircase geometry error estimation for SUBOFF.

Runs L=20/30/40 micro-cases (≤50 steps) to fit C_T(L) ∝ L^(-p) and
estimate the resolution needed for <2% deviation from the smooth limit.
No remote jobs; container-only smoke test for H5 pre-registration.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import numpy as np

# Ensure local src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorlbm.suboff_cad import SuboffConfig, build_suboff_mask
from tensorlbm.drag_pressure import SurfaceMesh, drag_pressure_integration, get_near_wall_3d
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.solver3d import correct_mass3d, stream3d
from tensorlbm.external_open_boundary import non_equilibrium_far_field_bc_3d


def run_staircase_case(L: int, steps: int, Re: float, Ma: float, device: torch.device) -> dict:
    """Run a single SUBOFF case at lattice length L."""
    length_lu = float(L)
    radius_lu = length_lu / 8.57
    nx = int(length_lu * 8)
    ny = nz = int(length_lu * 4)
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0

    # Lattice parameters
    u_lu = Ma
    nu_lu = u_lu * length_lu / Re
    tau = 0.5 + 3.0 * nu_lu

    print(f"[X100] L={L} grid={nx}x{ny}x{nz} Re={Re} Ma={Ma} tau={tau:.6f}", flush=True)

    # Build geometry
    solid, geometry = build_suboff_mask(
        "bare_hull", nx, ny, nz, cx=cx, cy=cy, cz=cz,
        length=length_lu, radius=radius_lu, config=SuboffConfig(), device=device
    )
    near = get_near_wall_3d(solid)
    pressure_mesh = SurfaceMesh.from_suboff(solid, near, cx, cy, cz, length_lu, radius_lu, config=SuboffConfig())
    S_lu2 = float(geometry["wetted_area_lu2"])

    # Initialize (layout: Q, nz, ny, nx)
    rho_init = torch.ones(nz, ny, nx, dtype=torch.float32, device=device)
    ux_init = torch.zeros(nz, ny, nx, dtype=torch.float32, device=device)
    ux_init[..., 0] = u_lu  # flow along x (last dim)
    f = equilibrium3d(rho_init, ux_init, torch.zeros_like(ux_init), torch.zeros_like(ux_init), device=device)
    initial_mass = f.sum().item()

    # Warmup + sampling
    force_samples = []
    warmup_steps = max(10, steps // 4)
    sample_start = warmup_steps
    sample_interval = max(1, steps // 10)

    for step in range(steps):
        # Collision (BGK via cumulant with C_s=0)
        f = collide_cumulant_d3q19(f, tau=tau, C_s=0.0)
        # Streaming
        f = stream3d(f)
        # Boundary conditions (non-equilibrium far-field)
        f = non_equilibrium_far_field_bc_3d(f, u_in=u_lu, faces=("x-", "x+", "y-", "y+", "z-", "z+"))
        # Correct mass
        f = correct_mass3d(f, initial_mass)

        # Force sampling
        if step >= sample_start and (step - sample_start) % sample_interval == 0:
            Fx, Fy, Fz = drag_pressure_integration(
                f, pressure_mesh, 1.0, extrap="none", p0_method="near_wall", solid=solid
            )
            C_T = Fx / (0.5 * 1.0 * u_lu**2 * S_lu2)
            force_samples.append(C_T)

    # Stationarity check (simple half-window)
    if len(force_samples) >= 4:
        half = len(force_samples) // 2
        mean1 = np.mean(force_samples[:half])
        mean2 = np.mean(force_samples[half:])
        rel_diff = abs(mean2 - mean1) / abs(mean1) if mean1 != 0 else 1.0
        stationary = rel_diff < 0.02
        ci95 = 0.0  # placeholder for micro-run
    else:
        stationary = False
        rel_diff = 1.0
        ci95 = 0.0

    avg_C_T = float(np.mean(force_samples)) if force_samples else 0.0
    print(f"[X100] L={L} avg_C_T={avg_C_T:.6f} stationary={stationary} rel_diff={rel_diff:.4f}", flush=True)

    return {
        "L": int(L),
        "C_T": float(avg_C_T),
        "stationary": bool(stationary),
        "rel_diff_half": float(rel_diff),
        "n_samples": int(len(force_samples)),
        "S_lu2": float(S_lu2),
        "tau": float(tau),
        "note": "container-smoke; CI95 not computed for <50 steps"
    }


def fit_power_law(results: list[dict]) -> dict:
    """Fit C_T(L) = C_T_inf + k * L^(-p)."""
    Ls = np.array([r["L"] for r in results])
    CTs = np.array([r["C_T"] for r in results])

    # Guess C_T_inf = CTs[-1] (largest L)
    C_T_inf_guess = CTs[-1]
    deltas = CTs - C_T_inf_guess

    valid = deltas > 1e-8
    if valid.sum() >= 2:
        log_L = np.log(Ls[valid])
        log_d = np.log(deltas[valid])
        slope, intercept = np.polyfit(log_L, log_d, 1)
        p = -slope
        k = np.exp(intercept)
        C_T_inf = C_T_inf_guess
    else:
        p = 1.0
        k = 0.0
        C_T_inf = CTs[-1]

    # Estimate L for <2% error: |k * L^(-p)| / |C_T_inf| < 0.02
    if C_T_inf != 0 and k != 0:
        L_2pct = (abs(k) / (0.02 * abs(C_T_inf))) ** (1.0 / p)
    else:
        L_2pct = None

    return {
        "C_T_inf": C_T_inf,
        "p": p,
        "k": k,
        "L_2pct": L_2pct,
        "fit_note": "3-point fit; C_T_inf guessed from largest L"
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--L", nargs="+", type=int, default=[20, 30, 40], help="Lattice lengths")
    parser.add_argument("--steps", type=int, default=50, help="Total steps per case")
    parser.add_argument("--Re", type=float, default=1000.0, help="Reynolds number")
    parser.add_argument("--Ma", type=float, default=0.06, help="Mach number")
    parser.add_argument("--device", default="cpu", help="Device")
    parser.add_argument("--output", default="docs/suboff_accuracy/X100_staircase_results.json", help="Output JSON")
    args = parser.parse_args()

    device = torch.device(args.device)
    results = []
    for L in args.L:
        res = run_staircase_case(L, args.steps, args.Re, args.Ma, device)
        results.append(res)

    fit = fit_power_law(results)
    results.append({"_fit": fit})

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[X100] Results written to {out_path}", flush=True)
    print(json.dumps(fit, indent=2), flush=True)


if __name__ == "__main__":
    main()
