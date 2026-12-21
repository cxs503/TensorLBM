#!/usr/bin/env python3
"""LBM-COUPETTE-LINEAR — 一键复现入口。

Plane Couette flow between two parallel plates:
  - Lower plate (y=0): stationary, no-slip bounce-back
  - Upper plate (y=ny-1): moving at U_lid, no-slip bounce-back with velocity shift
  - Side walls (x=0, x=L): periodic

Half-way bounce-back (pre-streaming, Ladd 1994 moving-wall injection):
  - wall rows are y=0 and y=ny-1; the H = ny-2 fluid rows sit at y=1..ny-2
  - effective no-slip walls sit at y=0.5 and y=ny-1.5, so H_eff = ny - 2
  - analytic solution: u(y) = U_lid * (y - 0.5) / H_eff, du/dy = U_lid / H_eff

This is the same scheme as the repo-validated
``benchmarks/verified/couette_2d/run.py`` (pre-streaming half-way bounce-back
with moving-wall momentum injection, ``f_new[q](wall) = f_pre[opp[q]](wall)
+ 2*w_q*rho*(c_q . u_wall)/cs^2``); the R1 failure was an inverted
incoming/outgoing direction map in the hand-rolled boundary condition, which
produced an antisymmetric profile instead of the linear one.

The initial condition is the analytic linear ramp (the steady state is unique
and independent of the IC; the ramp only shortens the diffusive transient),
and the reported profile is time-averaged over the last 200 steps (steady,
noise-free) — both standard practice for steady-state LBM validation.
"""  # noqa: E501

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

# Add repo src to path (file lives at <repo>/benchmarks/LBM-COUPETTE-LINEAR/run.py)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from tensorlbm.d2q9 import OPPOSITE, C, W, equilibrium, macroscopic
from tensorlbm.solver import collide_bgk, stream

CS2 = 1.0 / 3.0


def moving_wall_bounce_back(
    f_pre: torch.Tensor,
    f: torch.Tensor,
    wall: torch.Tensor,
    u_wall: torch.Tensor,
) -> torch.Tensor:
    """Pre-streaming half-way bounce-back with moving-wall momentum injection.

    At wall cells the post-collision populations are replaced by the
    reflected pre-collision ones plus the standard moving-wall term
    (Ladd 1994 / Zou-He style):

        f_new[q] = f_pre[opp[q]] + 2*w_q*rho*(c_q . u_wall)/cs^2

    ``u_wall`` is a per-cell wall-velocity field ``(ny, nx)`` in +x (0 on the
    stationary bottom wall), so each wall can move independently.  ``rho`` is
    taken locally from the pre-collision populations at the wall cells
    (rho ~ 1 in this incompressible setup).  The injection is applied on all
    9 directions at wall cells; only the into-fluid directions stream into
    the domain, the rest are overwritten by the next bounce-back, so no
    population can leak into the fluid.
    """
    opp = OPPOSITE.to(f.device)
    c = C.to(f.device)
    w = W.to(f.device)
    f_new = torch.where(wall.unsqueeze(0), f_pre[opp], f)
    rho_w = torch.clamp(f_pre.sum(dim=0), min=1e-12)  # (ny, nx) at wall cells
    cu = c[:, 0].view(9, 1, 1) * u_wall.unsqueeze(0)  # c_q . (u_wall, 0)
    injection = (2.0 * w.view(9, 1, 1) * rho_w.unsqueeze(0) * cu) / CS2
    return f_new + injection * wall.unsqueeze(0)


def run_couette(
    nx: int,
    ny: int,
    U_lid: float,
    tau: float,
    steps: int,
    output_file: str = None,
    init: str = "analytic",
    avg_steps: int = 200,
    dtype: str = "float32",
):
    """Run Couette flow simulation.

    Args:
        nx, ny: grid dimensions (ny = H + 2; wall rows at y=0 and y=ny-1)
        U_lid: lid velocity
        tau: relaxation time
        steps: number of time steps
        output_file: path to save results
        init: 'analytic' (linear ramp IC) or 'zero' (uniform fluid at rest)
        avg_steps: number of final steps over which the profile is time-averaged
        dtype: 'float32' or 'float64' population arithmetic
    """
    device = torch.device("cpu")
    pdt = torch.float64 if str(dtype).endswith("64") else torch.float32

    H = ny - 2  # effective channel height (fluid rows)
    nu = CS2 * (tau - 0.5)

    # Wall mask: bottom (y=0) stationary, top (y=ny-1) moving at U_lid
    wall = torch.zeros(ny, nx, dtype=torch.bool, device=device)
    wall[0, :] = True
    wall[-1, :] = True
    u_wall = torch.zeros(ny, nx, dtype=pdt, device=device)
    u_wall[-1, :] = U_lid

    # Initial condition: equilibrium at the analytic linear ramp (fluid rows),
    # walls at rest.  The steady state is unique and independent of the IC;
    # the ramp only shortens the diffusive transient (the k=1 vorticity mode
    # decays on the scale H^2/(pi^2*nu) ~ 9e2 steps at H=30).  init='zero'
    # starts the fluid from rest and is used as an IC-independence check.
    if init == "analytic":
        yy = torch.arange(ny, device=device, dtype=pdt)
        u0 = (
            torch.clamp(U_lid * (yy - 0.5) / H, min=0.0, max=U_lid)
            .view(ny, 1)
            .expand(ny, nx)
            .clone()
        )
    elif init == "zero":
        u0 = torch.zeros((ny, nx), device=device, dtype=pdt)
    else:
        raise ValueError(f"unknown init {init!r}")
    u0[0, :] = 0.0
    u0[-1, :] = 0.0
    f = equilibrium(
        torch.ones((ny, nx), device=device, dtype=pdt),
        u0,
        torch.zeros((ny, nx), device=device, dtype=pdt),
    )
    mass_initial = float(f.double().sum().item())

    start_time = time.time()

    for step in range(steps):
        # Pre-streaming half-way bounce-back (Ladd 1994 moving-wall)
        f_pre = f.clone()
        f = collide_bgk(f, tau)
        f = moving_wall_bounce_back(f_pre, f, wall, u_wall)
        f = stream(f)

    elapsed = time.time() - start_time

    mass_end_main = float(f.double().sum().item())

    # Time-average the profile over the last ``avg_steps`` steps (steady, noise-free)
    prof_acc = torch.zeros(ny, device=device, dtype=torch.float64)
    ux_acc = torch.zeros((ny, nx), device=device, dtype=torch.float64)
    for _ in range(avg_steps):
        f_pre = f.clone()
        f = collide_bgk(f, tau)
        f = moving_wall_bounce_back(f_pre, f, wall, u_wall)
        f = stream(f)
        _, ux, _ = macroscopic(f)
        prof_acc += ux[:, 0].double()
        ux_acc += ux.double()
    prof_acc /= float(avg_steps)
    ux_acc /= float(avg_steps)

    mass_final = float(f.double().sum().item())
    mass_drift = (mass_final - mass_initial) / mass_initial
    mass_drift_main = (mass_end_main - mass_initial) / mass_initial

    # Fluid rows: y = 1..H (H = ny-2); effective walls at y=0.5 and y=ny-1.5
    u_numerical = prof_acc[1 : ny - 1].cpu().numpy()
    y_phys = np.arange(1, ny - 1, dtype=np.float64) - 0.5
    u_analytic = U_lid * (y_phys / H)

    # Relative error (primary metric: u_profile_max_rel_err)
    rel_error = np.abs(u_numerical - u_analytic) / np.abs(u_analytic + 1e-12)
    max_rel_error = np.max(rel_error)
    mean_rel_error = np.mean(rel_error)

    # L2 relative error (robust profile metric)
    l2_rel_error = float(np.linalg.norm(u_numerical - u_analytic) / np.linalg.norm(u_analytic))

    # Wall shear stress: tau_w = nu * du/dy
    du_dy_numerical = (u_numerical[-1] - u_numerical[0]) / (y_phys[-1] - y_phys[0])
    du_dy_analytic = U_lid / H
    tau_w_numerical = nu * du_dy_numerical
    tau_w_analytic = nu * du_dy_analytic

    results = {
        "params": {
            "nx": nx,
            "ny": ny,
            "H": H,
            "U_lid": U_lid,
            "tau": tau,
            "steps": steps,
            "avg_steps": avg_steps,
            "init": init,
            "dtype": dtype,
            "nu": nu,
            "Re": U_lid * H / nu,
        },
        "results": {
            "max_rel_error": float(max_rel_error),
            "mean_rel_error": float(mean_rel_error),
            "l2_rel_error": l2_rel_error,
            "u_profile_slope_numerical": float(du_dy_numerical),
            "u_profile_slope_analytic": float(du_dy_analytic),
            "wall_shear_stress_numerical": float(tau_w_numerical),
            "wall_shear_stress_analytic": float(tau_w_analytic),
            "wall_shear_stress_rel_error": float(
                abs(tau_w_numerical - tau_w_analytic) / abs(tau_w_analytic + 1e-12)
            ),
            "mass_drift_main": float(mass_drift_main),
            "mass_drift_total": float(mass_drift),
        },
        "u_profile_numerical": u_numerical.tolist(),
        "u_profile_analytic": u_analytic.tolist(),
        "u_x_field": ux_acc.cpu().numpy().tolist(),
        "elapsed_seconds": elapsed,
    }

    if output_file:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {output_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description="LBM Couette Flow Benchmark")
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--U_lid", type=float, default=0.1)
    parser.add_argument("--tau", type=float, default=0.8)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--init", type=str, default="analytic", choices=["analytic", "zero"])
    parser.add_argument("--avg-steps", type=int, default=200)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument("--out", type=str, default="runs/couette_linear.json")

    args = parser.parse_args()

    results = run_couette(
        nx=args.nx,
        ny=args.ny,
        U_lid=args.U_lid,
        tau=args.tau,
        steps=args.steps,
        output_file=args.out,
        init=args.init,
        avg_steps=args.avg_steps,
        dtype=args.dtype,
    )

    # Print summary
    print("\n=== LBM-COUPETTE-LINEAR Benchmark Results ===")
    print(f"Grid: {args.nx}x{args.ny}, H_eff: {results['params']['H']}")
    print(f"U_lid: {args.U_lid}, tau: {args.tau}")
    print(f"Re: {results['params']['Re']:.2f}")
    print(f"Max relative error: {results['results']['max_rel_error']:.6f}")
    print(f"Mean relative error: {results['results']['mean_rel_error']:.6f}")
    print(f"L2 relative error: {results['results']['l2_rel_error']:.6f}")
    print(f"Wall shear stress error: {results['results']['wall_shear_stress_rel_error']:.6f}")
    print(
        f"Mass drift (total {args.steps}+{args.avg_steps} steps): {results['results']['mass_drift_total']:.3e}"
    )
    print(f"Elapsed: {results['elapsed_seconds']:.2f}s")


if __name__ == "__main__":
    main()
