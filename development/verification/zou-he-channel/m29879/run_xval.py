"""XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION

Driver for the Zou/He pressure-driven channel flow validation.

Anchor: XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION
Reference: Zou & He (1997) Phys. Fluids 9 1591; analytic plane Poiseuille.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.boundary.boundaries import apply_zou_he_pressure_channel_boundaries
from tensorlbm.d2q9 import equilibrium, macroscopic
from tensorlbm.solver import collide_bgk, stream

DTYPE = torch.float64


def _poiseuille(y: torch.Tensor, h: float, u_max: float) -> torch.Tensor:
    """Analytic plane Poiseuille profile: u(y) = u_max * 4 * (y/h) * (1 - y/h)."""
    s = y / h
    return u_max * 4.0 * s * (1.0 - s)


def run_case(
    nx: int = 60,
    ny: int = 12,
    tau: float = 0.8,
    steps: int = 6000,
    d_rho: float = 0.004,
    out_dir: str = "runs",
) -> dict:
    """Run the Zou/He pressure-driven channel case."""
    nu = (tau - 0.5) / 3.0
    h = ny - 1  # effective channel height (half-way bounce-back)
    rho_in = 1.0 + d_rho / 2
    rho_out = 1.0 - d_rho / 2
    g_force = d_rho / 3.0 / (nx - 1)
    u_max = g_force * h * h / (8.0 * nu)

    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0, :] = True
    wall[-1, :] = True
    obstacle = torch.zeros_like(wall)

    rho = torch.ones((ny, nx), dtype=DTYPE)
    zeros = torch.zeros_like(rho)
    f = equilibrium(rho, zeros, zeros)

    for _ in range(steps):
        f = collide_bgk(f, tau)
        f = stream(f)
        f = apply_zou_he_pressure_channel_boundaries(f, rho_in, rho_out, wall, obstacle)

    _, ux, _ = macroscopic(f)
    col = nx // 2
    y = torch.arange(1, ny - 1, dtype=DTYPE)
    ana = _poiseuille(y, h, u_max)
    got = ux[1:-1, col]

    # Compute errors
    l2_err = float(torch.sqrt(((got - ana) ** 2).mean()))
    max_rel_err = float((abs(got - ana) / abs(ana)).max())
    dp_max = float((abs(got - ana)).max() / abs(ana).max())

    # Mass conservation
    rho_inlet, ux_inlet, _ = macroscopic(f)
    rho_outlet, ux_outlet, _ = macroscopic(f)
    q_in = float((rho_inlet[1:-1, 0] * ux_inlet[1:-1, 0]).sum())
    q_out = float((rho_outlet[1:-1, -1] * ux_outlet[1:-1, -1]).sum())
    mass_err = abs(q_out - q_in) / abs(q_in)

    result = {
        "nx": nx,
        "ny": ny,
        "tau": tau,
        "steps": steps,
        "d_rho": d_rho,
        "nu": nu,
        "h": h,
        "u_max_analytic": u_max,
        "l2_error": l2_err,
        "max_rel_error": max_rel_err,
        "dp_max": dp_max,
        "mass_err": mass_err,
        "y": y.tolist(),
        "u_analytic": ana.tolist(),
        "u_got": got.tolist(),
        "pass_15pct": dp_max < 0.15,
        "pass_mass": mass_err < 0.01,
    }

    os.makedirs(out_dir, exist_ok=True)
    out_path = Path(out_dir) / "results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Results written to {out_path}")
    print(f"dp_max={dp_max:.6f} (pass_15pct={result['pass_15pct']})")
    print(f"mass_err={mass_err:.6f} (pass_mass={result['pass_mass']})")
    return result


def main():
    parser = argparse.ArgumentParser(description="Zou/He Channel Reconstruction XVAL")
    parser.add_argument("--nx", type=int, default=60)
    parser.add_argument("--ny", type=int, default=12)
    parser.add_argument("--tau", type=float, default=0.8)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--d_rho", type=float, default=0.004)
    parser.add_argument("--out", type=str, default="runs")
    args = parser.parse_args()

    result = run_case(
        nx=args.nx,
        ny=args.ny,
        tau=args.tau,
        steps=args.steps,
        d_rho=args.d_rho,
        out_dir=args.out,
    )

    if not result["pass_15pct"]:
        print(f"FAIL: dp_max={result['dp_max']:.4f} exceeds 15% standard")
        sys.exit(1)
    if not result["pass_mass"]:
        print(f"FAIL: mass_err={result['mass_err']:.4f} exceeds 1% standard")
        sys.exit(1)

    print("PASS")


if __name__ == "__main__":
    main()
