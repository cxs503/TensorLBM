"""Convergence study for Zou/He Channel Reconstruction XVAL."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.boundary.boundaries import apply_zou_he_pressure_channel_boundaries
from tensorlbm.d2q9 import equilibrium, macroscopic
from tensorlbm.solver import collide_bgk, stream

DTYPE = torch.float64


def _poiseuille(y: torch.Tensor, h: float, u_max: float) -> torch.Tensor:
    s = y / h
    return u_max * 4.0 * s * (1.0 - s)


def run_case(nx: int, ny: int, tau: float, steps: int, d_rho: float) -> dict:
    nu = (tau - 0.5) / 3.0
    h = ny - 1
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

    l2_err = float(torch.sqrt(((got - ana) ** 2).mean()))
    dp_max = float((abs(got - ana)).max() / abs(ana).max())
    mass_err = float(abs((macroscopic(f)[0][1:-1, -1] * macroscopic(f)[1][1:-1, -1]).sum() - (macroscopic(f)[0][1:-1, 0] * macroscopic(f)[1][1:-1, 0]).sum()) / abs((macroscopic(f)[0][1:-1, 0] * macroscopic(f)[1][1:-1, 0]).sum()))

    return {
        "nx": nx,
        "ny": ny,
        "tau": tau,
        "steps": steps,
        "d_rho": d_rho,
        "nu": nu,
        "h": h,
        "u_max_analytic": u_max,
        "l2_error": l2_err,
        "dp_max": dp_max,
        "mass_err": mass_err,
    }


def main():
    cases = [
        {"nx": 30, "ny": 8, "tau": 0.8, "steps": 4000, "d_rho": 0.004},
        {"nx": 60, "ny": 12, "tau": 0.8, "steps": 6000, "d_rho": 0.004},
        {"nx": 120, "ny": 24, "tau": 0.8, "steps": 8000, "d_rho": 0.004},
    ]

    results = []
    for c in cases:
        print(f"Running case: nx={c['nx']}, ny={c['ny']}")
        res = run_case(**c)
        results.append(res)
        print(f"  dp_max={res['dp_max']:.6f}, l2_err={res['l2_error']:.6f}")

    out_path = Path("xval/XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION/runs/convergence.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Convergence results saved to {out_path}")


if __name__ == "__main__":
    main()
