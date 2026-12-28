#!/usr/bin/env python3
"""Save a velocity-field snapshot (D=16 arm, peak-velocity phase) for the CA2 report.

Short local run (<8 cores, <10 min): replays the exact run_arm setup for D=16,
box=8D, KC=1, beta=400, u0=0.02 and dumps the velocity field at the end of the transient
plus one quarter period (peak |U| phase) to a .npz.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.boundary.boundaries import bounce_back_cells  # noqa: E402
from tensorlbm.boussinesq import apply_guo_forcing  # noqa: E402
from tensorlbm.d2q9 import equilibrium, macroscopic  # noqa: E402
from tensorlbm.oscillatory_cylinder_inertia import (  # noqa: E402
    ArmCase,
    _interior_nodes,
    circle_mask,
)
from tensorlbm.solver import stream  # noqa: E402


def main() -> int:
    case = ArmCase(
        name="field", D=16, kc=1.0, beta=400.0, u0=0.02, box=8.0, transient=1.5, measure=0.25
    )
    torch.set_num_threads(4)
    dtype = torch.float64
    D = case.D
    nx = ny = int(round(case.box * D))
    T = case.kc * D / case.u0
    omega = 2.0 * math.pi / T
    a0 = omega * case.u0
    nu = D * D / (case.beta * T)
    tau = 3.0 * nu + 0.5
    mask = circle_mask(nx, ny, D)
    fluid = ~mask
    interior = _interior_nodes(mask)

    rho0 = torch.ones((ny, nx), dtype=dtype)
    zero = torch.zeros_like(rho0)
    f = equilibrium(rho0, zero, zero)
    f = bounce_back_cells(f, mask)
    Fx = torch.zeros((ny, nx), dtype=dtype)
    Fy = torch.zeros_like(Fx)

    n_steps = int(round((case.transient + 0.25) * T))  # end of transient + quarter period
    for step in range(1, n_steps + 1):
        t = float(step)
        a_t = a0 * math.cos(omega * t)
        Fx[fluid] = a_t
        old_solid = f[:, mask].clone()
        f = apply_guo_forcing(f, torch.stack([Fx, Fy]), tau)
        f[:, mask] = old_solid
        f = stream(f)
        f = bounce_back_cells(f, mask)
        f[:, interior] = 0.0

    rho, ux, uy = macroscopic(f)
    out = (
        Path(__file__).resolve().parents[2]
        / "runs"
        / "osc_cyl_added_mass_ca2_r3"
        / "field_snapshot_D16.npz"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        ux=ux.numpy(),
        uy=uy.numpy(),
        mask=mask.numpy(),
        t=float(n_steps),
        T=float(T),
        omega=omega,
        a0=a0,
        nu=nu,
        tau=tau,
        nx=nx,
        ny=ny,
    )
    print(
        f"saved {out} at t={n_steps} (T={T:.1f}), |u|max={float((ux**2 + uy**2).sqrt().max()):.5f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
