#!/usr/bin/env python3
"""Generate the field-contour figure for LBM-CYLINDER-HARMONIC-FORCE.

Runs a short D2Q9 BGK + Guo harmonic-body-force simulation (quick arm:
D=12, box=6D, KC=1, beta=100, 1.5 transient + 2 measurement periods) and
saves a velocity-magnitude / vorticity snapshot at the end of the
measurement window, plus the cylinder mask.  This is the "field quantity
contour" required by the report (the force-history and C_M-vs-reference
curves are produced by gen_figs.py).

Output: ``runs/cyl_harmonic_arms/fig_field.png`` + ``field_snapshot.npz``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.boundary.boundaries import bounce_back_cells, compute_obstacle_forces  # noqa: E402
from tensorlbm.boussinesq import apply_guo_forcing  # noqa: E402
from tensorlbm.d2q9 import equilibrium, macroscopic  # noqa: E402
from tensorlbm.oscillatory_cylinder_inertia import (  # noqa: E402
    _interior_nodes,
    _surface_normals,
    circle_mask,
)
from tensorlbm.solver import stream  # noqa: E402


def main() -> int:
    D = 12
    kc = 1.0
    beta = 100.0
    u0 = 0.04
    box = 6.0
    transient = 1.0
    measure = 2.0
    nx = ny = int(round(box * D))
    T = kc * D / u0
    omega = 2.0 * math.pi / T
    a0 = omega * u0
    nu = D * D / (beta * T)
    tau = 3.0 * nu + 0.5

    mask = circle_mask(nx, ny, D)
    fluid = ~mask
    interior = _interior_nodes(mask)
    normals = _surface_normals(mask)

    rho0 = torch.ones((ny, nx), dtype=torch.float64)
    zero = torch.zeros_like(rho0)
    f = equilibrium(rho0, zero, zero)
    f = bounce_back_cells(f, mask)
    Fx = torch.zeros((ny, nx), dtype=torch.float64)
    Fy = torch.zeros_like(Fx)

    measure_start = int(round(transient * T))
    n_steps = measure_start + int(round(measure * T))
    for step in range(1, n_steps + 1):
        t = float(step)
        a_t = a0 * math.cos(omega * t)
        Fx[fluid] = a_t
        old_solid = f[:, mask].clone()
        f = apply_guo_forcing(f, torch.stack([Fx, Fy]), tau)
        f[:, mask] = old_solid
        f = stream(f)
        _fx, _fy = compute_obstacle_forces(f, mask)
        rho, ux, uy = macroscopic(f)
        f = bounce_back_cells(f, mask)
        f[:, interior] = 0.0

    # ---- snapshot at the end of the measurement window ----
    u_mag = torch.sqrt(ux**2 + uy**2).numpy()
    # vorticity (finite difference on the periodic box)
    ux_n = ux.numpy()
    uy_n = uy.numpy()
    vort = np.zeros_like(ux_n)
    vort[1:-1, 1:-1] = (uy_n[2:, 1:-1] - uy_n[:-2, 1:-1]) / 2.0 - (
        ux_n[1:-1, 2:] - ux_n[1:-1, :-2]
    ) / 2.0
    mask_n = mask.numpy()

    out_root = Path("runs/cyl_harmonic_arms")
    out_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_root / "field_snapshot.npz",
        u_mag=u_mag,
        ux=ux_n,
        uy=uy_n,
        vort=vort,
        mask=mask_n,
        nx=nx,
        ny=ny,
        D=D,
        box=box,
        tau=tau,
        omega=omega,
        a0=a0,
        n_steps=n_steps,
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # velocity magnitude
    im0 = axes[0].imshow(u_mag, origin="lower", cmap="viridis")
    axes[0].contour(mask_n, levels=[0.5], colors="k", linewidths=1.5)
    axes[0].set_title(f"velocity magnitude |u| (D={D}, box={box}D, KC={kc}, beta={beta})")
    axes[0].set_xlabel("x [cells]")
    axes[0].set_ylabel("y [cells]")
    fig.colorbar(im0, ax=axes[0], label="|u| [lattice units]")
    # vorticity
    vmax = float(np.abs(vort).max())
    im1 = axes[1].imshow(vort, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[1].contour(mask_n, levels=[0.5], colors="k", linewidths=1.5)
    axes[1].set_title("vorticity $\\omega_z$ (Stokes layer around the cylinder)")
    axes[1].set_xlabel("x [cells]")
    axes[1].set_ylabel("y [cells]")
    fig.colorbar(im1, ax=axes[1], label="$\\omega_z$")
    fig.tight_layout()
    fig.savefig(out_root / "fig_field.png", dpi=150)
    plt.close(fig)
    print("WROTE", out_root / "fig_field.png", out_root / "field_snapshot.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
