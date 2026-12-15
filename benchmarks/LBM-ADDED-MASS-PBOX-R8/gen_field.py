#!/usr/bin/env python3
"""LBM-ADDED-MASS-PBOX-R8 — velocity-field snapshot for the report figure.

Runs the R8 arm (D=16, box=8D, KC=1, beta=1000) for a few periods and saves
the velocity-magnitude field at a mid-measurement time step as a PNG cloud
plot (zero-hand-copy: the field is computed by the same D2Q9 BGK + Guo +
halfway-bounce-back machinery as the benchmark run).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    geometry_readout,
)
from tensorlbm.solver import stream  # noqa: E402

OUT = Path("benchmarks/LBM-ADDED-MASS-PBOX-R8/figs")
OUT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    torch.set_num_threads(4)
    case = ArmCase(name="pbox_r8", D=16, kc=1.0, beta=1000.0, u0=0.04, box=8.0,
                   transient=1.5, measure=3.0)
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
    rho0 = torch.ones((ny, nx), dtype=torch.float64)
    zero = torch.zeros_like(rho0)
    f = bounce_back_cells(equilibrium(rho0, zero, zero), mask)
    Fx = torch.zeros((ny, nx), dtype=torch.float64)
    Fy = torch.zeros_like(Fx)

    snap_step = int(round((case.transient + 1.0) * T))  # one period into the measurement window
    for step in range(1, snap_step + 1):
        t = float(step)
        a_t = a0 * math.cos(omega * t)
        Fx[fluid] = a_t
        old_solid = f[:, mask].clone()
        f = apply_guo_forcing(f, torch.stack([Fx, Fy]), tau)
        f[:, mask] = old_solid
        f = stream(f)
        rho, ux, uy = macroscopic(f)
        f = bounce_back_cells(f, mask)
        f[:, interior] = 0.0

    umag = torch.sqrt(ux**2 + uy**2).numpy()
    rho_n = rho.numpy()
    mask_n = mask.numpy()

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(
        umag.T,
        origin="lower",
        cmap="viridis",
        extent=[0, nx, 0, ny],
        vmax=float(umag.max()),
    )
    ax.contour(
        np.arange(nx), np.arange(ny), mask_n.T, levels=[0.5], colors="k", linewidths=1.5
    )
    cb = fig.colorbar(im, ax=ax, label="$|\\mathbf{u}|$ (lattice units)")
    ax.set_xlabel("$x$ [cells]")
    ax.set_ylabel("$y$ [cells]")
    ax.set_title(
        f"LBM-ADDED-MASS-PBOX-R8 — velocity field, step {snap_step} "
        f"(R=8, box=8D, $\\beta$=1000, KC=1)"
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig_velocity_field.png", dpi=100)
    plt.close(fig)
    print(f"[done] wrote {OUT / 'fig_velocity_field.png'} (max|u|={float(umag.max()):.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
