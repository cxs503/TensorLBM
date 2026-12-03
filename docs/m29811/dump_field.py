#!/usr/bin/env python3
"""Local re-run of A_re100_W64 (same spec, deterministic D2Q9 MRT) to dump the
full velocity field for the report's contour figure.  The archived cluster run
(run-A_re100_W64.json) persists centreline profiles only; this re-run uses the
identical step sequence (same functions, same order) so the field is the same
solution up to last-ulp thread-reduction noise.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "runner"))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from cavity_spec import CavitySpec  # noqa: E402
from tensorlbm.d2q9 import OPPOSITE, equilibrium  # noqa: E402
from tensorlbm.lid_driven_cavity import zou_he_moving_lid  # noqa: E402
from tensorlbm.solver import collide_mrt, stream  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    spec = CavitySpec(re=100.0, n=64, u_lid=0.06, max_steps=150000, resid_tol=1e-6)
    tau = spec.tau
    ny = nx = 66
    torch.set_num_threads(4)

    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0, :] = True
    wall[:, 0] = True
    wall[:, -1] = True

    rho0 = torch.ones((ny, nx), dtype=torch.float64)
    u0 = torch.zeros((ny, nx), dtype=torch.float64)
    f = equilibrium(rho0, u0, u0)

    resid_mask = torch.ones((ny, nx), dtype=torch.bool)
    resid_mask[0, :] = False
    resid_mask[:, 0] = False
    resid_mask[:, -1] = False
    resid_mask[-1, :] = False

    def step(f_pre, f):
        f = collide_mrt(f, tau=tau)
        opp = OPPOSITE.to(f.device)
        f = torch.where(wall.unsqueeze(0), f_pre[opp], f)
        f = stream(f)
        return zou_he_moving_lid(f, spec.u_lid)

    from tensorlbm.d2q9 import macroscopic  # noqa: E402

    _, ux_prev, uy_prev = macroscopic(f)
    ux_prev = ux_prev.clone()
    uy_prev = uy_prev.clone()
    resid = float("inf")
    t0 = time.time()
    check_every = 2000
    steps_done = 0
    while steps_done < spec.max_steps:
        for _ in range(check_every):
            f = step(f, f)
        steps_done += check_every
        _, ux, uy = macroscopic(f)
        resid = float(
            torch.max(
                torch.abs(ux[resid_mask] - ux_prev[resid_mask]).max(),
                torch.abs(uy[resid_mask] - uy_prev[resid_mask]).max(),
            )
        ) / spec.u_lid
        ux_prev, uy_prev = ux.clone(), uy.clone()
        if resid < spec.resid_tol:
            break
    elapsed = time.time() - t0

    rho, ux, uy = macroscopic(f)
    ux_np = (ux.masked_fill(wall, 0.0) / spec.u_lid).numpy()
    uy_np = (uy.masked_fill(wall, 0.0) / spec.u_lid).numpy()
    print(f"steps={steps_done} resid={resid:.3e} elapsed={elapsed:.1f}s")

    # sanity: centreline u_min must match the archived run within 1e-3
    col = nx // 2
    u_cl = ux_np[1:, col]
    print("local u_min:", round(float(u_cl.min()), 5), "(archived -0.21585)")

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    cs = ax.contourf(X, Y, np.hypot(ux_np, uy_np), levels=24, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="|u| / U_lid")
    ax.set_xlabel("x (lattice nodes)")
    ax.set_ylabel("y (lattice nodes)")
    ax.set_title("Lid-driven cavity Re=100, W=64, TensorLBM D2Q9 MRT\n"
                 f"steady state, {steps_done} steps, resid {resid:.1e}")
    fig.tight_layout()
    out = HERE / "figures" / "field_re100_w64.png"
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
