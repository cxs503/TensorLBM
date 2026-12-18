#!/usr/bin/env python3
"""Field-contour figure for the LBM-CH-DISPERSION-SINGLE-MODE report.

Re-runs the m=7 single mode (k = 2*pi*7/64 = 0.6872, nearest representable
mode to k_c/2 = 0.7071) with the exact same setup as run.py
(laplacian_order=4, lee_lin closure, periodic D2Q9, 2xN strip, zero physical
velocity via half-force correction) and snapshots the order-parameter field
phi(x,t) at t = 0, 500, 1000, 1500, 2000.  The contour panels show the
single Fourier mode cos(k*x) decaying in amplitude while keeping its shape —
the visual signature of linear (non-turbulent) CH decay.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.d2q9 import equilibrium  # noqa: E402
from tensorlbm.multiphase import free_energy_step, init_free_energy_g  # noqa: E402
from tensorlbm.phasefield.operators import (  # noqa: E402
    central_gradient_2d,
    laplacian_2d_4th,
)
from tensorlbm.solver import stream  # noqa: E402

N, M = 64, 7
A = B = 0.075
KAPPA = 0.0375
GAMMA = 0.5
TAU_G = 1.0
STEPS = 2000
EPS = 1e-4
SNAPSHOTS = (0, 500, 1000, 1500, 2000)


@torch.no_grad()
def main() -> int:
    k = 2 * math.pi * M / N
    shape = (2, N)
    x = torch.arange(N, dtype=torch.float64).view(1, -1)
    mode = torch.cos(k * x).expand((*shape,))
    phi0 = EPS * mode
    zero = torch.zeros_like(phi0)
    mu0 = -A * phi0 + B * phi0**3 - KAPPA * laplacian_2d_4th(phi0, boundary="periodic")
    g = init_free_energy_g(phi0, geq_convention="lee_lin", mu=mu0, Gamma=GAMMA)
    f = equilibrium(torch.ones_like(phi0), zero, zero)

    snaps = {}
    for step in range(STEPS + 1):
        phi = g.sum(0)
        if step in SNAPSHOTS:
            snaps[step] = phi.clone()
        if step == STEPS:
            break
        mu = -A * phi + B * phi**3 - KAPPA * laplacian_2d_4th(phi, boundary="periodic")
        gradx, grady = central_gradient_2d(mu, boundary="periodic")
        velocity = (0.5 * phi * gradx, 0.5 * phi * grady)
        f = equilibrium(torch.ones_like(phi), *velocity)
        _, g = free_energy_step(
            f,
            g,
            tau_g=TAU_G,
            A=A,
            B=B,
            kappa=KAPPA,
            Gamma=GAMMA,
            geq_convention="lee_lin",
            laplacian_order=4,
        )
        g = stream(g)

    fig, axes = plt.subplots(1, len(SNAPSHOTS), figsize=(16, 2.6), constrained_layout=True)
    vmax = max(float(s.abs().max()) for s in snaps.values())
    for ax, t in zip(axes, SNAPSHOTS):
        s = snaps[t]
        amp = float(2 * (s * mode).mean())
        cs = ax.contourf(x[0], [0.0, 1.0], s, levels=21, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"t={t}\n|amp|={abs(amp):.2e}", fontsize=9)
        ax.set_xticks([0, 16, 32, 48, 63])
        ax.set_yticks([0, 1])
        ax.set_xlabel("x (cells)")
        if ax is axes[0]:
            ax.set_ylabel("y")
    fig.colorbar(cs, ax=axes, pad=0.01, label=r"$\phi(x,t)$ (shared scale)")
    fig.suptitle(
        f"CH single mode m={M} (k={k:.4f} = 2$\\pi$·{M}/{N}, nearest to k$_c$/2={math.sqrt(A / KAPPA) / 2:.4f}), "
        f"4th-order Laplacian, N={N}, periodic D2Q9",
        fontsize=10,
    )
    out = Path(__file__).resolve().parent / "figures" / "fig_field_decay.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
