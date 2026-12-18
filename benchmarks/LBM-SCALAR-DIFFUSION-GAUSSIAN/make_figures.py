#!/usr/bin/env python3
"""Generate report figures for LBM-SCALAR-DIFFUSION-GAUSSIAN.

Re-runs the D2Q5 scalar LBM (same params as the primary run) and captures the
scalar field at several times, then produces:
  fig1_field_evolution.png  - contour of C(t) at 6 times (blob diffusing)
  fig2_sigma2_vs_time.png   - sigma^2(t) LBM points + linear fit + exact
                               heat-kernel line sigma0^2 + 2*nu_s*t

Zero hand-copying: every number is produced by the lattice update.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tensorlbm.scalar_transport import (  # noqa: E402
    scalar_collision,
    scalar_equilibrium,
    scalar_macroscopic,
    scalar_stream,
    tau_from_diffusivity,
)

HERE = Path(__file__).resolve().parent
FIGDIR = HERE / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

L, NU, SIGMA0, N_STEPS = 128, 0.05, 2.0, 1500
TAU = tau_from_diffusivity(NU)
CAPTURE = [0, 300, 600, 900, 1200, 1500]


def main() -> None:
    dev = torch.device("cpu")
    dtype = torch.float32
    ux = torch.zeros((L, L), device=dev, dtype=dtype)
    uy = torch.zeros((L, L), device=dev, dtype=dtype)
    x = torch.arange(L, device=dev, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    c0 = torch.exp(-0.5 * ((xx - L / 2) ** 2 + (yy - L / 2) ** 2) / SIGMA0**2)
    c0 = c0 / c0.sum()
    g = scalar_equilibrium(c0, ux, uy)

    fields: dict[int, np.ndarray] = {0: c0.double().cpu().numpy()}
    times: list[int] = [0]
    varx: list[float] = [0.0]

    def varx_of(c: torch.Tensor) -> float:
        cd = c.double()
        mass = cd.sum()
        cx = (cd.sum(dim=0) * x).sum() / mass
        return float((cd * (x.view(1, -1) - cx) ** 2).sum().item() / mass)

    varx[0] = varx_of(c0)

    for step in range(1, N_STEPS + 1):
        c = scalar_macroscopic(g)
        g = scalar_collision(g, c, ux, uy, TAU)
        g = scalar_stream(g)
        if step in CAPTURE:
            c = scalar_macroscopic(g)
            fields[step] = c.double().cpu().numpy()
            times.append(step)
            varx.append(varx_of(c))

    t = np.asarray(times, float)
    vx = np.asarray(varx, float)
    slope = float(np.polyfit(t, vx, 1)[0])
    intercept = float(np.polyfit(t, vx, 1)[1])

    # ---- Fig 1: field evolution ----
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, tc in zip(axes.ravel(), CAPTURE):
        f = fields[tc]
        im = ax.pcolormesh(np.arange(L + 1), np.arange(L + 1), f.T, shading="auto", cmap="viridis")
        sig = float(np.sqrt(varx_of(torch.tensor(f))))
        ax.set_title(f"t = {tc}   sigma_x = {sig:.2f} cells")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, label="C")
    fig.suptitle(
        f"Passive-scalar Gaussian blob diffusing (u=0, periodic L={L}, nu_s={NU}, tau={TAU:.2f})",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGDIR / "fig1_field_evolution.png", dpi=110)
    plt.close(fig)

    # ---- Fig 2: sigma^2(t) vs heat kernel ----
    tline = np.linspace(0, N_STEPS, 100)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(t, vx, "o", color="tab:blue", ms=5, label="LBM  $\\sigma^2_x(t)$ (D2Q5 BGK)")
    ax.plot(
        tline,
        SIGMA0**2 + 2 * NU * tline,
        "-",
        color="tab:red",
        lw=2,
        label=f"heat kernel  $\\sigma_0^2 + 2\\,\\nu_s t$  (slope {2 * NU:.2f})",
    )
    ax.plot(
        tline,
        intercept + slope * tline,
        "--",
        color="tab:green",
        lw=1.5,
        label=f"linear fit  slope = {slope:.5f}",
    )
    ax.set_xlabel("t (lattice steps)")
    ax.set_ylabel(r"$\sigma_x^2(t)=\langle(x-\langle x\rangle)^2\rangle$  (cell$^2$)")
    ax.set_title(
        f"Second-moment growth vs exact heat kernel  "
        f"(rel. err. = {abs(slope - 2 * NU) / (2 * NU) * 100:.3f}%)"
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_sigma2_vs_time.png", dpi=110)
    plt.close(fig)

    print("figures written to", FIGDIR)
    print("slope =", slope, " ref =", 2 * NU, " rel_err =", abs(slope - 2 * NU) / (2 * NU))


if __name__ == "__main__":
    main()
