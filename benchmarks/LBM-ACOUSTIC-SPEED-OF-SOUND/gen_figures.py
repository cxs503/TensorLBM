#!/usr/bin/env python3
"""Generate the report figures for LBM-ACOUSTIC-SPEED-OF-SOUND.

Writes three PNGs into ``figures/``:
  * fig_field.png  -- D2Q9 acoustic-pulse pressure field snapshots (t=0/50/100/150)
  * fig_probes.png -- probe pressure signals: LBM vs exact 2D wave-equation solution
  * fig_cs.png     -- measured c_s vs the exact lattice speed of sound (error bars)

Usage:
  PYTHONPATH=src python3 benchmarks/LBM-ACOUSTIC-SPEED-OF-SOUND/gen_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # <repo>

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensorlbm.acoustic_pulse_2d import CS, exact_pulse_radial  # noqa: E402
from tensorlbm.d2q9 import equilibrium, macroscopic  # noqa: E402
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

L, tau, amp, sigma, r1, r2, steps = 256, 5.0, 1e-4, 20.0, 60.0, 100.0, 200
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def run_pulse() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """D2Q9/BGK 2-D Gaussian pulse; returns (t, s1, s2, fields)."""
    torch.set_num_threads(4)
    y, x = torch.meshgrid(
        torch.arange(L, dtype=torch.float64),
        torch.arange(L, dtype=torch.float64),
        indexing="ij",
    )
    r2g = (x - L / 2.0) ** 2 + (y - L / 2.0) ** 2
    rho = 1.0 + amp * torch.exp(-r2g / (2.0 * sigma**2))
    zeros = torch.zeros_like(rho)
    f = equilibrium(rho, zeros, zeros)
    px1, px2 = int(round(L / 2.0 + r1)), int(round(L / 2.0 + r2))
    py = L // 2
    times = [0]
    s1 = [float((rho[py, px1] - 1.0) * CS**2)]
    s2 = [float((rho[py, px2] - 1.0) * CS**2)]
    fields = {0: (rho - 1.0).numpy() * CS**2}
    for step in range(1, steps + 1):
        f = stream(collide_bgk(f, tau))
        rho_s, _, _ = macroscopic(f)
        times.append(step)
        s1.append(float((rho_s[py, px1] - 1.0) * CS**2))
        s2.append(float((rho_s[py, px2] - 1.0) * CS**2))
        if step in (50, 100, 150, 200):
            fields[step] = (rho_s - 1.0).numpy() * CS**2
    return np.asarray(times), np.asarray(s1), np.asarray(s2), fields


def main() -> None:
    t, s1, s2, fields = run_pulse()
    p1e = np.array([exact_pulse_radial(r1, tt, sigma, amp, c=CS) for tt in t]).ravel()
    p2e = np.array([exact_pulse_radial(r2, tt, sigma, amp, c=CS) for tt in t]).ravel()

    # ---- Fig 1: field snapshots ----
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (st, p) in zip(
        axes, [(0, fields[0]), (50, fields[50]), (100, fields[100]), (150, fields[150])]
    ):
        im = ax.imshow(p, origin="lower", cmap="RdBu_r", vmin=-1.2e-5, vmax=1.2e-5)
        ax.set_title(f"t = {st}")
        ax.plot(
            [px1 := int(round(L / 2 + r1)), int(round(L / 2 + r2))],
            [L // 2, L // 2],
            "k.",
            markersize=6,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle(
        "D2Q9 acoustic pulse: p = c_s^2 (rho-1) field (L=256, tau=5, sigma=20, amp=1e-4)",
        fontsize=11,
    )
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_field.png", dpi=120)
    plt.close(fig)

    # ---- Fig 2: probe signals LBM vs exact ----
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, s1, "b-", lw=1.5, label="LBM probe r=60")
    ax.plot(t, s2, "r-", lw=1.5, label="LBM probe r=100")
    ax.plot(t, p1e, "b--", lw=1, alpha=0.7, label="exact 2D r=60")
    ax.plot(t, p2e, "r--", lw=1, alpha=0.7, label="exact 2D r=100")
    ax.axvline(60 / CS, color="k", ls=":", lw=0.8)
    ax.axvline(100 / CS, color="k", ls=":", lw=0.8)
    ax.text(60 / CS + 2, 1.1e-5, "r/c", fontsize=8)
    ax.set_xlabel("time step")
    ax.set_ylabel("p = c_s^2 (rho-1)")
    ax.set_title("Probe pressure signals: LBM vs exact 2D wave solution (peak is NOT at r/c)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_probes.png", dpi=120)
    plt.close(fig)

    # ---- Fig 3: measured c_s vs reference ----
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = [
        "c_cc (D2Q9 pulse)",
        "c_peak (D2Q9 pulse)",
        "c_phase (lambda=256)",
        "c_cc (D3Q19 pulse)",
    ]
    vals = [0.553486, 0.563380, 0.578982, 0.609313]
    errs = [100 * (v - CS) / CS for v in vals]
    colors = ["#d62728", "#d62728", "#2ca02c", "#d62728"]
    bars = ax.bar(labels, errs, color=colors, alpha=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(1.0, color="k", ls="--", lw=0.8, label="+1% tol")
    ax.axhline(-1.0, color="k", ls="--", lw=0.8, label="-1% tol")
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + (0.2 if b.get_height() > 0 else -0.5),
            f"{v:.4f}",
            ha="center",
            fontsize=8,
        )
    ax.set_ylabel("rel error vs c_s = 1/sqrt(3) (%)")
    ax.set_title("Measured c_s vs exact lattice speed of sound")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_cs.png", dpi=120)
    plt.close(fig)

    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
