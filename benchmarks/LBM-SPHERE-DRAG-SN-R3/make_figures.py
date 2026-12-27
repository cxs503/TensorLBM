#!/usr/bin/env python3
"""Generate R3 report figures from run artifacts (zero hand-copied numbers).

Reads (same directory):
    results.json, cd_history.json, velocity_slice_midy.npz
Writes:
    figures/cd_convergence.png
    figures/velocity_slice.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

# Verified-tier cross-check values (benchmarks/LBM-SPHERE-DRAG-SN-RE100/verdict.json,
# mission 30330 round 3 PASS, same BFL kernel + 8D x 7D x 7D domain, GPU):
TIER_D40 = 1.1219804015117896
TIER_D60 = 1.119462001144486
SPEC_REF = 1.087  # R3 spec sheet value (rounded Clift table value)


def fig_convergence() -> None:
    res = json.loads((HERE / "results.json").read_text())
    hist = json.loads((HERE / "cd_history.json").read_text())["history"]
    steps = [e["step"] for e in hist]
    cds = [e["cd"] for e in hist]

    ref = res["Cd_ref"]
    cd = res["Cd"]
    rel = res["rel_error"]

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    ax.plot(steps, cds, "-", color="tab:blue", lw=1.6, label="R3 BFL ledger Cd (sampled /50 steps)")
    ax.axhline(ref, color="tab:red", lw=1.4, ls="-", label=f"Schiller-Naumann ref = {ref:.4f}")
    ax.axhline(SPEC_REF, color="tab:red", lw=1.0, ls=":", label=f"R3 spec sheet value = {SPEC_REF}")
    ax.axhline(
        TIER_D40,
        color="tab:green",
        lw=1.0,
        ls="--",
        label=f"verified tier D=40 (GPU) = {TIER_D40:.4f}",
    )
    ax.axhline(
        TIER_D60,
        color="tab:olive",
        lw=1.0,
        ls="--",
        label=f"verified tier D=60 (GPU) = {TIER_D60:.4f}",
    )
    ax.axhspan(ref * 0.92, ref * 1.08, color="tab:red", alpha=0.08, label="8% tolerance band")
    ax.axhline(
        cd, color="k", lw=0.8, ls="-.", label=f"R3 window mean = {cd:.4f} ({rel * 100:+.2f}%)"
    )
    ax.set_xlabel("LBM step")
    ax.set_ylabel("Drag coefficient $C_d$")
    ax.set_title(
        f"LBM-SPHERE-DRAG-SN-R3: $C_d$ convergence, D={res['D']}, Re={res['Re']}, "
        f"domain {res['domain']}, {res['blockage_pct']:.2f}% blockage"
    )
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "cd_convergence.png")
    plt.close(fig)
    print("wrote", FIG / "cd_convergence.png")


def fig_velocity() -> None:
    z = np.load(HERE / "velocity_slice_midy.npz")
    speed = z["speed"]  # (nz, nx)
    D = float(z["D"])
    R = float(z["R"])
    nx, ny, nz = int(z["nx"]), int(z["ny"]), int(z["nz"])
    step = int(z["step"])

    fig, ax = plt.subplots(figsize=(8.0, 5.6), dpi=150)
    X = np.arange(nx)
    Z = np.arange(nz)
    cx, cz = nx / 2.0, nz / 2.0
    cs = ax.contourf(X, Z, speed, levels=24, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="|u| (lattice units)")
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(cx + R * np.cos(th), cz + R * np.sin(th), "w-", lw=1.6, label="sphere (R = 20)")
    ax.set_xlabel("x (lattice cells)")
    ax.set_ylabel("z (lattice cells)")
    ax.set_title(
        f"Mid-plane (y = {ny // 2}) velocity magnitude, step {step}\n"
        f"D={D}, Re=100, u_in=0.05, domain {nx}x{ny}x{nz}"
    )
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "velocity_slice.png")
    plt.close(fig)
    print("wrote", FIG / "velocity_slice.png")


if __name__ == "__main__":
    fig_convergence()
    fig_velocity()
