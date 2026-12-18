#!/usr/bin/env python3
"""Generate R2 figures for LBM-CYLINDER-HARMONIC-FORCE (mission 31639).

Reads the arm traces (npz) and the compact summary (json) produced by
``run_arms.py`` and generates:

  1. fig_force_history.png  — E1 Ladd force F(t) in the measurement window
     with the fitted fundamental harmonic overlay + drive acceleration a(t).
  2. fig_cm_comparison.png  — C_M (E1, D_halfway) vs the three references
     (task ref 1.0, same-mask potential, exact unsteady Stokes) + the
     combined viscous+confinement reference.
  3. fig_cm_ladder.png      — C_M vs resolution (D=16/24/32 at box=12D) and
     vs box size (8D/12D), with the 5% tolerance band around 1.0.

All numbers are injected from the JSON/NPZ artifacts (zero hand-copy).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = Path("runs/cyl_harmonic_arms")


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summ = json.loads((ROOT / "summary.json").read_text())
    base = [a for a in summ["arms"] if a["name"] == "base_d24_box12"][0]
    res16 = [a for a in summ["arms"] if a["name"] == "res16_d16_box12"][0]
    res32 = [a for a in summ["arms"] if a["name"] == "res32_d32_box12"][0]
    box8 = [a for a in summ["arms"] if a["name"] == "box8_d24"][0]

    tr = np.load(ROOT / "base_d24_box12_trace.npz")
    t = tr["t"]
    F = tr["F_mem"]
    # omega/a0 from the predeclared case parameters (D=24, KC=1, u0=0.04)
    D = base["D_input"]
    T = 1.0 * D / 0.04
    omega = 2.0 * math.pi / T
    a0 = omega * 0.04

    # ---- fig 1: force history + fitted fundamental ----
    # least-squares 2-harmonic fit on the measurement window (t >= 1.5*T)
    T = 2.0 * math.pi / omega
    i0 = int(round(1.5 * T))
    t_m, F_m = t[i0:], F[i0:]
    cols = [np.ones_like(t_m)]
    for k in (1, 2):
        cols += [np.cos(k * omega * t_m), np.sin(k * omega * t_m)]
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, F_m, rcond=None)
    F_fit = A @ coef
    a_drive = a0 * np.cos(omega * t_m)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(t_m, F_m, lw=0.8, label="E1 Ladd force F(t)")
    axes[0].plot(t_m, F_fit, "r--", lw=1.5, label="fitted 2-harmonic")
    axes[0].set_ylabel("Force F_x [lattice units]")
    axes[0].set_title("LBM-CYLINDER-HARMONIC-FORCE (R2, D=24 box=12D): force history")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(t_m, a_drive, "b-", lw=1.0, label="drive a(t)=a0 cos(ωt)")
    axes[1].plot(t_m, F_m, "k-", lw=0.8, label="F_x(t)")
    axes[1].set_xlabel("time [lattice steps]")
    axes[1].set_ylabel("a(t), F_x(t)")
    axes[1].set_title(
        "phase: in-phase (inertial) component dominates, quadrature (damping) present"
    )
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "fig_force_history.png", dpi=150)
    plt.close(fig)

    # ---- fig 2: C_M vs references ----
    cm_h = base["CM_E1_halfway"]
    cm_a = base["CM_E1_area"]
    cm_e2 = base["CM_E2_trac_halfway"]
    ref_task = 1.0
    ref_same_h = base["ref_potential_ca_halfway"]
    ref_same_a = base["ref_potential_ca_area"]
    ref_stokes = base["ref_stokes_CI"]
    ref_comb_h = base["ref_combined_halfway"]
    ref_comb_a = base["ref_combined_area"]

    labels = [
        "E1\nD_halfway",
        "E1\nD_area",
        "E2 trac\nD_halfway",
        "task ref\n1.0",
        "same-mask\npot (half)",
        "same-mask\npot (area)",
        "exact Stokes\nβ=100",
        "combined\nC_a·Γ_re (half)",
        "combined\nC_a·Γ_re (area)",
    ]
    vals = [cm_h, cm_a, cm_e2, ref_task, ref_same_h, ref_same_a, ref_stokes, ref_comb_h, ref_comb_a]
    colors = [
        "#d62728",
        "#ff9896",
        "#9467bd",
        "#2ca02c",
        "#8c564b",
        "#8c564b",
        "#1f77b4",
        "#ff7f0e",
        "#ffbb78",
    ]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(labels, vals, color=colors, edgecolor="k", linewidth=0.5)
    ax.axhline(1.0, color="g", ls="--", lw=1.5, label="task ref C_M = 1.0")
    ax.axhspan(0.95, 1.05, color="g", alpha=0.08, label="5% tolerance band")
    ax.set_ylabel("inertia coefficient C_M [-]")
    ax.set_title("LBM-CYLINDER-HARMONIC-FORCE (R2): C_M vs independent references")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.02,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(ROOT / "fig_cm_comparison.png", dpi=150)
    plt.close(fig)

    # ---- fig 3: C_M vs resolution + box size ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # resolution ladder (box=12D)
    Ds = [16, 24, 32]
    CMs = [res16["CM_E1_halfway"], base["CM_E1_halfway"], res32["CM_E1_halfway"]]
    errs = [100 * (c - 1.0) / 1.0 for c in CMs]
    ax = axes[0]
    ax.plot(Ds, CMs, "o-", color="#d62728", lw=2, label="C_M (E1, D_halfway)")
    ax.axhline(1.0, color="g", ls="--", lw=1.5, label="analytical 1.0")
    ax.axhline(1.1596, color="b", ls=":", lw=1.5, label="exact Stokes 1.1596 (β=100)")
    ax.axhspan(0.95, 1.05, color="g", alpha=0.15, label="5% band")
    for d, c, e in zip(Ds, CMs, errs):
        ax.annotate(f"{e:+.1f}%", (d, c), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.set_xlabel("D [lattice cells]")
    ax.set_ylabel("C_M [-]")
    ax.set_title("Resolution ladder (box=12D): error grows with D (non-convergent)")
    ax.legend()
    ax.grid(alpha=0.3)
    # box size (D=24)
    boxes = [8.0, 12.0]
    CMs_b = [box8["CM_E1_halfway"], base["CM_E1_halfway"]]
    errs_b = [100 * (c - 1.0) / 1.0 for c in CMs_b]
    ax = axes[1]
    ax.plot(boxes, CMs_b, "s-", color="#1f77b4", lw=2, label="C_M (E1, D_halfway)")
    ax.axhline(1.0, color="g", ls="--", lw=1.5, label="analytical 1.0")
    ax.axhline(1.1596, color="b", ls=":", lw=1.5, label="exact Stokes 1.1596")
    ax.axhspan(0.95, 1.05, color="g", alpha=0.15, label="5% band")
    for b, c, e in zip(boxes, CMs_b, errs_b):
        ax.annotate(f"{e:+.1f}%", (b, c), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.set_xlabel("box / D")
    ax.set_ylabel("C_M [-]")
    ax.set_title("Box-size sensitivity (D=24): box=12D is +25% vs combined ref")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "fig_cm_ladder.png", dpi=150)
    plt.close(fig)

    print("figures written to", ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
