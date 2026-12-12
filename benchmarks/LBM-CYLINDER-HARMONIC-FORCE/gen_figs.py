#!/usr/bin/env python3
"""Generate figures for LBM-CYLINDER-HARMONIC-FORCE.

Reads the run trace (npz) and result (json), produces:
  1. fig_force_history.png — E1 Ladd force F(t) with the fitted fundamental
     harmonic overlay, and the drive acceleration a(t) for phase reference.
  2. fig_cm_comparison.png — bar chart of C_M (E1, D_halfway) vs the three
     independent references (task ref 1.0, same-mask potential, exact Stokes).

Usage:
    python benchmarks/LBM-CYLINDER-HARMONIC-FORCE/gen_figs.py \
        --result runs/cyl_harmonic_result.json \
        --trace runs/cyl_harmonic_trace.npz \
        --out-dir runs
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out-dir", default="runs")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = json.loads(Path(args.result).read_text())
    tr = np.load(args.trace)
    t = tr["t"]
    F = tr["F_mem"]
    omega = float(tr["omega"])
    a0 = float(tr["a0"])

    i0 = int(result["numerics"]["measure_start_step"])
    t_m, F_m = t[i0:], F[i0:]

    # ---- fig 1: force history + fitted harmonic ----
    dec = result["harmonic"]["E1_mem"]
    F_fit = dec["dc"] + dec["cos"] * np.cos(omega * t_m) + dec["sin"] * np.sin(omega * t_m)
    a_drive = a0 * np.cos(omega * t_m)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(t_m, F_m, lw=0.8, label="E1 Ladd force F(t)")
    axes[0].plot(t_m, F_fit, "r--", lw=1.5, label="fitted fundamental")
    axes[0].set_ylabel("Force F_x [lattice units]")
    axes[0].set_title("LBM-CYLINDER-HARMONIC-FORCE: force history (measurement window)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(t_m, a_drive, "b-", lw=1.0, label="drive a(t) = a0 cos(ωt)")
    axes[1].plot(t_m, F_m, "k-", lw=0.8, label="F_x(t)")
    axes[1].set_xlabel("time [lattice steps]")
    axes[1].set_ylabel("a(t), F_x(t)")
    axes[1].set_title(
        f"phase: C_I = {dec['cos'] / (math.pi * result['geometry']['D_halfway'] ** 2 / 4 * a0):.4f} "
        f"(in-phase with drive)"
    )
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(args.out_dir) / "fig_force_history.png", dpi=150)
    plt.close(fig)

    # ---- fig 2: C_M vs references ----
    kpi = result["kpi"]
    cm_h = kpi["E1_mem_halfway"]["C_I"]
    cm_a = kpi["E1_mem_area"]["C_I"]
    cm_e2 = kpi["E2_trac_halfway"]["C_I"]
    ref_task = 1.0
    ref_same = result["reference"]["potential_same_mask_halfway"]
    ref_stokes = None
    # recompute exact Stokes ref
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from tensorlbm.oscillatory_cylinder_inertia import stokes_cylinder_coefficients

    beta = result["case"]["beta"]
    ref_stokes = stokes_cylinder_coefficients(beta)["C_I_viscous"]

    labels = [
        "E1\nD_halfway\n(measured)",
        "E1\nD_area",
        "E2 trac\nD_halfway",
        "task ref\n1.0",
        "same-mask\npotential",
        "exact Stokes\n(beta=100)",
    ]
    vals = [cm_h, cm_a, cm_e2, ref_task, ref_same, ref_stokes]
    colors = ["#d62728", "#ff9896", "#9467bd", "#2ca02c", "#8c564b", "#1f77b4"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, vals, color=colors, edgecolor="k", linewidth=0.5)
    ax.axhline(1.0, color="g", ls="--", lw=1.5, label="task ref C_M = 1.0")
    ax.set_ylabel("inertia coefficient C_M [-]")
    ax.set_title("LBM-CYLINDER-HARMONIC-FORCE: C_M vs independent references")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.02,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(Path(args.out_dir) / "fig_cm_comparison.png", dpi=150)
    plt.close(fig)

    print("figures written to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
