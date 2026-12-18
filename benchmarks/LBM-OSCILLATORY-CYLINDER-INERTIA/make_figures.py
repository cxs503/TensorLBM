#!/usr/bin/env python3
"""Generate figures for the LBM-OSCILLATORY-CYLINDER-INERTIA report.

Reads the trace.npz from the run and produces:
  1. fig_force.png — force time series (E1 Ladd + E2 traction) with harmonic fit
  2. fig_velocity.png — box-mean velocity time series
  3. fig_spectrum.png — harmonic decomposition (bar chart of coefficients)

Usage:
    python3 benchmarks/LBM-OSCILLATORY-CYLINDER-INERTIA/make_figures.py \
        --trace runs/osc_cyl_inertia_m32958/trace.npz \
        --result runs/osc_cyl_inertia_m32958/result.json \
        --out runs/osc_cyl_inertia_m32958/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    trace = np.load(args.trace)
    result = json.loads(Path(args.result).read_text())

    t = trace["t"]
    F_mem = trace["F_mem"]
    F_trac = trace["F_trac"]
    U = trace["U"]
    omega = float(trace["omega"])
    a0 = float(trace["a0"])

    # Measurement window (from result)
    numerics = result.get("numerics", {})
    measure_start = numerics.get("measure_start_step", 0)
    n_steps = numerics.get("n_steps", len(t))
    T = numerics.get("T_steps", 1.0 / omega * 2 * np.pi)

    # Figure 1: Force time series
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, F_mem, label="E1 Ladd momentum exchange", alpha=0.8, linewidth=0.8)
    ax.plot(t, F_trac, label="E2 traction integration", alpha=0.8, linewidth=0.8)
    ax.axvline(measure_start, color="gray", linestyle="--", label="measurement start")
    ax.set_xlabel("time [lattice steps]")
    ax.set_ylabel("force on cylinder [lattice units]")
    ax.set_title("Oscillatory flow around circular cylinder: force time series")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_force.png", dpi=150)
    plt.close(fig)
    print(f"saved {out / 'fig_force.png'}")

    # Figure 2: Velocity time series
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, U, label="box-mean velocity", alpha=0.8, linewidth=0.8)
    ax.axvline(measure_start, color="gray", linestyle="--", label="measurement start")
    ax.set_xlabel("time [lattice steps]")
    ax.set_ylabel("velocity [lattice units]")
    ax.set_title("Box-mean fluid velocity (driven by harmonic body force)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_velocity.png", dpi=150)
    plt.close(fig)
    print(f"saved {out / 'fig_velocity.png'}")

    # Figure 3: Harmonic decomposition
    harmonic = result.get("harmonic", {})
    e1 = harmonic.get("E1_mem", {})
    e2 = harmonic.get("E2_trac", {})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, dec, title in [(axes[0], e1, "E1 Ladd"), (axes[1], e2, "E2 traction")]:
        labels = ["DC", "1st cos", "1st sin", "2nd cos", "2nd sin"]
        vals = [dec.get("dc", 0), dec.get("cos", 0), dec.get("sin", 0)]
        for h in dec.get("harmonics", []):
            if h["k"] == 2:
                vals += [h.get("cos", 0), h.get("sin", 0)]
        colors = ["gray", "steelblue", "steelblue", "lightsteelblue", "lightsteelblue"]
        ax.bar(labels, vals, color=colors)
        ax.set_title(f"{title}: harmonic coefficients")
        ax.set_ylabel("coefficient [lattice units]")
        ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle("Harmonic decomposition of force (measurement window)")
    fig.tight_layout()
    fig.savefig(out / "fig_spectrum.png", dpi=150)
    plt.close(fig)
    print(f"saved {out / 'fig_spectrum.png'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
