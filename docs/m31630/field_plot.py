#!/usr/bin/env python3
"""m31630 — short local D=20 field capture for the report figure (fig1).

Runs a D=20 lattice simulation (6500 steps, ~8 shedding periods) through
:mod:`tensorlbm.validation.cylinder_dfg` with keep_field=True and renders the
vorticity / velocity-magnitude contour.  This is a *short local* run (the
loong64 scheduler nodes crash the LBM solver with glibc heap corruption, so the
full D=40 field capture is not available on this mission).

The transient is computed the same way as the benchmark runner
(benchmarks/case_pool/cylinder_drag_re100/run_case.py) so the averaging window
starts exactly at the transient end.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.validation import cylinder_dfg as cdfg  # noqa: E402


def main() -> int:
    D = 20
    u = 0.0833
    n_steps = 6500
    avg_periods = 2
    period = cdfg.shedding_period_steps(D, u)
    transient = (n_steps - round(avg_periods * period)) / period
    cfg = cdfg.CaseConfig(
        D_cells=D, u_mean_lb=u, n_steps=n_steps,
        avg_periods=avg_periods, transient_periods=transient,
    )
    res = cdfg.run_case(cfg, threads=4, keep_series=True, keep_field=True)
    fld = res["field"]
    out = HERE / "field_D20.npz"
    np.savez_compressed(
        out,
        rho=fld["rho"], ux=fld["ux"], uy=fld["uy"],
        vorticity=fld["vorticity"], solid=fld["solid"],
        dx=fld["dx"], step=fld["step"],
    )
    print(f"field saved -> {out} (step={fld['step']}, dx={fld['dx']}, "
          f"cd={res['cd']:.4f}, wall_s={res['wall_s']:.0f}s)")

    dx = fld["dx"]
    ny, nx = fld["rho"].shape
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    u_mag = np.hypot(fld["ux"], fld["uy"])
    vort = fld["vorticity"]
    solid = fld["solid"].astype(bool)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax = axes[0]
    vmax = float(np.percentile(np.abs(vort[~solid]), 99))
    im = ax.contourf(x, y, vort, levels=41, cmap="RdBu_r",
                     vmin=-vmax, vmax=vmax)
    ax.contour(x, y, u_mag, levels=12, colors="k", linewidths=0.4, alpha=0.5)
    ax.set_title("DFG 2D-2, Re=100, D=20 — vorticity $\\omega_z$ (contour) + $|\\mathbf{u}|$ (lines)")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, label="$\\omega_z$")

    ax = axes[1]
    im2 = ax.contourf(x, y, u_mag, levels=41, cmap="viridis")
    ax.set_title("velocity magnitude $|\\mathbf{u}|$")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im2, ax=ax, label="$|\\mathbf{u}|$")
    fig.tight_layout()
    fig.savefig(HERE / "fig1_field.png", dpi=150)
    print("fig1 saved ->", HERE / "fig1_field.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
