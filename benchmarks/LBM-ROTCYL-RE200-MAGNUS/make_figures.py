#!/usr/bin/env python3
"""LBM-ROTCYL-RE200-MAGNUS — report figures.

Generates:
  fig1  vorticity field snapshot around the rotating cylinder (alpha=1, D=32,
        clockwise rotation -> positive lift), from a short local run.
  fig2  Cl(t) post-warmup window for alpha=1 (unsteady, shedding) and
        alpha=2 (steady, shedding suppressed), with the Mittal & Kumar
        reference lines (Cl=2.1 / 4.2) — data from the cluster run's
        forces.csv (zero-hand-copy: all numbers read from JSON/CSV).

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-ROTCYL-RE200-MAGNUS/make_figures.py \
        --results runs/LBM-ROTCYL-RE200-MAGNUS/results.json \
        --out runs/LBM-ROTCYL-RE200-MAGNUS/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tensorlbm import (
    RotatingCylinderConfig,
    apply_simple_channel_boundaries,
    collide_mrt,
    compute_boundary_mask,
    cylinder_mask,
    link_based_force,
    make_channel_wall_mask,
    moving_wall_bounce_back,
    rotating_wall_velocity,
    stream,
)
from tensorlbm.d2q9 import equilibrium, macroscopic


def field_snapshot(
    *,
    nx: int,
    ny: int,
    radius: float,
    u_in: float,
    re: float,
    alpha: float,
    steps: int,
    threads: int,
) -> dict:
    """Short run replicating the rotating_cylinder loop; returns the final
    macroscopic field (ux, uy, rho) plus the Cl series."""
    torch.set_num_threads(threads)
    device = torch.device("cpu")
    cx_obs, cy_obs = nx * 0.25, ny * 0.5
    obstacle = cylinder_mask(nx, ny, cx_obs, cy_obs, radius, device=device)
    wall_mask = make_channel_wall_mask(ny, nx, obstacle, device=device)
    boundary = compute_boundary_mask(obstacle)
    omega = alpha * u_in / radius
    ux_w, uy_w = rotating_wall_velocity(obstacle, cx_obs, cy_obs, omega)

    rho0 = torch.ones((ny, nx), device=device)
    ux0 = torch.full((ny, nx), u_in, device=device)
    uy0 = torch.zeros((ny, nx), device=device)
    ux0[obstacle] = 0.0
    f = equilibrium(rho0, ux0, uy0, device=device)

    diameter = 2.0 * radius
    dyn_pressure = 0.5 * u_in**2 * diameter
    nu = u_in * diameter / re
    tau = 3.0 * nu + 0.5

    cl_series = []
    for step in range(1, steps + 1):
        f = collide_mrt(f, tau=tau)
        f = stream(f)
        fx, fy = link_based_force(f, obstacle)
        f = apply_simple_channel_boundaries(
            f,
            u_in=u_in,
            wall_mask=wall_mask,
            obstacle_mask=torch.zeros_like(obstacle),
        )
        f = moving_wall_bounce_back(f, obstacle, ux_w, uy_w, boundary_mask=boundary)
        cl = float(fy.item()) / dyn_pressure
        cl_series.append(cl)

    rho, ux, uy = macroscopic(f)
    # central-difference vorticity on the interior grid (ny-2, nx-2)
    vort = (uy[1:-1, 2:] - uy[1:-1, :-2]) - (ux[2:, 1:-1] - ux[:-2, 1:-1])
    return {
        "ux": ux.numpy().astype(np.float32),
        "uy": uy.numpy().astype(np.float32),
        "rho": rho.numpy().astype(np.float32),
        "vort": vort.numpy().astype(np.float32),
        "cl_series": np.array(cl_series, dtype=np.float64),
        "obstacle": obstacle.numpy(),
        "tau": tau,
        "nu": nu,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*",
                    default=["runs/LBM-ROTCYL-RE200-MAGNUS/case_a1_r16.json",
                             "runs/LBM-ROTCYL-RE200-MAGNUS/case_a1_r12.json",
                             "runs/LBM-ROTCYL-RE200-MAGNUS/case_a2_r16.json",
                             "runs/LBM-ROTCYL-RE200-MAGNUS/case_a2_r12.json"])
    ap.add_argument("--out", default="runs/LBM-ROTCYL-RE200-MAGNUS/figures")
    ap.add_argument("--nx", type=int, default=600)
    ap.add_argument("--ny", type=int, default=180)
    ap.add_argument("--radius", type=float, default=16.0)
    ap.add_argument("--u-in", type=float, default=0.05)
    ap.add_argument("--re", type=float, default=200.0)
    ap.add_argument("--snap-steps", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- fig1: vorticity field snapshot (alpha=1, D=32, CW -> positive lift)
    snap = field_snapshot(
        nx=args.nx,
        ny=args.ny,
        radius=args.radius,
        u_in=args.u_in,
        re=args.re,
        alpha=1.0,
        steps=args.snap_steps,
        threads=args.threads,
    )
    fig, ax = plt.subplots(figsize=(11, 3.6))
    vmin, vmax = -0.02, 0.02
    im = ax.imshow(
        snap["vort"],
        origin="lower",
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
        extent=[0, args.nx, 0, args.ny],
        aspect="auto",
    )
    ax.contour(
        snap["obstacle"],
        levels=[0.5],
        colors="k",
        linewidths=1.5,
        extent=[0, args.nx, 0, args.ny],
    )
    ax.set_xlabel("x (lattice)")
    ax.set_ylabel("y (lattice)")
    ax.set_title(
        f"Vorticity field, rotating cylinder Re=200, $\\alpha$=1, D={2*args.radius:g} "
        f"(CW, $\\tau$={snap['tau']:.3f}, {args.snap_steps} steps)"
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label(r"$\omega_z$")
    fig.tight_layout()
    fig1 = out_dir / "fig1_vorticity_alpha1.png"
    fig.savefig(fig1, dpi=150)
    plt.close(fig)

    # ---- fig2: Cl(t) comparison (from the 4 per-case cluster runs)
    fig2 = out_dir / "fig2_cl_timeseries.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    ref_lines = {}
    plotted = 0
    for cp in args.cases:
        cpath = Path(cp)
        if not cpath.exists():
            continue
        cdata = json.loads(cpath.read_text())
        for qty, val in cdata.get("ref", {}).items():
            ref_lines[qty] = val
        for art in cdata.get("artifacts", []):
            p = Path(art)
            if not p.is_dir():
                continue
            fc = p / "forces.csv"
            if not fc.exists():
                continue
            meta = p / "run_metadata.json"
            if not meta.exists():
                continue
            m = json.loads(open(meta).read())
            alpha = abs(float(m.get("spin_ratio", 0.0)))
            radius = float(m.get("radius", 0.0))
            forces = np.loadtxt(fc, delimiter=",", skiprows=1)
            steps_arr = forces[:, 0].astype(int)
            cl = forces[:, 1]
            warmup = 6000
            win = (steps_arr >= warmup) & (steps_arr <= 26000)
            label = f"$\\alpha$={alpha:g} (D={2*radius:g})"
            ax.plot(steps_arr[win], cl[win], lw=0.8, label=label)
            plotted += 1
    for qty, val in ref_lines.items():
        if "alpha1" in qty:
            ax.axhline(val, color="tab:red", ls="--", lw=1.2,
                        label=f"ref $\\alpha$=1: Cl={val:g}")
        elif "alpha2" in qty:
            ax.axhline(val, color="tab:blue", ls="--", lw=1.2,
                        label=f"ref $\\alpha$=2: Cl={val:g}")
    ax.set_xlabel("step")
    ax.set_ylabel(r"$C_l$")
    ax.set_title("Lift coefficient, post-warmup window (cluster run)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig2, dpi=150)
    plt.close(fig)
    print(f"wrote {fig2} ({plotted} series)")

    print(f"wrote {fig1}")
    print("figures:", [str(fig1), str(fig2)])


if __name__ == "__main__":
    main()
