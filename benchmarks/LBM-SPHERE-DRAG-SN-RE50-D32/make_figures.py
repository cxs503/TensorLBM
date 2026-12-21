#!/usr/bin/env python3
"""Generate report figures for LBM-SPHERE-DRAG-SN-RE50-D32.

Reads ``results.json`` + ``forces.csv`` + ``final_field.npz`` from the run
directory and writes PNG figures (embedded in the report as base64):

  fig1_cd_convergence.png  — Cd vs step (transient decay + steady window),
                             with the Schiller-Naumann reference line and the
                             last-50% analysis window shaded.
  fig2_velocity_field.png  — mid-plane (z = center) velocity-magnitude
                             contour of the final snapshot (wake structure).
  fig3_cd_comparison.png   — Cd_got vs Cd_ref bar comparison with the 8%
                             tolerance band.

Usage:
    python3 benchmarks/LBM-SPHERE-DRAG-SN-RE50-D32/make_figures.py \
        --run-dir runs/LBM-SPHERE-DRAG-SN-RE50-D32 \
        --fig-dir benchmarks/LBM-SPHERE-DRAG-SN-RE50-D32/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_forces(run_dir: Path):
    import csv

    steps, cd, cl = [], [], []
    with open(run_dir / "forces.csv") as fh:
        rd = csv.DictReader(fh)
        for row in rd:
            steps.append(int(row["step"]))
            cd.append(float(row["cd_total"]))
            cl.append(float(row["cl"]))
    return np.array(steps), np.array(cd), np.array(cl)


def fig_convergence(run_dir: Path, fig_dir: Path, res: dict) -> Path:
    steps, cd, _ = load_forces(run_dir)
    ana = res["analysis"]
    cd_ref = ana["cd_ref"]
    n = len(cd)
    n_win = ana["n_window"]
    win_start = steps[-n_win] if n_win < n else steps[0]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
    ax.plot(steps, cd, lw=0.8, color="#1f77b4", label="Cd (MEM, Ladd 1994)")
    ax.axhline(cd_ref, color="crimson", ls="--", lw=1.4,
               label=f"Schiller-Naumann ref = {cd_ref:.4f}")
    ax.axvspan(win_start, steps[-1], color="orange", alpha=0.15,
               label=f"last-50% window (n={n_win})")
    ax.axhline(cd_ref * 1.08, color="gray", ls=":", lw=0.8)
    ax.axhline(cd_ref * 0.92, color="gray", ls=":", lw=0.8,
               label="±8% tolerance")
    ax.set_xlabel("step")
    ax.set_ylabel("drag coefficient $C_D$")
    ax.set_title(
        f"Sphere drag Re=50, D=32 — Cd convergence\n"
        f"Cd(last50%)={ana['cd_got']:.4f}  "
        f"rel_err={ana['rel_error_pct']:+.2f}%"
    )
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = fig_dir / "fig1_cd_convergence.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_field(run_dir: Path, fig_dir: Path, res: dict, d: int = 16) -> Path | None:
    fp = run_dir / "final_field.npz"
    if not fp.exists():
        return None
    d = np.load(fp)
    rho, ux, uy, uz = d["rho"], d["ux"], d["uy"], d["uz"]
    # arrays are (nz, ny, nx); mid-plane z = center
    nz, ny, nx = ux.shape
    kz = nz // 2
    speed = np.sqrt(ux[kz] ** 2 + uy[kz] ** 2 + uz[kz] ** 2)
    # sphere center in lattice coords: domain center
    cx, cy = nx // 2, ny // 2
    fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
    im = ax.pcolormesh(
        np.arange(nx + 1), np.arange(ny + 1), speed.T,
        shading="auto", cmap="viridis",
    )
    ax.plot([cx], [cy], "r+", ms=14, mew=2, label="sphere center")
    ax.set_xlabel("x (lattice units)")
    ax.set_ylabel("y (lattice units)")
    ax.set_title(
        f"Speed |u|, mid-plane z={kz} — D=16, step 500 (representative)\n"
        f"Re=50, domain {nx}x{ny}x{nz}; benchmark D=32 field not saved "
        f"(run stopped pre-completion)"
    )
    fig.colorbar(im, ax=ax, label="|u| (lattice units)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    out = fig_dir / "fig2_velocity_field.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_comparison(run_dir: Path, fig_dir: Path, res: dict) -> Path:
    ana = res["analysis"]
    cd_ref = ana["cd_ref"]
    cd_got = ana["cd_got"]
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=130)
    bars = ax.bar(
        ["reference\n(Schiller-Naumann)", "LBM D=32\n(MEM Ladd 1994)"],
        [cd_ref, cd_got], color=["#888", "#1f77b4"], width=0.5,
    )
    ax.axhline(cd_ref * 1.08, color="gray", ls=":", lw=1)
    ax.axhline(cd_ref * 0.92, color="gray", ls=":", lw=1,
               label="±8% tolerance band")
    for b, v in zip(bars, [cd_ref, cd_got]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.4f}",
                ha="center", fontsize=9)
    ax.set_ylabel("$C_D$")
    ax.set_title(
        f"Cd comparison, Re=50\nrel_err = {ana['rel_error_pct']:+.2f}%  "
        f"({'PASS' if ana['within_tol'] else 'FAIL'} vs 8%)"
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = fig_dir / "fig3_cd_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--fig-dir", required=True)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    res = json.loads((run_dir / "results.json").read_text())
    outs = [fig_convergence(run_dir, fig_dir, res),
            fig_field(run_dir, fig_dir, res, d=res.get('D_cells', 16)),
            fig_comparison(run_dir, fig_dir, res)]
    for o in outs:
        print(o)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
