#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE400 — report figure generator.

Produces two PNGs (matplotlib, Agg):
  fig1_cd_history.png  : window-mean Cd time series for both arms vs the
                          Schiller-Naumann reference (comparison curve).
  fig2_velocity.png    : mid-plane velocity-magnitude contour of the final D=20
                          field (field cloud map), sphere mask overlaid.

Usage:
    python3 benchmarks/LBM-SPHERE-DRAG-SN-RE400/make_figures.py \
        --d16 runs/re400_d16.json --d20 runs/re400_d20.json \
        --field runs/re400_d20_field.pt --outdir benchmarks/LBM-SPHERE-DRAG-SN-RE400/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def cd_ref_schiller_naumann(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def load_arm(path: str, tag: str) -> dict:
    with open(path) as fh:
        data = json.load(fh)
    return data["arms"][tag] if "arms" in data else data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--d16", required=True)
    ap.add_argument("--d20", required=True)
    ap.add_argument("--field", default=None, help="D=20 final field .pt (optional)")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    a16 = load_arm(args.d16, "D16")
    a20 = load_arm(args.d20, "D20")
    ref = cd_ref_schiller_naumann(400.0)

    # ---- Figure 1: Cd history vs reference ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for arm, label, color in (
        (a16, "D=16 (Re=400)", "tab:blue"),
        (a20, "D=20 (Re=400)", "tab:red"),
    ):
        h = arm["history"]
        steps = [e["step"] for e in h]
        cds = [e["cd"] for e in h]
        ax.plot(steps, cds, color=color, alpha=0.35, lw=0.8, label=f"{label} raw")
        # moving window mean (last 25% window width)
        n_win = max(1, int(round(len(h) * 0.25)))
        if len(h) >= n_win:
            win_steps = steps[-n_win:]
            win_cds = cds[-n_win:]
            ax.plot(win_steps, win_cds, color=color, lw=2.0, label=f"{label} last-25% window")
            ax.axhline(np.mean(win_cds), color=color, ls=":", lw=1.2)
            ax.annotate(
                f"mean={np.mean(win_cds):.4f}",
                xy=(win_steps[-1], np.mean(win_cds)),
                xytext=(8, 0),
                textcoords="offset points",
                color=color,
                fontsize=9,
            )
    ax.axhline(ref, color="k", ls="--", lw=1.5, label=f"Schiller-Naumann Cd(400)={ref:.4f}")
    ax.set_xlabel("timestep")
    ax.set_ylabel("Cd (wet-node momentum exchange)")
    ax.set_title("Sphere drag Re=400: Cd history vs Schiller-Naumann (D=16 / D=20 grid pair)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "fig1_cd_history.png", dpi=130)
    plt.close(fig)
    print(f"wrote {outdir / 'fig1_cd_history.png'}")

    # ---- Figure 2: velocity magnitude contour (mid-plane) ----
    if args.field:
        import torch

        fld = torch.load(args.field, map_location="cpu")
        ux, uy, uz = fld["ux"].numpy(), fld["uy"].numpy(), fld["uz"].numpy()
        solid = fld["solid"].numpy()
        speed = np.sqrt(ux**2 + uy**2 + uz**2)
        nz, ny, nx = speed.shape
        mid = ny // 2
        # plot in (x, z) plane at y=mid; mask solid
        v = speed[mid, :, :].T  # (nz, nx) -> rows=z, cols=x
        vs = v.copy()
        vs[solid[mid, :, :].T] = np.nan
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.pcolormesh(
            np.arange(nx + 1), np.arange(nz + 1), vs, shading="nearest", cmap="viridis"
        )
        ax.set_xlabel("x (lattice units)")
        ax.set_ylabel("z (lattice units)")
        ax.set_title(f"Mid-plane (y={mid}) |u| — D={fld.get('D')} Re={fld.get('Re')} final field")
        fig.colorbar(im, ax=ax, label="|u| (lattice units)")
        ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(outdir / "fig2_velocity.png", dpi=130)
        plt.close(fig)
        print(f"wrote {outdir / 'fig2_velocity.png'}")
    else:
        print("no --field given; skipped velocity contour")


if __name__ == "__main__":
    main()
