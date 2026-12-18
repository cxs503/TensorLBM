#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE200 — figure generator (verdict/report figures).

Reads a run result JSON (with optional 'history') and produces:
  * figures/cd_vs_step.png      — Cd vs lattice-step convergence curve
                                   (window-mean + reference + 8% band)
  * figures/got_vs_ref.png      — bar comparison: got vs Schiller-Naumann ref
                                   with the 8% tolerance band
  * figures/wake_contour.png    — streamwise-velocity (ux) contour in the
                                   mid-plane through the sphere (wake), from
                                   an optional --save-field .npz snapshot

Usage:
    python3 benchmarks/LBM-SPHERE-DRAG-SN-RE200/make_figures.py \
        --result runs/sphere_drag_sn_re200_d24.json \
        [--field runs/sphere_drag_sn_re200_d16_field.npz]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True, help="run result JSON (with optional history)")
    ap.add_argument("--field", default=None, help="optional field-snapshot .npz (wake contour)")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()

    d = json.load(open(args.result))
    outdir = Path(__file__).parent / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    cd = d.get("Cd")
    cd_ref = d.get("Cd_ref")
    tol = 0.08
    rel = d.get("rel_error")
    hist = d.get("history", [])

    # ---- fig 1: Cd vs step (if history present) ----
    if hist:
        steps = [h["step"] for h in hist]
        cds = [h["cd"] for h in hist]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(
            steps,
            cds,
            "-",
            color="#1f77b4",
            lw=1.2,
            label=f"instantaneous Cd (D={d.get('D')}, u={d.get('u_in'):.3f})",
        )
        if cd is not None and not math.isnan(cd):
            ax.axhline(cd, color="#d62728", lw=1.6, ls="--", label=f"window-mean Cd={cd:.4f}")
        if cd_ref is not None:
            ax.axhline(cd_ref, color="#2ca02c", lw=1.6, label=f"Schiller-Naumann ref={cd_ref:.4f}")
            ax.axhspan(
                cd_ref * (1 - tol),
                cd_ref * (1 + tol),
                color="#2ca02c",
                alpha=0.12,
                label=f"±{tol * 100:.0f}% band",
            )
        ax.set_xlabel("lattice step")
        ax.set_ylabel("Cd (drag coefficient)")
        ax.set_title(f"LBM-SPHERE-DRAG-SN-RE200 — Cd convergence (Re={d.get('re_eff'):.0f})")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "cd_vs_step.png", dpi=150)
        plt.close(fig)
        print("wrote", outdir / "cd_vs_step.png")

    # ---- fig 2: got vs ref bar ----
    if cd is not None and not math.isnan(cd) and cd_ref is not None:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        bars = ax.bar(
            ["LBM (got)", "Schiller-Naumann (ref)"],
            [cd, cd_ref],
            color=["#d62728", "#2ca02c"],
            width=0.55,
        )
        for b, v in zip(bars, [cd, cd_ref]):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:.4f}", ha="center", fontsize=10)
        ax.axhspan(
            cd_ref * (1 - tol),
            cd_ref * (1 + tol),
            color="#2ca02c",
            alpha=0.15,
            label=f"±{tol * 100:.0f}% tolerance",
        )
        ax.set_ylabel("Cd (drag coefficient)")
        ax.set_title(
            f"LBM-SPHERE-DRAG-SN-RE200 — got vs ref\n"
            f"rel_err={rel * 100:+.2f}%  ({'PASS' if abs(rel) <= tol else 'FAIL'})"
        )
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "got_vs_ref.png", dpi=150)
        plt.close(fig)
        print("wrote", outdir / "got_vs_ref.png")

    # ---- fig 3: wake contour (if field snapshot provided) ----
    if args.field:
        fld = np.load(args.field)
        ux = fld["ux"]  # (nz, ny, nx)
        solid = fld["solid"]
        u_in = float(fld["u_in"])
        D = int(fld["D"])
        nz, ny, nx = ux.shape
        # mid-plane through the sphere centre: z = nz//2 (lateral), y = ny//2
        # -> x-z plane (streamwise x, vertical z) at the mid-y.
        plane = ux[nz // 2, :, :]  # (ny, nx): y (vertical) vs x (streamwise)
        solid_plane = solid[nz // 2, :, :]
        fig, ax = plt.subplots(figsize=(8, 3.5))
        im = ax.imshow(
            plane.T,
            origin="lower",
            aspect="auto",
            cmap="RdBu_r",
            vmin=-0.2 * u_in,
            vmax=1.4 * u_in,
            extent=[0, ny, 0, nx],
        )
        # overlay the sphere cross-section (solid mask)
        ax.contour(
            solid_plane.T,
            levels=[0.5],
            colors="k",
            linewidths=1.5,
            extent=[0, ny, 0, nx],
        )
        ax.set_xlabel("y (lateral, cells)")
        ax.set_ylabel("x (streamwise, cells)")
        ax.set_title(
            f"LBM-SPHERE-DRAG-SN-RE200 — streamwise velocity ux/u_in in mid-plane\n"
            f"(D={D}, Re=200, u_in={u_in:.3f}; sphere cross-section in black)"
        )
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("ux (lattice units)")
        fig.tight_layout()
        fig.savefig(outdir / "wake_contour.png", dpi=150)
        plt.close(fig)
        print("wrote", outdir / "wake_contour.png")


if __name__ == "__main__":
    main()
