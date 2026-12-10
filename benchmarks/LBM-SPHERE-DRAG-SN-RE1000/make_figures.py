#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-RE1000 — figure generator (verdict/report figures).

Reads a run result JSON (with optional 'history') and produces:
  * figures/cd_vs_step.png      — Cd vs lattice-step convergence curve
                                   (window-mean + reference + 8% band)
  * figures/got_vs_ref.png      — bar comparison: got vs Schiller-Naumann ref
                                   with the 8% tolerance band

Usage:
    python3 benchmarks/LBM-SPHERE-DRAG-SN-RE1000/make_figures.py \
        --result runs/sphere_drag_sn_re1000_d24_lowmach.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True, help="run result JSON (with optional history)")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()

    d = json.load(open(args.result))
    outdir = Path(__file__).parent / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    cd = d.get("Cd")
    cd_ref = d.get("Cd_ref")
    tol = d.get("within_tol") is not None and 0.08 or 0.08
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
        ax.set_title(f"LBM-SPHERE-DRAG-SN-RE1000 — Cd convergence (Re={d.get('re_eff'):.0f})")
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
            f"LBM-SPHERE-DRAG-SN-RE1000 — got vs ref\n"
            f"rel_err={rel * 100:+.2f}%  ({'PASS' if abs(rel) <= tol else 'FAIL'})"
        )
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "got_vs_ref.png", dpi=150)
        plt.close(fig)
        print("wrote", outdir / "got_vs_ref.png")


if __name__ == "__main__":
    main()
