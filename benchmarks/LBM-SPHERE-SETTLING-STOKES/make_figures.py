#!/usr/bin/env python3
"""Generate report figures for LBM-SPHERE-SETTLING-STOKES.

Figures (all numbers from results.json / final_field.npz, zero hand-copy):
  1. fig1_velocity_field.png — |u| mid-plane contour (final field).
  2. fig2_cd_comparison.png  — Cd vs Re: Stokes line (24/Re), Schiller-Naumann,
     and the measured point (Re=111, Cd=1.25) vs the Stokes-regime target
     (Re=0.5, Cd=48). Shows the spec's Re claim is inconsistent with its params.

Usage:
    python3 make_figures.py --results <out>/results.json \
        --field <out>/d20/final_field.npz --out figures/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent


def schiller_naumann_cd(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        default=str(HERE.parent.parent / "runs" / "LBM-SPHERE-SETTLING-STOKES" / "results.json"),
    )
    ap.add_argument(
        "--field",
        default=str(
            HERE.parent.parent / "runs" / "LBM-SPHERE-SETTLING-STOKES" / "d20" / "final_field.npz"
        ),
    )
    ap.add_argument("--out", default=str(HERE / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = json.loads(Path(args.results).read_text())
    case = res["cases"][0]
    got = case["got"]

    # ---- Fig 1: velocity field mid-plane ----
    if Path(args.field).exists():
        d = np.load(args.field)
        ux, uy, uz = d["ux"], d["uy"], d["uz"]
        # mid-plane in x (the flow direction is +x in the sphere frame)
        mid = ux.shape[0] // 2
        u_mag = np.sqrt(ux[mid] ** 2 + uy[mid] ** 2 + uz[mid] ** 2)
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        im = ax.imshow(u_mag, origin="lower", cmap="viridis", aspect="equal")
        ax.set_title(
            f"|u| mid-plane (x={mid}), D={case['D_cells']}, "
            f"u_lb={case['u_lb']:.4f}, Re={got['Re_at_stokes']:.1f}"
        )
        ax.set_xlabel("y (cells)")
        ax.set_ylabel("z (cells)")
        fig.colorbar(im, ax=ax, label="|u| (lattice units)")
        fig.tight_layout()
        fig.savefig(out / "fig1_velocity_field.png", dpi=85)
        plt.close(fig)
        print(f"wrote {out / 'fig1_velocity_field.png'}")

    # ---- Fig 2: Cd vs Re comparison ----
    re_arr = np.logspace(-1, 3, 200)
    cd_stokes = 24.0 / re_arr
    cd_sn = np.array([schiller_naumann_cd(r) for r in re_arr])

    re_meas = got["Re_at_stokes"]
    cd_meas = got["Cd_mem_last30pct"]
    re_claim = 0.5
    cd_claim = 48.0  # Stokes at Re=0.5

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.loglog(re_arr, cd_stokes, "b-", lw=2, label="Stokes  Cd=24/Re")
    ax.loglog(re_arr, cd_sn, "g--", lw=2, label="Schiller-Naumann")
    # spec claim: Re=0.5, Cd=48 (Stokes regime)
    ax.plot([re_claim], [cd_claim], "g^", ms=14, label="spec claim: Re=0.5, Cd=48")
    # measured: Re=111, Cd=1.25 (transition regime)
    ax.plot(
        [re_meas], [cd_meas], "ro", ms=12, label=f"measured: Re={re_meas:.0f}, Cd={cd_meas:.2f}"
    )
    # annotate the inconsistency
    ax.annotate(
        "spec params give Re=111,\nNOT Re=0.5 (g 222x too large)",
        xy=(re_meas, cd_meas),
        xytext=(re_meas / 6, cd_meas * 3),
        arrowprops=dict(arrowstyle="->", color="r"),
        color="r",
        fontsize=9,
    )
    ax.set_xlabel("Reynolds number Re = rho U D / nu")
    ax.set_ylabel("Drag coefficient Cd")
    ax.set_title(
        "Sphere drag: measured point is in the transition regime\n"
        "(spec claims Stokes regime Re=0.5 — inconsistent)"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig2_cd_comparison.png", dpi=85)
    plt.close(fig)
    print(f"wrote {out / 'fig2_cd_comparison.png'}")

    # ---- Fig 3: U_term comparison bar ----
    u_stokes = got["U_stokes_prediction"]
    u_term = got["U_term_quad_scaling"]
    u_spec = 0.001389
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    labels = [
        "Stokes law\n(corrected ref)",
        "Measured U_term\n(quad scaling)",
        "Spec value\n(arithmetic error)",
    ]
    vals = [u_stokes, u_term, u_spec]
    colors = ["tab:blue", "tab:red", "tab:gray"]
    bars = ax.bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.5f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("U_term (lattice units)")
    ax.set_title(
        f"Terminal velocity: measured {u_term:.5f} vs Stokes {u_stokes:.5f}\n"
        f"rel err = {abs(u_term - u_stokes) / u_stokes * 100:.1f}%  (> 5% tol -> FAIL)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig3_uterm_comparison.png", dpi=85)
    plt.close(fig)
    print(f"wrote {out / 'fig3_uterm_comparison.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
