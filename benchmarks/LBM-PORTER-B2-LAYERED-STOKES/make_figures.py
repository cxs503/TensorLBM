"""Generate comparison figures for benchmark LBM-PORTER-B2-LAYERED-STOKES.

Reads the run record (runs/porter_b2_layered_stokes.json) and the analytic
references, and writes:
  * figures/porter_b2_profiles.png   -- simulated vs analytic velocity profiles
  * figures/porter_b2_q_error.png    -- Q_total relative error vs M
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    CS2,
    layered_poiseuille,
    sample_profile,
    layered_reference,
)


def main() -> None:
    with open("runs/porter_b2_layered_stokes.json") as fh:
        rec = json.load(fh)
    ny = rec["case"]["ny"]
    G = rec["case"]["G_x"]
    os.makedirs("figures", exist_ok=True)

    # --- profile comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, r in zip(axes, rec["runs"]):
        M = r["M"]
        nu_lower = r["nu_lower"]
        nu_upper = r["nu_upper"]
        # half-way analytic profile (sampled at lattice rows, y = j - 0.5)
        ref_hw = layered_reference(ny, dict(H=float(ny - 2), h=(ny - 2) / 2.0), G, nu_lower, nu_upper)
        prof = sample_profile(ref_hw, 0.5, ny)
        y = np.arange(ny) - 0.5
        ux = np.array(r["u_profile"])
        ax.plot(y, ux, "o-", ms=3, lw=1, label=f"LBM (Porter, M={M:g})")
        ax.plot(y, prof, "--", lw=1.5, label="analytic two-layer (half-way)")
        ax.set_title(f"M={M:g}  (Q err {r['err_Q_halfway']*100:+.1f}%)")
        ax.set_xlabel("y (wall distance)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("u_x")
    fig.suptitle("LBM-PORTER-B2-LAYERED-STOKES: simulated vs analytic two-layer profile")
    fig.tight_layout()
    fig.savefig("figures/porter_b2_profiles.png", dpi=150)

    # --- Q error vs M ---
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    Ms = [r["M"] for r in rec["runs"]]
    err_hw = [r["err_Q_halfway"] * 100 for r in rec["runs"]]
    err_cc = [r["err_Q_cellcentre"] * 100 for r in rec["runs"]]
    ax2.plot(Ms, err_hw, "o-", label="vs half-way (verified)")
    ax2.plot(Ms, err_cc, "s--", label="vs cell-centre (design)")
    ax2.axhline(10, color="r", ls=":", label="tolerance +10%")
    ax2.axhline(-10, color="r", ls=":")
    ax2.set_xlabel("viscosity ratio M")
    ax2.set_ylabel("Q_total relative error (%)")
    ax2.set_title("Q_total error vs M")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("figures/porter_b2_q_error.png", dpi=150)
    print("figures written")


if __name__ == "__main__":
    main()
