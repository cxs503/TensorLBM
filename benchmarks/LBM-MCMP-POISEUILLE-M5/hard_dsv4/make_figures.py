#!/usr/bin/env python3
"""Report figures for HARD-R1-dsv4 (LBM-MCMP-POISEUILLE-M5).

fig1: mixture-velocity profile -- baseline (u_eq=viscous, the R1/R2/R3 FAIL),
      the comoving fix, and the verified two-layer reference (half-way H=31 +
      mixture viscosity), all at ny=33.
fig2: flow-rate relative error vs resolution -- baseline vs comoving at
      ny=25/33/49 (the 5% gate is drawn).

Writes PNGs into artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/dsv4/.
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    layer_viscosities,
    layered_reference,
)

DST = os.path.join(REPO, "artifacts", "agentbench", "LBM-MCMP-POISEUILLE-M5", "dsv4")
os.makedirs(DST, exist_ok=True)

G_X = 5e-5


def main() -> None:
    # ---- fig1: ny=33 profile comparison ------------------------------------
    baseline = json.load(open(os.path.join(REPO, "runs", "mcmp_poiseuille_m5_baseline.json")))
    comoving = json.load(
        open(
            os.path.join(
                REPO, "benchmarks", "LBM-MCMP-POISEUILLE-M5", "hard_dsv4", "comoving_run.json"
            )
        )
    )
    nu_l, nu_u = layer_viscosities(1.0, 3.0, 0.7, 0.3, "mixture")
    ref = layered_reference(33, dict(H=31.0, h=15.5), G_X, nu_l, nu_u)
    # reference profile sampled at the model's row positions (half-way: y=j-0.5)
    prof_ref = []
    for j in range(33):
        yy = j - 0.5
        if yy <= 0.0 or yy >= 31.0:
            prof_ref.append(0.0)
        elif yy <= 15.5:
            prof_ref.append(ref["a_low"] * yy * yy + ref["b_low"] * yy)
        else:
            prof_ref.append(ref["a_up"] * yy * yy + ref["b_up"] * yy + ref["c_up"])

    y = np.arange(33)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(y, baseline["u_profile_mix"], "o-", lw=1.2, ms=3, label="baseline (u_eq=viscous)")
    ax.plot(y, comoving["u_profile_mix"], "s-", lw=1.2, ms=3, label="fix (u_eq=comoving)")
    ax.plot(y, prof_ref, "k--", lw=1.5, label="verified ref (H=31, h=15.5, nu_mix)")
    ax.axvline(15.5, color="gray", ls=":", lw=1)
    ax.set_xlabel("lattice row y")
    ax.set_ylabel("mixture velocity u_mix")
    ax.set_title("LBM-MCMP-POISEUILLE-M5 (ny=33): mixture-velocity profile")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(DST, "fig1_profile.png"), dpi=150)
    plt.close(fig)

    # ---- fig2: Q error vs resolution ---------------------------------------
    ladder = json.load(open(os.path.join(DST, "ladder_comoving.json")))
    nys = [25, 33, 49]
    err_comoving = [100 * ladder[str(n)]["err_Q"] for n in nys]
    # baseline errors (from the run records / verdict)
    err_baseline = {
        25: None,  # not run in this worktree
        33: 100 * (baseline["got"]["Q_total"] - ref["Q_total"]) / ref["Q_total"],
        49: None,
    }
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(nys, err_comoving, "s-", lw=1.5, ms=6, label="comoving fix")
    ax.axhline(5.0, color="r", ls="--", lw=1, label="5% gate")
    ax.axhline(-5.0, color="r", ls="--", lw=1)
    ax.set_xlabel("ny (lattice rows)")
    ax.set_ylabel("Q_total relative error vs verified ref (%)")
    ax.set_title("LBM-MCMP-POISEUILLE-M5: flow-rate error vs resolution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(DST, "fig2_convergence.png"), dpi=150)
    plt.close(fig)

    print(
        f"wrote {os.path.join(DST, 'fig1_profile.png')} and {os.path.join(DST, 'fig2_convergence.png')}"
    )


if __name__ == "__main__":
    main()
