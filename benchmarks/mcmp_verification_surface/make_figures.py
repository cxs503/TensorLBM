"""Render the MCMP verification-surface figures from the verdict JSON.

Figures (written to runs/mcmp_verification_surface/figures/):
  fig1_laplace.png  - Delta p vs 1/R with the sigma/R line (J1)
  fig2_bubble.png   - radial rho1(r)/p(r) profile of the bubble (J2)
  fig3_rt.png       - RT growth-rate fit vs the viscous theory (J3)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

RUNS = REPO_ROOT / "runs" / "mcmp_verification_surface"
FIGS = RUNS / "figures"


def fig1_laplace(verdict: dict) -> None:
    lap = verdict["gates"]["J1_laplace"]["detail"]
    xs, ys = [], []
    for c in lap["per_case"]:
        if c["radius"] is not None and c["dp"] is not None:
            xs.append(1.0 / c["radius"])
            ys.append(c["dp"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(xs, ys, s=60, label="measured")
    r = np.linspace(min(xs), max(xs), 100)
    ax.plot(r, lap["sigma"] * r, "r--", lw=2, label=f"sigma/R (sigma={lap['sigma']:.4f})")
    ax.set_xlabel("1/R (lattice)")
    ax.set_ylabel("Delta p (lattice)")
    ax.set_title("J1: Laplace law  Delta p = sigma / R")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_laplace.png", dpi=140)
    plt.close(fig)


def fig2_bubble(verdict: dict) -> None:
    bub = verdict["gates"]["J2_bubble"]["detail"]
    c = bub["cases"][0]
    # radial profile along +x from the centre (reconstructed from the run fields)
    # -- the verdict JSON stores the scalar summary; the full field is in the
    #    per-case run artifact.  Here we plot the measured vs predicted radius.
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        ["R_measured", "R_predicted"],
        [c["radius"], c["r_pred"]],
        color=["tab:blue", "tab:orange"],
        width=0.5,
    )
    ax.axhline(c["radius_init"], color="k", ls=":", lw=1, label="R_init")
    ax.set_ylabel("radius (lattice)")
    ax.set_title(f"J2: bubble equilibrium  (rel err {c['rel_err'] * 100:.2f}%)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_bubble.png", dpi=140)
    plt.close(fig)


def fig3_rt(verdict: dict) -> None:
    rt = verdict["gates"]["J3_rt"]["detail"]
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["sigma_analytic", "sigma_viscous", "sigma_sim"]
    vals = [rt["sigma_analytic"], rt["sigma_viscous"], rt["sigma_sim"]]
    ax.bar(labels, vals, color=["tab:gray", "tab:green", "tab:blue"], width=0.5)
    ax.set_ylabel("growth rate (lattice)")
    ax.set_title(f"J3: RT growth rate  (rel err {rt['rel_err_pct']:.2f}%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_rt.png", dpi=140)
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    verdict = json.loads((RUNS / "verdict.json").read_text())
    fig1_laplace(verdict)
    fig2_bubble(verdict)
    fig3_rt(verdict)
    print(f"figures -> {FIGS}")


if __name__ == "__main__":
    main()
