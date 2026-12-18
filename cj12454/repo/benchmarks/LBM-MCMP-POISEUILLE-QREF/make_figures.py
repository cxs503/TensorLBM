"""Generate report figures for LBM-MCMP-POISEUILLE-QREF from the results JSON.

Zero hand-copy: every number comes from runs/mcmp_poiseuille_qref.json.

Usage::

    python benchmarks/LBM-MCMP-POISEUILLE-QREF/make_figures.py \
        --results runs/mcmp_poiseuille_qref.json \
        --outdir benchmarks/LBM-MCMP-POISEUILLE-QREF/figures
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/mcmp_poiseuille_qref.json")
    ap.add_argument("--outdir", default="benchmarks/LBM-MCMP-POISEUILLE-QREF/figures")
    args = ap.parse_args()

    with open(args.results) as fh:
        data = json.load(fh)
    os.makedirs(args.outdir, exist_ok=True)

    # --- Figure 1: mixture velocity profiles, solver vs analytic, both grids ---
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), dpi=110)
    for ax, r in zip(axes, data["results"]):
        ny = r["case"]["ny"]
        y = list(range(ny))
        ax.plot(r["analytic_profile"], y, "k-", lw=1.6, label="analytic (Huang 2011)")
        ax.plot(
            r["u_profile_mix"], y, "o", ms=3.2, mfc="none", mec="tab:red", label="SC-MCMP solver"
        )
        ax.set_xlabel(r"$u_{mix}$ (lattice)")
        ax.set_ylabel("row $y$")
        ax.set_title(f"ny={ny}: Q err {r['rel_error']['Q_total']:.2%}")
        ax.invert_yaxis()
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(alpha=0.3)
    fig.suptitle("Two-layer stratified Poiseuille: mixture velocity profile", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p1 = os.path.join(args.outdir, "fig1_profiles.png")
    fig.savefig(p1)
    plt.close(fig)

    # --- Figure 2: phase fraction (interface) + Q_total time history ---
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), dpi=110)
    for ax, r in zip(axes, data["results"]):
        ny = r["case"]["ny"]
        y = list(range(ny))
        ax.plot(r["alpha_profile"], y, "-", color="tab:blue", lw=1.6, label=r"$\alpha_1$ (heavy)")
        ax.axhline(
            r["case"]["h"], color="k", ls="--", lw=1.0, label=f"analytic h={r['case']['h']:.0f}"
        )
        ax.set_xlabel(r"$\alpha_1$")
        ax.set_ylabel("row $y$")
        ax.set_title(f"ny={ny}: ifc err {r['rel_error']['interface_position']:.2%}")
        ax.invert_yaxis()
        ax.legend(fontsize=7, loc="center right")
        ax.grid(alpha=0.3)
    fig.suptitle("Phase fraction profile (interface position)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p2 = os.path.join(args.outdir, "fig2_interface.png")
    fig.savefig(p2)
    plt.close(fig)

    # --- Figure 3: Q_total convergence history, both grids ---
    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=110)
    for r in data["results"]:
        ny = r["case"]["ny"]
        hist = r["history"]
        steps_h = [h["step"] for h in hist]
        q_h = [h["Q1"] + h["Q2"] for h in hist]
        ax.plot(
            steps_h, q_h, marker="o", ms=3, label=f"ny={ny} (final Q_mix={r['got']['Q_total']:.4f})"
        )
    ax.set_xlabel("step")
    ax.set_ylabel(r"$Q_1+Q_2$ (lattice)")
    ax.set_title("Flow-rate convergence to steady state")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p3 = os.path.join(args.outdir, "fig3_convergence.png")
    fig.savefig(p3)
    plt.close(fig)

    print(json.dumps({"fig1": p1, "fig2": p2, "fig3": p3}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
