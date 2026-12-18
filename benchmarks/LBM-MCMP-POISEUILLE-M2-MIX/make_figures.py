"""Generate report figures for LBM-MCMP-POISEUILLE-M2-MIX (m33168).

Reads the run record (runs/lbm_mcmp_poiseuille_m2_mix.json) and produces:
  fig1_profiles.png   -- mixture velocity profile vs analytic (both grids,
                          verified half-way and design cell-centre references)
  fig2_interface.png  -- heavy-fraction alpha profile (interface position)
  fig3_convergence.png-- Q_total time series (steady-state check)
All numbers are read from the JSON (zero hand-copy).
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REC_PATH = os.path.join(ROOT, "runs", "lbm_mcmp_poiseuille_m2_mix.json")
OUT_DIR = os.path.join(HERE, "figures")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rec = json.load(open(REC_PATH))
    grids = rec["grids"]

    # ---- Fig 1: velocity profiles ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=False)
    for ax, ny in zip(axes, ("25", "33")):
        g = grids[ny]
        hw = g["reference"]["verified_halfway"]
        cc = g["reference"]["design_cellcentre"]
        y = list(range(int(ny)))
        ax.plot(g["u_profile_mix"], y, "o-", ms=3, lw=1.2, label="SC-MCMP sim (u_mix)")
        ax.plot(hw["profile"], y, "-", lw=1.6, label=f"analytic half-way (H={hw['H']:.0f})")
        ax.plot(
            cc["profile"],
            y,
            "--",
            lw=1.2,
            alpha=0.7,
            label=f"analytic cell-centre (H={cc['H']:.0f}, design)",
        )
        ax.set_title(
            f"ny={ny}: Q_sim={g['got']['Q_total']:.4f}  "
            f"Q_hw={hw['Q_total']:.4f}  Q_cc={cc['Q_total']:.4f}"
        )
        ax.set_xlabel("u_x (lattice units)")
        ax.set_ylabel("row y")
        ax.invert_yaxis()
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "LBM-MCMP-POISEUILLE-M2-MIX: mixture velocity profile vs two-layer Poiseuille", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_profiles.png"), dpi=85)
    plt.close(fig)

    # ---- Fig 2: interface (alpha) profiles ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=False)
    for ax, ny in zip(axes, ("25", "33")):
        g = grids[ny]
        hw = g["reference"]["verified_halfway"]
        y = list(range(int(ny)))
        ax.plot(g["alpha_profile"], y, "o-", ms=3, lw=1.2, label="sim alpha (heavy fraction)")
        ax.axhline(
            hw["h"] + 0.5,
            color="k",
            ls=":",
            lw=1.2,
            label=f"verified interface y={hw['h'] + 0.5:.1f} (h+0.5)",
        )
        ax.axhline(
            cc_h := float(ny) // 2,
            color="r",
            ls=":",
            lw=1.0,
            alpha=0.7,
            label=f"design interface y={cc_h:.1f}",
        )
        ax.set_title(
            f"ny={ny}: y_int={g['interface_crossing']:.3f}  "
            f"pos/H={g['got']['interface_position']:.4f}"
        )
        ax.set_xlabel("alpha (heavy fraction)")
        ax.set_ylabel("row y")
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "LBM-MCMP-POISEUILLE-M2-MIX: interface position (flat, at mid-height)", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_interface.png"), dpi=85)
    plt.close(fig)

    # ---- Fig 3: Q convergence ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=False)
    for ax, ny in zip(axes, ("25", "33")):
        g = grids[ny]
        hw = g["reference"]["verified_halfway"]
        hist = g["history"]
        steps = [h["step"] for h in hist if h.get("finite")]
        q = [h["Q1"] + h["Q2"] for h in hist if h.get("finite")]
        ax.plot(steps, q, "-", lw=1.2, label="Q1+Q2 (per-component sum)")
        ax.axhline(
            hw["Q_total"],
            color="g",
            ls="--",
            lw=1.4,
            label=f"analytic half-way Q={hw['Q_total']:.4f}",
        )
        ax.axhline(
            cc_q := g["reference"]["design_cellcentre"]["Q_total"],
            color="r",
            ls=":",
            lw=1.2,
            label=f"analytic cell-centre Q={cc_q:.4f}",
        )
        ax.set_title(f"ny={ny}: steady={g['steady']}")
        ax.set_xlabel("step")
        ax.set_ylabel("total flow")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("LBM-MCMP-POISEUILLE-M2-MIX: flow-rate convergence", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_convergence.png"), dpi=85)
    plt.close(fig)

    print(f"figures written to {OUT_DIR}")


if __name__ == "__main__":
    main()
