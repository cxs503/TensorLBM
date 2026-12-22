#!/usr/bin/env python3
"""Figures for the LBM-FRAZIL-POWERLAW-CHAIN benchmark.

Every number is read from ``runs/lbm_frazil_powerlaw_chain/results.json``
(zero hand-typed values).  Output: ``docs/m34372/figures/*.png``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "runs" / "lbm_frazil_powerlaw_chain" / "results.json"
OUT = ROOT / "docs" / "m34372" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    r = json.loads(RESULTS.read_text())
    pa = r["physical_answer"]
    rows = pa["rows"]
    cv = [row["c_v"] for row in rows]
    mu_r = [row["mu_relative_kd"] for row in rows]
    n_cv = [row["flow_index"] for row in rows]
    vs = [row["settling_velocity_ratio"] for row in rows]
    fc = [row["flow_capacity_ratio"] for row in rows]

    # --- fig 1: mu_eff(c_v) and n(c_v) -----------------------------------
    fig, ax1 = plt.subplots(figsize=(6.4, 4.2), dpi=110)
    ax1.plot(
        cv, mu_r, "o-", color="tab:blue", label=r"$\mu_{\mathrm{eff}}/\mu_w$ (K-D, $\dot\gamma=1$)"
    )
    ax1.set_xlabel(r"ice volume fraction $c_v$ [-]")
    ax1.set_ylabel(r"relative effective viscosity $\mu_{\mathrm{eff}}/\mu_w$ [-]", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_xlim(-0.01, 0.42)
    ax2 = ax1.twinx()
    ax2.plot(cv, n_cv, "s--", color="tab:red", label=r"flow index $n(c_v)$")
    ax2.set_ylabel(r"power-law index $n(c_v)$ [-]", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax2.set_ylim(0.4, 1.05)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center left", fontsize=8)
    ax1.set_title("Frazil slurry: viscosity growth and shear-thinning onset, $c_v: 0 \\to 0.4$")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_mu_eff_and_flow_index.png")
    plt.close(fig)

    # --- fig 2: v_s decay and flow capacity ------------------------------
    fig, ax1 = plt.subplots(figsize=(6.4, 4.2), dpi=110)
    ax1.plot(cv, vs, "o-", color="tab:green", label=r"$v_s(c_v)/v_{s0}$ (Richardson-Zaki)")
    ax1.set_xlabel(r"ice volume fraction $c_v$ [-]")
    ax1.set_ylabel(r"hindered settling ratio $v_s/v_{s0}$ [-]", color="tab:green")
    ax1.tick_params(axis="y", labelcolor="tab:green")
    ax1.set_xlim(-0.01, 0.42)
    ax1.set_ylim(0, 1.05)
    ax2 = ax1.twinx()
    ax2.plot(cv, fc, "s--", color="tab:orange", label=r"$Q(c_v)/Q(0)$ (power-law Poiseuille)")
    ax2.set_ylabel(r"flow capacity ratio $Q/Q_0$ [-]", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    ax1.set_title("Frazil slurry: settling decay and flow-capacity loss, $c_v: 0 \\to 0.4$")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_settling_decay_and_capacity.png")
    plt.close(fig)

    # --- fig 3: LBM vs analytic Poiseuille profiles ----------------------
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=110, sharey=True)
    for ax, case in zip(axes, r["criteria"]["b_poiseuille"]["cases"]):
        n = case["n"]
        ax.plot(
            case["profile_exact"],
            range(len(case["profile_exact"])),
            "-",
            color="0.35",
            label="analytic (Ostwald-de Waele)",
        )
        ax.plot(
            case["profile_num"],
            range(len(case["profile_num"])),
            "o",
            ms=3,
            color="tab:blue",
            label="LBM D2Q9",
        )
        ax.invert_yaxis()
        ax.set_xlabel(r"$u$ [-]")
        ax.set_title(f"$n={n}$  (Q err {case['flow_rate_relative_error']:.2%})")
        if ax is axes[0]:
            ax.set_ylabel("channel position (cells)")
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Power-law Poiseuille: LBM profile vs analytic, $H=24$, $n_x=8$", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_poiseuille_profiles.png", bbox_inches="tight")
    plt.close(fig)

    print("figures written to", OUT)


if __name__ == "__main__":
    sys.exit(main())
