#!/usr/bin/env python3
"""Generate figures for the p495w3-n02 report."""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorlbm import free_surface_dispersion as fs
from tensorlbm.interface_layer_law import (
    fit_two_term_law_analytic,
    interface_thickness_analytic,
)

ART = ROOT / "artifacts" / "p495w3_n02_interface_layer"
ART.mkdir(parents=True, exist_ok=True)

M9103_DATA = [
    {"kh": 0.7, "h": 20.0, "c_rel_error": -0.04387, "family": "depth"},
    {"kh": 1.0, "h": 20.0, "c_rel_error": -0.03929, "family": "depth"},
    {"kh": 1.5, "h": 20.0, "c_rel_error": -0.03835, "family": "depth"},
    {"kh": 2.0, "h": 20.0, "c_rel_error": -0.04133, "family": "depth"},
    {"kh": 3.0, "h": 20.0, "c_rel_error": -0.05455, "family": "depth"},
    {"kh": 1.5, "h": 10.0, "c_rel_error": -0.06984, "family": "resolution"},
    {"kh": 1.5, "h": 5.0, "c_rel_error": -0.12790, "family": "resolution"},
]

TAU = 0.51
SIGMA_CAL = 5.5e-4


def main():
    xi = interface_thickness_analytic(TAU, 1.0, SIGMA_CAL, sigma_ref=SIGMA_CAL)
    train = [{"k": r["kh"] / r["h"], "h": r["h"], "c_rel_error": r["c_rel_error"]}
             for r in M9103_DATA if r["h"] != 5.0]
    law = fit_two_term_law_analytic(train, xi)

    # -- Figure 1: two-term law fit ---------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    kh_vals = np.linspace(0.5, 3.5, 100)
    for h, color, label in [(20.0, "tab:blue", "h=20"), (10.0, "tab:orange", "h=10")]:
        err_pred = [law.predict(kh / h, h) * 100 for kh in kh_vals]
        ax.plot(kh_vals, err_pred, color=color, label=f"law, {label}")
    for r in M9103_DATA:
        k = r["kh"] / r["h"]
        marker = "o" if r["h"] == 20 else ("s" if r["h"] == 10 else "^")
        ax.plot(r["kh"], 100 * r["c_rel_error"], marker, color="black", ms=8)
    ax.axhline(-3.0, color="red", ls="--", label="-3% criterion")
    ax.set_xlabel("kh")
    ax.set_ylabel("phase speed error [%]")
    ax.set_title("Two-term law (analytic xi) vs m9103 measurements")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(ART / "fig1_two_term_law_fit.png", dpi=150)
    plt.close(fig)

    # -- Figure 2: error budget decomposition -----------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in M9103_DATA:
        k = r["kh"] / r["h"]
        iface = law.interface_term(k, r["h"]) * 100
        lat = law.lattice_term(k, r["h"]) * 100
        total = (iface + lat)
        x = r["kh"] + (0.05 if r["h"] == 20 else (-0.05 if r["h"] == 10 else 0.0))
        ax.bar(x, iface, width=0.08, color="tab:green", alpha=0.7,
               label="interface" if r["h"] == 20 else None)
        ax.bar(x, lat, bottom=iface, width=0.08, color="tab:red", alpha=0.7,
               label="lattice" if r["h"] == 20 else None)
        ax.plot(x, 100 * r["c_rel_error"], "ko", ms=6)
    ax.axhline(0.0, color="black", lw=0.5)
    ax.set_xlabel("kh")
    ax.set_ylabel("error [%]")
    ax.set_title("Error budget: interface (green) + lattice (red) vs measured (black)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(ART / "fig2_error_budget.png", dpi=150)
    plt.close(fig)

    # -- Figure 3: h=5 holdout prediction ---------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    h_vals = np.linspace(4.0, 22.0, 100)
    k_h5 = 1.5 / 5.0
    err_h5 = [law.predict(1.5 / h, h) * 100 for h in h_vals]
    ax.plot(h_vals, err_h5, "b-", label="two-term law (analytic xi)")
    for r in M9103_DATA:
        if r["kh"] == 1.5:
            ax.plot(r["h"], 100 * r["c_rel_error"], "ko", ms=10,
                    label=f"measured h={r['h']:.0f}" if r["h"] != 5 else "measured h=5 (holdout)")
    ax.axhline(-3.0, color="red", ls="--", label="-3% criterion")
    ax.set_xlabel("h [cells]")
    ax.set_ylabel("phase speed error [%] at kh=1.5")
    ax.set_title("Holdout: h=5 prediction vs measurement")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(ART / "fig3_h5_holdout.png", dpi=150)
    plt.close(fig)

    # -- Figure 4: L1(kh) lever arm ---------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    kh_vals = np.linspace(0.1, 5.0, 200)
    L1 = [kh / math.sinh(2 * kh) for kh in kh_vals]
    ax.plot(kh_vals, L1, "b-", lw=2)
    for kh in [0.7, 1.0, 1.5, 2.0, 3.0]:
        ax.plot(kh, kh / math.sinh(2 * kh), "ko", ms=6)
        ax.annotate(f"kh={kh}", (kh, kh / math.sinh(2 * kh)),
                   textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("kh")
    ax.set_ylabel("L1(kh) = kh/sinh(2kh)")
    ax.set_title("Depth sensitivity lever arm")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(ART / "fig4_L1_lever_arm.png", dpi=150)
    plt.close(fig)

    print(f"Figures saved to {ART}")


if __name__ == "__main__":
    main()
