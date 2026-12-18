#!/usr/bin/env python3
"""Generate audit figure for LBM-CH-DISPERSION-SINGLE-MODE (m29948).

Shows: (1) simulated omega_sim vs the continuum and discrete 5-point-Laplacian
dispersions; (2) the k_c_sim vs both references; (3) the prefactor-free-ratio
sensitivity (Gamma/tau_g dependence) that falsifies the spec's ref[1].
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
r1 = json.load(open(REPO / "runs/ch_dispersion_single_mode/results.json"))  # G=0.5, tg=1.0
r2 = json.load(open(REPO / "runs/ch_dispersion_gamma1/results.json"))  # G=1.0, tg=0.7887

A, kappa = 0.075, 0.0375
kc_cont = math.sqrt(A / kappa)  # 1.4142
kc_disc = math.pi / 2.0  # 1.5708
G1, tg1 = 0.5, 1.0
G2, tg2 = 1.0, 1.0 / (3.0 - math.sqrt(3.0))

ks = np.linspace(0.2, 1.7, 300)


def omega_cont(k, G, tg):
    return G * (tg - 0.5) * k**2 * (A - kappa * k**2)


def omega_disc(k, G, tg):
    return G * (tg - 0.5) * (4 * np.sin(k / 2) ** 2) * (A - kappa * (4 * np.sin(k / 2) ** 2))


fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# --- panel 1: omega(k) vs both references (spec params) ---
ax = axes[0]
ax.plot(ks, omega_cont(ks, G1, tg1), "k-", lw=1.5, label="continuum $\\omega=C k^2(A-\\kappa k^2)$")
ax.plot(
    ks,
    omega_disc(ks, G1, tg1),
    "b--",
    lw=1.5,
    label="discrete $\\omega=C\\,4\\sin^2(k/2)(A-\\kappa\\,4\\sin^2(k/2))$",
)
for row in r1["got"]["ratios"]:
    if row["m"] == 16:
        continue
    ax.plot(
        row["k"], row["omega_sim"], "ro", ms=5, label="sim $\\omega_{sim}$" if row["m"] == 4 else ""
    )
ax.axvline(kc_cont, color="k", ls=":", lw=1, label=f"$k_c^{{cont}}$={kc_cont:.4f}")
ax.axvline(kc_disc, color="b", ls=":", lw=1, label=f"$k_c^{{disc}}$={kc_disc:.4f}")
ax.axvline(
    r1["got"]["k_c_sim"], color="r", ls=":", lw=1, label=f"$k_c^{{sim}}$={r1['got']['k_c_sim']:.4f}"
)
ax.set_xlabel("k (1/lattice cell)")
ax.set_ylabel("$\\omega$")
ax.set_title("(a) $\\omega_{sim}$ vs continuum & discrete dispersion\n(G=0.5, $\\tau_g$=1.0, N=64)")
ax.legend(fontsize=7, loc="upper right")
ax.set_ylim(-0.012, 0.012)

# --- panel 2: prefactor-free ratio sensitivity ---
ax = axes[1]
for row in r1["got"]["ratios"]:
    if row["m"] == 16:
        continue
    ax.plot(
        row["k"], row["ratio"], "ro", ms=5, label="G=0.5,$\\tau_g$=1.0" if row["m"] == 4 else ""
    )
for row in r2["got"]["ratios"]:
    if row["m"] == 16:
        continue
    ax.plot(
        row["k"], row["ratio"], "bs", ms=5, label="G=1.0,$\\tau_g$=0.7887" if row["m"] == 4 else ""
    )
ax.axhline(1.0, color="k", lw=1, label="ref = 1.0")
ax.axhspan(0.95, 1.05, color="gray", alpha=0.2, label="±5% tol")
ax.set_xlabel("k (1/lattice cell)")
ax.set_ylabel("$\\omega_{sim}/\\omega_{discrete}$")
ax.set_title(
    "(b) 'prefactor-free' ratio is NOT independent\nof G and $\\tau_g$ (spec ref[1] falsified)"
)
ax.legend(fontsize=7, loc="upper left")
ax.set_ylim(0.9, 1.5)

# --- panel 3: k_c error bars ---
ax = axes[2]
labels = ["$k_c^{sim}$ vs\ncontinuum (spec)", "$k_c^{sim}$ vs\ndiscrete (m29936)"]
vals = [
    abs(r1["got"]["k_c_sim"] - kc_cont) / kc_cont,
    abs(r1["got"]["k_c_sim"] - kc_disc) / kc_disc,
]
colors = ["r", "b"]
bars = ax.bar(labels, [v * 100 for v in vals], color=colors, width=0.5)
ax.axhline(5.0, color="k", ls="--", lw=1.5, label="5% tolerance")
for b, v in zip(bars, vals):
    ax.text(
        b.get_x() + b.get_width() / 2,
        b.get_height() + 0.3,
        f"{v * 100:.2f}%",
        ha="center",
        fontsize=10,
    )
ax.set_ylabel("rel. error (%)")
ax.set_title("(c) k_c acceptance vs spec & m29936 refs")
ax.legend(fontsize=8)
ax.set_ylim(0, 13)

fig.tight_layout()
out = REPO / "benchmarks/LBM-CH-DISPERSION-SINGLE-MODE/figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig_audit_m29948.png", dpi=140, bbox_inches="tight")
print("saved", out / "fig_audit_m29948.png")
