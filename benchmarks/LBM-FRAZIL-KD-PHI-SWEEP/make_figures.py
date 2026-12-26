#!/usr/bin/env python3
"""Generate figures for LBM-FRAZIL-KD-PHI-SWEEP benchmark.

Two panels:
1. mu_r(phi): LBM-measured (flow-field inversion) vs Krieger-Dougherty
   analytic reference, with the Einstein dilute limit marked.
2. Solver validation: LBM channel velocity profile vs the exact
   Ostwald-de Waele solution for a representative phi (0.2).
"""

import json

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
results_path = ROOT / "runs" / "frazil_kd_phi_sweep" / "results.json"
fig_path = ROOT / "figures" / "frazil_kd_phi_sweep.png"

with open(results_path) as f:
    data = json.load(f)

phis = [r["phi"] for r in data["results"]]
mu_rs = [r["mu_r"] for r in data["results"]]
refs = [r["ref"] for r in data["results"]]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

# --- Panel 1: mu_r vs phi (LBM-measured vs K-D reference) ---
ax1.plot(
    phis,
    mu_rs,
    "o-",
    label="LBM-measured $\mu_r$ (flow-field inversion)",
    color="blue",
    linewidth=1.8,
)
ax1.plot(phis, refs, "s--", label="Krieger-Dougherty (1959) reference", color="red", alpha=0.8)
# Einstein dilute limit
ein_phis = [0.01, 0.02]
ein_mu = [1.0 + 2.5 * p for p in ein_phis]
ax1.plot(ein_phis, ein_mu, "^", label="Einstein (1906) $1+2.5\phi$", color="green", markersize=9)
ax1.set_xlabel("Volume Fraction $\phi$")
ax1.set_ylabel("Relative Viscosity $\mu_r$")
ax1.set_title("Frazil Suspension Effective Viscosity\nvs Krieger-Dougherty (LBM solver chain)")
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

# --- Panel 2: LBM profile vs exact solution (representative phi) ---
# The profile is stored in results.json by run.py (no solver re-run needed).
pc = data.get("profile_check")
if pc is None:
    raise SystemExit("results.json has no profile_check; re-run run.py first")
y = np.array(pc["y"])
u_num = np.array(pc["u_lbm"])
u_exact = np.array(pc["u_exact"])
ax2.plot(y, u_num, "o-", label=f"LBM profile ($\phi$={pc['phi']})", color="blue")
ax2.plot(y, u_exact, "s--", label="Exact Ostwald-de Waele", color="red", alpha=0.8)
ax2.set_xlabel("Wall-normal coordinate $y$ (lattice)")
ax2.set_ylabel("Velocity $u$ (lattice)")
ax2.set_title(f"LBM Channel Profile vs Exact Solution\n(L2 err={pc['l2_relative']:.4f})")
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(fig_path, dpi=100)
print(f"Figure saved to {fig_path}")
