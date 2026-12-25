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
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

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
ax1.plot(phis, mu_rs, 'o-', label='LBM-measured $\mu_r$ (flow-field inversion)',
         color='blue', linewidth=1.8)
ax1.plot(phis, refs, 's--', label='Krieger-Dougherty (1959) reference',
         color='red', alpha=0.8)
# Einstein dilute limit
ein_phis = [0.01, 0.02]
ein_mu = [1.0 + 2.5 * p for p in ein_phis]
ax1.plot(ein_phis, ein_mu, '^', label='Einstein (1906) $1+2.5\phi$',
         color='green', markersize=9)
ax1.set_xlabel('Volume Fraction $\phi$')
ax1.set_ylabel('Relative Viscosity $\mu_r$')
ax1.set_title('Frazil Suspension Effective Viscosity\nvs Krieger-Dougherty (LBM solver chain)')
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

# --- Panel 2: LBM profile vs exact solution (phi=0.2) ---
# Re-run the solver for a representative phi to get the profile (cheap, H=16).
import sys
sys.path.insert(0, str(ROOT / "src"))
from tensorlbm.frazil_lbm import run_frazil_poiseuille, poiseuille_analytic_profile

phi_rep = 0.2
run = run_frazil_poiseuille(
    phi_rep, mu_water=1.0, u_ref=0.03, H=16, nx=8,
    phi_max=0.6, wall_viscosity_target=0.05,
    max_steps=10000, tol=1e-4, avg_steps=50, init="parabolic",
)
u_num = run["profile"].double().numpy()
u_exact = run["u_exact"].double().numpy()
y = run["y_phys"].double().numpy()
ax2.plot(y, u_num, 'o-', label=f'LBM profile ($\phi$={phi_rep})', color='blue')
ax2.plot(y, u_exact, 's--', label='Exact Ostwald-de Waele', color='red', alpha=0.8)
ax2.set_xlabel('Wall-normal coordinate $y$ (lattice)')
ax2.set_ylabel('Velocity $u$ (lattice)')
ax2.set_title(f'LBM Channel Profile vs Exact Solution\n(L2 err={run["error"]["l2_relative"]:.4f})')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(fig_path, dpi=150)
print(f"Figure saved to {fig_path}")
