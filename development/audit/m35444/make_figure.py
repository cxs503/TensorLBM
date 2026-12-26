#!/usr/bin/env python3
"""Confirm the L2 abscissa-mismatch diagnosis + generate report figure."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=ROOT / "outputs/m35444/poiseuille_review.png")
out = parser.parse_args().out
if out.resolve() == (ROOT / "docs/m35444/poiseuille_review.png").resolve():
    parser.error("--out would overwrite the published audit figure")

import numpy as np
sys.path.insert(0, str(ROOT / "src"))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tensorlbm.brinkman_channel import (BrinkmanChannelConfig, run_brinkman_channel,
                                        exact_brinkman_profile)

G, NU, TAU = 0.001, 0.2, 1.1
H = 8
ny = H + 2
cfg = BrinkmanChannelConfig(nx=10, ny=ny, tau=TAU, accel=G, n_steps=200000,
                            permeability=1e10)
r = run_brinkman_channel(cfg, drag=False)
u_num = np.array(r['u_num'])
y = np.array(r['y'])                      # sim node abscissae [-3.5..3.5]
h = cfg.half_width

# (1) run.py's method: analytic at linspace(-h,h,n)  -> MISMATCHED abscissae
y_mis, u_mis = exact_brinkman_profile(G, NU, 1e10, h, n=len(y))
l2_mis = np.linalg.norm(u_num - u_mis)/np.linalg.norm(u_mis)
mx_mis = np.max(np.abs(u_num - u_mis))/np.max(np.abs(u_mis))

# (2) correct: analytic at SIM node positions
u_ana = G/(2*NU)*(h*h - y**2)
l2_ok = np.linalg.norm(u_num - u_ana)/np.linalg.norm(u_ana)
mx_ok = np.max(np.abs(u_num - u_ana))/np.max(np.abs(u_ana))

print("abscissae used by run.py analytic :", np.round(y_mis, 4).tolist())
print("sim node abscissae               :", np.round(y, 4).tolist())
print(f"L2 mismatched (run.py)  = {l2_mis:.6f}  ({l2_mis:.4%})   maxpt={mx_mis:.4%}")
print(f"L2 correct-abscissa     = {l2_ok:.6f}  ({l2_ok:.4%})   maxpt={mx_ok:.4%}")

# ---- figure: profile (correct abscissa) + convergence ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
ax = axes[0]
ax.plot(u_ana, y, 'b-', lw=2, label='Analytic  $u=\\frac{G}{2\\nu}(h^2-y^2)$')
ax.plot(u_num, y, 'ro', ms=5, label='LBM (H=8, Guo force)')
ax.plot(u_mis, y_mis, 'g--', lw=1.2, alpha=0.7,
        label='Analytic @ linspace(-h,h,8) [run.py L2 bug]')
ax.set_xlabel('$u_x$ (lattice units)'); ax.set_ylabel('$y$ (centre = 0)')
ax.set_title('Poiseuille profile, H=8, $\\nu$=0.2, $G_x$=0.001')
ax.legend(fontsize=8); ax.grid(True)

ax = axes[1]
Hs = [8, 16, 32, 64]
emax, el2 = [], []
for Hh in Hs:
    nny = Hh + 2
    c2 = BrinkmanChannelConfig(nx=10, ny=nny, tau=TAU, accel=G, n_steps=200000,
                               permeability=1e10)
    r2 = run_brinkman_channel(c2, drag=False)
    y2 = np.array(r2['y']); un2 = np.array(r2['u_num'])
    ua2 = G/(2*NU)*((Hh/2)**2 - y2**2)
    emax.append(abs(r2['u_centre_num'] - G*Hh**2/(8*NU))/(G*Hh**2/(8*NU))*100)
    el2.append(np.linalg.norm(un2-ua2)/np.linalg.norm(ua2)*100)
ax.loglog(Hs, emax, 'ro-', lw=2, label='$u_{max}$ error')
ax.loglog(Hs, el2, 'bs-', lw=2, label='L2 error (correct abscissa)')
ax.loglog(Hs, [ (Hs[0]/h)**2*emax[0] for h in Hs ], 'k:', lw=1.5,
          label='O($\\Delta x^2$) reference')
ax.set_xlabel('channel height H (fluid rows)'); ax.set_ylabel('relative error %')
ax.set_title('Convergence to analytic Poiseuille (order = 2.00)')
ax.legend(fontsize=8); ax.grid(True, which='both')
plt.tight_layout()
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=130)
print("figure saved:", out)
