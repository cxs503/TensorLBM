#!/usr/bin/env python3
"""Generate audit figure for m29907 (board-audit of m29898 Zou/He channel)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Load the m29898 run artifact (verified by re-run)
results_path = Path("/root/tp-agent/work/m29907/docs/m29898/evidence/results.json")
with open(results_path) as f:
    data = json.load(f)

y = np.array(data["y"])
u_analytic = np.array(data["u_analytic"])
u_got = np.array(data["u_got"])
rel_err = np.abs(u_got - u_analytic) / np.abs(u_analytic)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

# Left: profile comparison
ax1.plot(u_analytic, y, "b-", label="Analytic Poiseuille", linewidth=2)
ax1.plot(u_got, y, "ro", label="LBM (Zou/He)", markersize=4, alpha=0.7)
ax1.set_xlabel("u (x-velocity)")
ax1.set_ylabel("y (wall-normal)")
ax1.set_title(f"Zou/He Channel: u(y) at x={data['nx']//2}\n(60x12, tau=0.8, 6000 steps)")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Right: per-point relative error with 15% gate line
ax2.plot(y, rel_err * 100, "ko-", markersize=4, label="per-point rel. err")
ax2.axhline(15.0, color="r", linestyle="--", linewidth=1.5, label="15% gate")
ax2.axhline(4.04, color="g", linestyle=":", linewidth=1.5, label="dp_max=4.04%")
ax2.set_xlabel("y (wall-normal)")
ax2.set_ylabel("relative error (%)")
ax2.set_title("Error vs analytic (audit verification)")
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_ylim(0, 20)

out = Path("/root/tp-agent/work/m29907/docs/m29907/fig_audit_zouhe.png")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Figure saved to {out}")
