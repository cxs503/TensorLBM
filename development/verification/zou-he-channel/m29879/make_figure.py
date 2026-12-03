"""Generate figure for Zou/He Channel Reconstruction XVAL."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Load results
results_path = Path("xval/XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION/runs/results.json")
with open(results_path) as f:
    data = json.load(f)

y = np.array(data["y"])
u_analytic = np.array(data["u_analytic"])
u_got = np.array(data["u_got"])

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(u_analytic, y, "b-", label="Analytic Poiseuille", linewidth=2)
ax.plot(u_got, y, "ro", label="LBM (Zou/He)", markersize=4, alpha=0.7)
ax.set_xlabel("u (x-velocity)")
ax.set_ylabel("y (wall-normal)")
ax.set_title(f"Zou/He Channel: u(y) at x={data['nx']//2}")
ax.legend()
ax.grid(True, alpha=0.3)

out_path = Path("xval/XVAL-LBM-ZOU-HE-CHANNEL-INLET-OUTLET-RECONSTRUCTION/runs/fig_poiseuille.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Figure saved to {out_path}")
