#!/usr/bin/env python3
"""Generate report figures for benchmark LBM-IB3D-MDF-SPH-RE200-D12.

Reads the physics JSON (history) and the final field .npy; writes PNGs to the
benchmark figures/ dir. All numbers are read from the artifacts (no hand-typing).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PHY = HERE / "evidence" / "m33171" / "physics_LBM-IB3D-MDF-SPH-RE200-D12.json"
FIELD = ROOT / "runs" / "lbm_ib3d_mdf_sph_re200_d12" / "field_final.npy"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

REF = 0.8056146866904639  # Schiller-Naumann at Re=200 (spec, independently recomputed)
TOL = 0.08

d = json.loads(PHY.read_text())
hist = d["history"]
res = d["results"]
steps = [h["step"] for h in hist]
cd_drive = [h["cd_drive"] for h in hist]
cd_marker = [h["cd_marker"] for h in hist]
slip = [h["slip_residual"] for h in hist]

# ---- Fig 1: Cd history, both calibers vs reference band
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(
    steps, cd_drive, "o-", ms=3, lw=1.2, color="tab:blue", label="Cd_drive (box momentum balance)"
)
ax.plot(
    steps,
    cd_marker,
    "s-",
    ms=3,
    lw=1.0,
    alpha=0.7,
    color="tab:red",
    label="Cd_marker (IB reaction force)",
)
ax.axhline(REF, color="k", ls="--", lw=1.5, label=f"S-N ref = {REF:.4f}")
ax.axhspan(
    REF * (1 - TOL), REF * (1 + TOL), color="green", alpha=0.12, label=f"±{TOL * 100:.0f}% band"
)
ax.set_xlabel("LBM step")
ax.set_ylabel("Drag coefficient Cd")
ax.set_title("LBM-IB3D-MDF-SPH-RE200-D12: Cd history (36x42x48, D=12, Re=200 target)")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "fig_cd_history.png", dpi=130)
plt.close(fig)

# ---- Fig 2: slip residual history (marker caliber health)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(steps, slip, "-", lw=1.2, color="tab:purple")
ax.set_xlabel("LBM step")
ax.set_ylabel("MDF slip residual (final iter)")
ax.set_title("Marker slip residual: stays O(0.2-0.5) >> U=0.05 -> marker force unreliable")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "fig_slip_residual.png", dpi=130)
plt.close(fig)

# ---- Fig 3: velocity magnitude field, mid-plane slice
field = np.load(FIELD)  # (4, nz, ny, nx) = rho, ux, uy, uz
rho, ux, uy, uz = field
nz, ny, nx = ux.shape
umag = np.sqrt(ux**2 + uy**2 + uz**2)
# mid-plane in z (nz//2), show x-y plane
slice_zy = umag[nz // 2, :, :]  # (ny, nx)
fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(slice_zy.T, origin="lower", aspect="auto", cmap="viridis", extent=[0, nx, 0, ny])
ax.set_xlabel("x (streamwise)")
ax.set_ylabel("y (lateral)")
ax.set_title(f"|u| mid-plane (z={nz // 2}), D=12 sphere at center")
fig.colorbar(im, ax=ax, label="|u| (lattice units)")
fig.tight_layout()
fig.savefig(FIG / "fig_velocity_midplane.png", dpi=130)
plt.close(fig)

print("figures written to", FIG)
for p in sorted(FIG.glob("*.png")):
    print(" ", p.name, p.stat().st_size, "bytes")
print("cd_drive_mean=%.6f cd_marker_mean=%.6f" % (res["cd_drive_mean"], res["cd_marker_mean"]))
