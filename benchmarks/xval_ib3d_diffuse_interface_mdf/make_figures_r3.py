#!/usr/bin/env python3
"""R3 report figures for benchmark LBM-IB3D-MDF-SPH-RE100 (matplotlib, no hand typing).

Reads the R3 physics artifact (spec command, current code) and the final-step
field dump, and renders:
  fig_r3_cd_history.png  — Cd_drive/Cd_marker vs step with S-N(Re=100) ref + 8% band
  fig_r3_cd_bars.png     — Cd by caliber vs Schiller-Naumann reference
  fig_r3_re_history.png  — measured Re vs step (drive feedback)
  fig_r3_velocity.png    — final-step |u| and u_x mid-plane contour (field dump)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE.parents[1] / "runs" / "ib3d_mdf_sphere_re100"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
args = parser.parse_args()
FIG = args.run_dir / "figures"

REF = 24.0 / 100.0 * (1.0 + 0.15 * 100.0**0.687)  # 1.0917310910948732, verified

d = json.loads((args.run_dir / "physics_LBM-IB3D-MDF-SPH-RE100.json").read_text())
h = d["history"]
r = d["results"]
rho, ux, uy, uz = np.load(args.run_dir / "field_final.npy", allow_pickle=False)
FIG.mkdir(exist_ok=True)

# ---- 1. Cd history
fig, ax = plt.subplots(figsize=(6.8, 4.4))
ax.plot(
    [s["step"] for s in h],
    [s["cd_drive"] for s in h],
    "o-",
    lw=1.3,
    label="Cd (drive closure, total drag)",
)
ax.plot(
    [s["step"] for s in h],
    [s["cd_marker"] for s in h],
    "s--",
    lw=1.0,
    label="Cd (marker reaction, diagnostic)",
)
ax.axhline(REF, color="k", ls="--", lw=1.2, label=f"Schiller-Naumann Re=100: {REF:.4f}")
ax.axhline(1.08 * REF, color="r", ls=":", lw=1, label="+8% tolerance")
ax.axhline(0.92 * REF, color="r", ls=":", lw=1, label="-8% tolerance")
ax.set_xlabel("lattice step")
ax.set_ylabel(r"$C_d$")
ax.set_title("LBM-IB3D-MDF-SPH-RE100 R3: Cd history, grid (24,28,32), D=8, Re=100")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fig_r3_cd_history.png", dpi=100)
plt.close(fig)

# ---- 2. Cd bars
fig, ax = plt.subplots(figsize=(6.0, 4.2))
labels = [
    f"Cd drive\n{r['cd_drive_mean']:.4f}",
    f"Cd marker\n{r['cd_marker_mean']:.4f}",
    f"S-N ref\n{REF:.4f}",
]
vals = [r["cd_drive_mean"], r["cd_marker_mean"], REF]
colors = ["tab:blue", "tab:orange", "tab:green"]
bars = ax.bar(labels, vals, color=colors, width=0.55)
ax.axhline(1.08 * REF, color="r", ls=":", lw=1)
ax.axhline(0.92 * REF, color="r", ls=":", lw=1)
ax.text(2.4, 1.08 * REF, "+8%", color="r", fontsize=8, va="bottom")
ax.text(2.4, 0.92 * REF, "-8%", color="r", fontsize=8, va="top")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=8)
ax.set_ylabel(r"$C_d$")
ax.set_title("R3: drag coefficient by caliber vs Schiller-Naumann (Re=100)")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(FIG / "fig_r3_cd_bars.png", dpi=100)
plt.close(fig)

# ---- 3. Re history
fig, ax = plt.subplots(figsize=(6.8, 4.0))
ax.plot([s["step"] for s in h], [s["re_measured"] for s in h], "o-", lw=1.3, color="tab:blue")
ax.axhline(100.0, color="k", ls="--", lw=1, label="target Re=100")
ax.set_xlabel("lattice step")
ax.set_ylabel("measured Re")
ax.set_title(f"R3: measured Re vs step (settles to {r['re_measured']:.1f})")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig_r3_re_history.png", dpi=100)
plt.close(fig)

# ---- 4. velocity field (mid-plane y = ny/2)
ny = rho.shape[1]
ymid = ny // 2
u_mag = np.sqrt(ux**2 + uy**2 + uz**2)
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
c0 = axes[0].contourf(
    np.arange(rho.shape[2]), np.arange(rho.shape[0]), u_mag[:, ymid, :], levels=24, cmap="viridis"
)
axes[0].set_xlabel("x (lattice)")
axes[0].set_ylabel("z (lattice)")
axes[0].set_title(f"|u| mid-plane y={ymid} (final step)")
fig.colorbar(c0, ax=axes[0], label=r"$|u|$")
c1 = axes[1].contourf(
    np.arange(rho.shape[2]), np.arange(rho.shape[0]), ux[:, ymid, :], levels=24, cmap="RdBu_r"
)
axes[1].set_xlabel("x (lattice)")
axes[1].set_ylabel("z (lattice)")
axes[1].set_title(r"$u_x$ mid-plane y=%d (final step)" % ymid)
fig.colorbar(c1, ax=axes[1], label=r"$u_x$")
fig.suptitle("R3: final-step velocity field, sphere D=8 at (16,14,12), U=0.1")
fig.tight_layout()
fig.savefig(FIG / "fig_r3_velocity.png", dpi=100)
plt.close(fig)

print("figures written to", FIG)
