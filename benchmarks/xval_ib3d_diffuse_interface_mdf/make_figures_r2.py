#!/usr/bin/env python3
"""R2 report figures for benchmark LBM-IB3D-MDF-SPH-RE100 (matplotlib, no hand typing).

Reads the physics artifacts (as-spec 4000-step + long 20000-step + finer-grid
sensitivity) and the operator parity, and renders:
  fig_r2_cd_history.png   — Cd_drive/Cd_marker vs step for the spec-grid run
  fig_r2_re_history.png   — measured Re vs step (feedback limit cycle)
  fig_r2_cd_bars.png      — Cd by caliber/grid vs Schiller-Naumann reference
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

REF = 1.0917310910948732  # Schiller-Naumann (0.687) at Re=100, verified

# ---- 1. Cd history for the spec-grid as-spec run (4000 steps)
spec = json.loads((ART / "physics_LBM-IB3D-MDF-SPH-RE100.json").read_text())
h = spec["history"]
fig, ax = plt.subplots(figsize=(6.6, 4.4))
ax.plot(
    [s["step"] for s in h], [s["cd_drive"] for s in h], "o-", lw=1.2, label="Cd (drive closure)"
)
ax.plot(
    [s["step"] for s in h], [s["cd_marker"] for s in h], "s--", lw=1.0, label="Cd (marker reaction)"
)
ax.axhline(REF, color="k", ls="--", lw=1, label=f"Schiller–Naumann Re=100: {REF:.4f}")
ax.axhline(1.08 * REF, color="r", ls=":", lw=1, label="+8% tolerance")
ax.axhline(0.92 * REF, color="r", ls=":", lw=1, label="-8% tolerance")
ax.set_xlabel("lattice step")
ax.set_ylabel(r"$C_d$")
ax.set_title("LBM-IB3D-MDF-SPH-RE100: Cd history, spec grid (24,28,32), D=8, Re=100")
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig_r2_cd_history.png", dpi=160)
plt.close(fig)

# ---- 2. Re history (feedback limit cycle)
fig, ax = plt.subplots(figsize=(6.6, 4.0))
ax.plot([s["step"] for s in h], [s["re_measured"] for s in h], "o-", lw=1.2, color="tab:blue")
ax.axhline(100.0, color="k", ls="--", lw=1, label="target Re=100")
ax.set_xlabel("lattice step")
ax.set_ylabel("measured Re")
ax.set_title("Feedback controller limit cycle: Re 95.6 -> 107.2 (not settled)")
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig_r2_re_history.png", dpi=160)
plt.close(fig)

# ---- 3. Cd bar chart: spec-grid vs finer-grid vs reference
long = json.loads((ART / "physics_LBM-IB3D-MDF-SPH-RE100-LONG.json").read_text())
summ = json.loads((ART / "xval_summary.json").read_text())
finer = [
    p["results"] for p in summ["physics"].values() if p["parameters"]["grid_zyx"] == [48, 48, 64]
]

tags = [
    "spec 4000\n(drive)",
    "spec 4000\n(marker)",
    "spec 20000\n(drive, NaN)",
    "finer 3000\n(drive)",
    "finer 3000\n(marker)",
]
vals = [
    spec["results"]["cd_drive_mean"],
    spec["results"]["cd_marker_mean"],
    float("nan"),
    sum(r["cd_drive_mean"] for r in finer) / len(finer),
    sum(r["cd_marker_mean"] for r in finer) / len(finer),
]
fig, ax = plt.subplots(figsize=(7, 4.2))
import numpy as np

x = np.arange(len(tags))
colors = ["tab:blue", "tab:orange", "tab:gray", "tab:green", "tab:red"]
ax.bar(x, vals, 0.55, color=colors)
ax.axhline(REF, color="k", ls="--", lw=1.2, label=f"S–N ref {REF:.4f}")
ax.axhline(1.08 * REF, color="r", ls=":", lw=1, label="±8% tolerance")
ax.axhline(0.92 * REF, color="r", ls=":", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(tags, fontsize=8)
ax.set_ylabel(r"$C_d$")
ax.set_ylim(0, 1.6)
ax.set_title("LBM-IB3D-MDF-SPH-RE100: Cd by caliber/grid vs Schiller-Naumann")
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig_r2_cd_bars.png", dpi=160)
plt.close(fig)

print("figures:", sorted(p.name for p in FIG.glob("*.png")))
