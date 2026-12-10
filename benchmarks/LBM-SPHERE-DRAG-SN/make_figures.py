#!/usr/bin/env python3
"""Generate report figures for LBM-SPHERE-DRAG-SN R2.

Fig 1: BFL force convergence (19.6% blockage domain) — shows the force
       decays from the startup transient to the steady value (Cd~1.22).
Fig 2: Naive Ladd MEM vs BFL ledger — shows the naive kernel's systematic
       bias (settles at ~70-80x theory) vs the BFL ledger (converges to
       the correct value).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# ---- Diagnostic data (from R2 diagnostics, D=20, 4D x 2D x 2D, 19.6% blockage) ----
# BFL ledger force history (Cd) from _debug_conv.py (3000 steps)
bfl_steps = list(range(100, 2801, 100))
bfl_cd = [
    1.2397,
    1.3096,
    1.3177,
    1.3087,
    1.2832,
    1.2628,
    1.2488,
    1.2395,
    1.2326,
    1.2282,
    1.2252,
    1.2234,
    1.2222,
    1.2216,
    1.2213,
    1.2211,
    1.2211,
    1.2212,
    1.2212,
    1.2213,
    1.2213,
    1.2214,
    1.2214,
    1.2214,
    1.2214,
    1.2215,
    1.2215,
    1.2215,
]
assert len(bfl_steps) == len(bfl_cd) == 28
# Naive Ladd MEM force history (Cd) from _debug_force.py (200 steps)
naive_steps = [
    1,
    2,
    5,
    10,
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100,
    110,
    120,
    130,
    140,
    150,
    160,
    170,
    180,
    190,
    200,
]
naive_cd = [
    188.0,
    -188.0,
    56.3,
    45.4,
    68.1,
    96.2,
    89.1,
    82.1,
    80.2,
    81.3,
    81.7,
    81.7,
    82.1,
    80.5,
    76.7,
    73.9,
    73.3,
    74.1,
    75.7,
    75.4,
    73.0,
    70.8,
    70.2,
]
cd_ref = 1.087
cd_steady_19pct = 1.2215  # blockage-inflated steady value

# ---- Fig 1: BFL convergence ----
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(
    bfl_steps, bfl_cd, "o-", ms=3, lw=1.5, color="#1f77b4", label="BFL ledger Cd (19.6% blockage)"
)
ax.axhline(cd_ref, color="green", ls="--", lw=1.5, label=f"Schiller-Naumann ref = {cd_ref}")
ax.axhline(
    cd_steady_19pct,
    color="orange",
    ls=":",
    lw=1.5,
    label=f"Steady (19.6% blockage) = {cd_steady_19pct}",
)
ax.axvline(1700, color="gray", ls=":", lw=1, alpha=0.5)
ax.text(1750, 1.30, "converged\n(~step 1700)", fontsize=8, color="gray")
ax.set_xlabel("Lattice time step")
ax.set_ylabel("Drag coefficient Cd")
ax.set_title(
    "BFL force ledger convergence (D=20, 4D$\\times$2D$\\times$2D, Re=100)\n"
    "Startup transient (parity oscillation) decays to the blockage-inflated steady value"
)
ax.set_ylim(1.0, 1.45)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig1_bfl_convergence.png", dpi=120)
plt.close(fig)
print(f"wrote {OUT / 'fig1_bfl_convergence.png'}")

# ---- Fig 2: naive vs BFL ----
fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogy(
    naive_steps,
    [abs(c) for c in naive_cd],
    "s-",
    ms=3,
    lw=1.5,
    color="#d62728",
    label="Naive Ladd MEM (R1 kernel) |Cd|",
)
ax.semilogy(
    bfl_steps, bfl_cd, "o-", ms=3, lw=1.5, color="#1f77b4", label="BFL ledger (R2 kernel) Cd"
)
ax.axhline(cd_ref, color="green", ls="--", lw=1.5, label=f"Schiller-Naumann ref = {cd_ref}")
ax.axhspan(
    0.3 * cd_steady_19pct,
    3.0 * cd_steady_19pct,
    color="green",
    alpha=0.1,
    label="Acceptable band [0.3x, 3x] steady",
)
ax.set_xlabel("Lattice time step")
ax.set_ylabel("Drag coefficient Cd (log scale)")
ax.set_title(
    "R1 naive Ladd MEM vs R2 BFL ledger (D=20, 19.6% blockage, Re=100)\n"
    "Naive kernel settles at ~70-80x theory (systematic bias); BFL converges to steady"
)
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(OUT / "fig2_naive_vs_bfl.png", dpi=120)
plt.close(fig)
print(f"wrote {OUT / 'fig2_naive_vs_bfl.png'}")

# ---- Save data for the report ----
data = {
    "bfl_steps": bfl_steps,
    "bfl_cd": bfl_cd,
    "naive_steps": naive_steps,
    "naive_cd": naive_cd,
    "cd_ref": cd_ref,
    "cd_steady_19pct": cd_steady_19pct,
}
with open(OUT / "fig_data.json", "w") as fh:
    json.dump(data, fh, indent=2)
print(f"wrote {OUT / 'fig_data.json'}")
