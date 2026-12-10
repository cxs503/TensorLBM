#!/usr/bin/env python3
"""R2 report figures (zero-hand-copy from JSON/npz).

Fig 1: C_M(E2, D_halfway) vs resolution D with the predeclared ideal-fluid
       reference 2.0, the 15% tolerance band, and the physically-correct
       viscous Stokes reference C_I=1.1596 (beta=100).
Fig 2: E2 fluid-momentum-budget force F_cyl(t) and E1 Ladd force for res16,
       showing the in-phase/quadrature structure and the fit window.
"""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
OUT = Path("benchmarks/LBM-OSC-CYL-ADDED-MASS-CA1/figs")
OUT.mkdir(parents=True, exist_ok=True)
REF = 2.0
REL_TOL = 0.15
STOKES_CI = 1.1596356512772834  # stokes_cylinder_coefficients(100)['C_I_viscous']

res = json.loads(Path("benchmarks/LBM-OSC-CYL-ADDED-MASS-CA1/results.json").read_text())
rows = res["results"]
Ds = np.array([rows[k]["D_input"] for k in ("res16", "res24", "res32")], dtype=float)
cm_e2 = np.array([rows[k]["CM_E2_halfway"] for k in ("res16", "res24", "res32")])
cm_e1 = np.array([rows[k]["CM_E1_halfway"] for k in ("res16", "res24", "res32")])

# ---- Fig 1: C_M ladder ----
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.axhline(REF, color="k", ls="--", lw=1.4, label="predeclared ideal-fluid ref $C_M$=2.0")
ax.axhline(
    STOKES_CI, color="tab:green", ls=":", lw=1.4, label="exact unsteady Stokes $C_I$=1.160 (β=100)"
)
ax.axhspan(
    REF * (1 - REL_TOL),
    REF * (1 + REL_TOL),
    color="g",
    alpha=0.10,
    label=f"±{REL_TOL * 100:.0f}% band (vs 2.0)",
)
ax.plot(Ds, cm_e2, "o-", color="tab:red", lw=1.6, ms=6, label="E2 fluid-momentum budget (primary)")
ax.plot(
    Ds,
    cm_e1,
    "s--",
    color="tab:blue",
    lw=1.2,
    ms=5,
    label="E1 Ladd momentum exchange (cross-check)",
)
for x, y in zip(Ds, cm_e2):
    ax.annotate(
        f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8
    )
ax.set_xlabel("cylinder diameter $D$ [lattice cells]")
ax.set_ylabel("$C_M$ (Morison inertia coefficient)")
ax.set_title("LBM-OSC-CYL-ADDED-MASS-CA1 — R2: $C_M$ vs resolution (KC=1, box=8D, β=100)")
ax.legend(loc="lower right", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_cm_ladder_r2.png", dpi=100)
plt.close(fig)

# ---- Fig 2: force trace (res16) ----
tr = np.load("runs/osc_cyl_added_mass_ca1_r2.json/res16/trace.npz")
t = tr["t"]
F_mem = tr["F_mem"]
U = tr["U"]
omega = float(tr["omega"])
a0 = float(tr["a0"])
res16 = json.loads(Path("runs/osc_cyl_added_mass_ca1_r2.json/res16/result.json").read_text())
n_fluid = res16["numerics"]["n_fluid"]
i0 = res16["numerics"]["measure_start_step"]
a_ext = a0 * np.cos(omega * t) * n_fluid
P = U * n_fluid
dP = np.gradient(P, t)
F2 = a_ext - dP
Tp = 2 * math.pi / omega
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(t / Tp, F2, color="tab:red", lw=1.0, label="E2 $F_{cyl}=Σ_{fluid}a(t)-dP/dt$")
ax.plot(t / Tp, F_mem, color="tab:blue", lw=0.8, alpha=0.7, label="E1 Ladd momentum exchange")
ax.axvspan(i0 / Tp, t[-1] / Tp, color="gray", alpha=0.15, label="fit window (last 3 periods)")
ax.set_xlabel("time [periods]")
ax.set_ylabel("force on cylinder $F_x$ [lattice units]")
ax.set_title("LBM-OSC-CYL-ADDED-MASS-CA1 — R2: force trace, res16 (D=16, box=8D)")
ax.legend(loc="upper right", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_force_trace_r2.png", dpi=100)
plt.close(fig)
print("figures:", sorted(p.name for p in OUT.glob("*_r2.png")))
