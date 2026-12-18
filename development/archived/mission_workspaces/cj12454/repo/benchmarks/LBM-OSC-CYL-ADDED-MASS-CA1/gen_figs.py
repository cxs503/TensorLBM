#!/usr/bin/env python3
"""Generate the LBM-OSC-CYL-ADDED-MASS-CA1 report figures (zero-hand-copy from JSON).

Fig 1: C_M(E2, D_halfway) vs resolution D with the ideal-fluid reference 2.0 and
       the 15% tolerance band (Morison LS on the E2 fluid-momentum-budget trace).
Fig 2: E2 fluid-momentum-budget force F_cyl(t) and measured box-mean U(t) for the
       finest resolution (res32), showing the in-phase/quadrature structure.
"""

from __future__ import annotations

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

RUNS = Path("runs/osc_cyl_added_mass_ca1.json")
OUT = Path("benchmarks/LBM-OSC-CYL-ADDED-MASS-CA1/figs")
OUT.mkdir(parents=True, exist_ok=True)

REF = 2.0
REL_TOL = 0.15


def main() -> int:
    # ---- Fig 1: C_M ladder vs reference ----
    Ds, cm_e2, cm_e1 = [], [], []
    for name in ("res16", "res24", "res32"):
        cm = json.loads((RUNS / name / "cm.json").read_text())
        Ds.append(cm["D_input"])
        cm_e2.append(cm["CM_E2_halfway"])
        cm_e1.append(cm["CM_E1_halfway"])
    Ds = np.array(Ds, dtype=float)
    cm_e2 = np.array(cm_e2)
    cm_e1 = np.array(cm_e1)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axhline(REF, color="k", ls="--", lw=1.4, label="ideal-fluid ref $C_M$=2.0")
    ax.axhspan(
        REF * (1 - REL_TOL),
        REF * (1 + REL_TOL),
        color="g",
        alpha=0.12,
        label=f"±{REL_TOL * 100:.0f}% tolerance band",
    )
    ax.plot(
        Ds, cm_e2, "o-", color="tab:red", lw=1.6, ms=6, label="E2 fluid-momentum budget (primary)"
    )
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
    ax.set_title("LBM-OSC-CYL-ADDED-MASS-CA1 — $C_M$ vs resolution (KC=1, box=8D)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_cm_ladder.png", dpi=100)
    plt.close(fig)

    # ---- Fig 2: force trace (res32) ----
    tr = np.load(RUNS / "res32" / "trace.npz")
    t = tr["t"]
    F_mem = tr["F_mem"]
    U = tr["U"]
    omega = float(tr["omega"])
    a0 = float(tr["a0"])
    res = json.loads((RUNS / "res32" / "result.json").read_text())
    n_fluid = res["numerics"]["n_fluid"]
    i0 = res["numerics"]["measure_start_step"]
    # E2 budget force on the cylinder: F_cyl = sum_fluid a(t) - dP/dt
    a_ext = a0 * np.cos(omega * t) * n_fluid
    P = U * n_fluid
    dP = np.gradient(P, t)
    F2 = a_ext - dP

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(
        t / (2 * math.pi / omega),
        F2,
        color="tab:red",
        lw=1.0,
        label="E2 $F_{cyl}=Σ_{fluid}a(t)-dP/dt$",
    )
    ax.plot(
        t / (2 * math.pi / omega),
        F_mem,
        color="tab:blue",
        lw=0.8,
        alpha=0.7,
        label="E1 Ladd momentum exchange",
    )
    ax.axvspan(
        i0 / (2 * math.pi / omega),
        t[-1] / (2 * math.pi / omega),
        color="gray",
        alpha=0.15,
        label="fit window (last 3 periods)",
    )
    ax.set_xlabel("time [periods]")
    ax.set_ylabel("force on cylinder $F_x$ [lattice units]")
    ax.set_title("LBM-OSC-CYL-ADDED-MASS-CA1 — force trace, res32 (D=32, box=8D)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_force_trace.png", dpi=100)
    plt.close(fig)

    print("figures written:", sorted(p.name for p in OUT.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
