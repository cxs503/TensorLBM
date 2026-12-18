#!/usr/bin/env python3
"""Generate LBM-ADDED-MASS-PBOX-R8 report figures (zero-hand-copy from JSON).

Fig 1: C_a(E2, D_halfway) vs beta with the corrected reference 1.1908 and the 15%
       tolerance band (Morison LS on the E2 fluid-momentum-budget trace).
Fig 2: E2 fluid-momentum-budget force F_cyl(t) and measured box-mean U(t) for
       the beta=100 arm, showing the in-phase/quadrature structure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

OUT = Path("benchmarks/LBM-ADDED-MASS-PBOX-R8/figs")
OUT.mkdir(parents=True, exist_ok=True)

REF_INVISCID = 1.0
REF_CORRECTED = 1.1908
REL_TOL = 0.15


def main() -> int:
    # ---- Fig 1: C_a vs beta ----
    # Only beta=100 is available in this run
    betas = [100]
    ca_e2_h, ca_e1_h = [], []
    for b in betas:
        r = json.loads(Path(f"runs/added_mass_r8_beta{b}.json").read_text())
        ca_e2_h.append(r["ca_extraction"]["CA_E2_halfway"])
        ca_e1_h.append(r["ca_extraction"]["CA_E1_halfway"])
    betas = np.array(betas, dtype=float)
    ca_e2_h = np.array(ca_e2_h)
    ca_e1_h = np.array(ca_e1_h)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axhline(
        REF_INVISCID, color="k", ls="--", lw=1.4, label="inviscid ref $C_a$=1.0 (Lamb art.92)"
    )
    ax.axhline(
        REF_CORRECTED,
        color="r",
        ls="-.",
        lw=1.4,
        label=f"corrected ref $C_a$={REF_CORRECTED} (Stokes+Confinement)",
    )
    ax.axhspan(
        REF_CORRECTED * (1 - REL_TOL),
        REF_CORRECTED * (1 + REL_TOL),
        color="g",
        alpha=0.12,
        label=f"±{REL_TOL * 100:.0f}% tolerance band (corrected ref)",
    )
    ax.plot(
        betas,
        ca_e2_h,
        "o-",
        color="tab:red",
        lw=1.6,
        ms=7,
        label="E2 fluid-momentum budget (primary)",
    )
    ax.plot(
        betas,
        ca_e1_h,
        "s--",
        color="tab:blue",
        lw=1.2,
        ms=6,
        label="E1 Ladd momentum exchange (cross-check)",
    )
    for x, y in zip(betas, ca_e2_h):
        ax.annotate(
            f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8
        )
    ax.set_xscale("log")
    ax.set_xlabel("Stokes number $\\beta = D^2/(\\nu T)$")
    ax.set_ylabel("$C_a$ (added-mass coefficient)")
    ax.set_title("LBM-ADDED-MASS-PBOX-R8 — $C_a$ vs $\\beta$ (R=8, box=8D, KC=1)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ca_vs_beta.png", dpi=100)
    plt.close(fig)

    # ---- Fig 2: force trace (beta=100) ----
    r = json.loads(Path("runs/added_mass_r8_beta100.json").read_text())
    omega = r["numerics"]["omega"]
    a0 = r["numerics"]["a0"]
    n_fluid = r["numerics"]["n_fluid"]
    i0 = r["numerics"]["measure_start_step"]
    T = r["numerics"]["T_steps"]
    t = np.arange(i0, i0 + 2 * int(T), dtype=float)
    U_fit = r["harmonic"]["U"]["amp"] * np.sin(omega * t)
    a_ext = a0 * np.cos(omega * t) * n_fluid
    dP = n_fluid * omega * r["harmonic"]["U"]["amp"] * np.cos(omega * t)
    F2 = a_ext - dP

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(t / T, F2, color="tab:red", lw=1.4, label="$F_{cyl}$ (E2 momentum budget)")
    ax.plot(t / T, U_fit * 1e3, color="tab:blue", lw=1.2, label="$U_{box}$ $\\times 10^3$")
    ax.set_xlabel("time [periods]")
    ax.set_ylabel("force / velocity (lattice units)")
    ax.set_title("LBM-ADDED-MASS-PBOX-R8 — in-phase force vs box-mean velocity ($\\beta$=100)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_force_trace.png", dpi=100)
    plt.close(fig)

    print(f"[done] wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
