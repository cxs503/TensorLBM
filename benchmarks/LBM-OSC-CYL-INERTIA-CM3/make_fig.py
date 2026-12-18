#!/usr/bin/env python3
"""Generate the C_M-vs-D convergence figure and force/velocity trace figure for LBM-OSC-CYL-INERTIA-CM3."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "runs" / "osc_cyl_inertia_cm3.json"
OUT = (
    Path(__file__).resolve().parents[2] / "runs" / "osc_cyl_inertia_cm3.json" / "fig_cm_ladder.png"
)


def main() -> int:
    names = ["res16", "res24", "res32"]
    rows = [json.loads((ROOT / n / "cm.json").read_text()) for n in names]
    D = [r["D_input"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    ax.axhspan(2.0 * 0.85, 2.0 * 1.15, color="tab:green", alpha=0.12, label="15% band around C_M=2")
    ax.axhline(2.0, color="k", lw=1.2, label="ref C_M=2 (Morison/Sarpkaya)")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0, label="C_a=1 (ideal added mass)")
    ax.plot(D, [r["CM_ladd_halfway"] for r in rows], "o-", label="Ladd, D_halfway (headline)")
    ax.plot(D, [r["CM_ladd_area"] for r in rows], "s-", label="Ladd, D_area")
    ax.plot(D, [r["CM_budget_halfway"] for r in rows], "^-", label="momentum budget")
    ax.plot(D, [r["CM_trac_halfway"] for r in rows], "d--", label="surface traction")
    ax.set_xlabel("D [lattice cells]")
    ax.set_ylabel("C_M")
    ax.set_title("Morison inertia coefficient vs resolution (KC=1, beta=100, box=8D)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=1, loc="center right")

    ax = axes[1]
    tr = np.load(ROOT / "res32" / "trace.npz")
    res = json.loads((ROOT / "res32" / "result.json").read_text())
    t = tr["t"]
    T = res["numerics"]["T_steps"]
    tp = t / T
    ax.plot(tp, tr["F_mem"], lw=1.0, label="F_ladd (momentum exchange)")
    ax.plot(tp, tr["U"] / 0.04, lw=1.0, ls="--", label="U(t)/u0")
    ax.axvline(
        res["numerics"]["measure_start_step"] / T,
        color="k",
        ls=":",
        lw=1.0,
        label="fit window start",
    )
    ax.set_xlabel("t / T_period")
    ax.set_ylabel("F [lattice]  /  U/u0")
    ax.set_title("D=32 force & box-mean velocity traces (5.5 periods)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
