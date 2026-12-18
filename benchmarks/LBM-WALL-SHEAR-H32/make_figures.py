#!/usr/bin/env python3
"""Generate report figures for benchmark LBM-WALL-SHEAR-H32.

Reads runs/wall_shear_h32.json/results.json (H=32, 50000 steps) and writes
runs/wall_shear_h32.json/figures/profiles.png and
runs/wall_shear_h32.json/figures/convergence.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent / "runs" / "wall_shear_h32.json" / "results.json"
FIGDIR = HERE.parent.parent / "runs" / "wall_shear_h32.json" / "figures"

# convergence points (steps -> tau_w rel err), from the benchmark runs
CONV = [
    (10000, 4.2e-5, 1.217e-4),  # tau_w rel err, steady drift (test run)
    (50000, 1.3223849236985996e-5, 3.0994415283203125e-6),  # main run
    (100000, 1.5435740351697758e-5, 1.430511474609375e-6),  # cluster run
]


def main() -> None:
    r = json.loads(RESULTS.read_text())
    FIGDIR.mkdir(parents=True, exist_ok=True)

    # --- figure 1: velocity profile, numeric vs analytic (H=32) ---------------
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    y = r["profile"]["y_star"]
    u_num = r["profile"]["u_num"]
    u_ex = r["profile"]["u_exact"]
    ax.plot(u_ex, y, "k-", lw=1.8, label="analytic $Gx\\, y(H-y)/2\\nu$")
    ax.plot(u_n := u_num, y, "o-", color="tab:blue", ms=4, lw=1.0, label="LBM (D2Q9 BGK+Guo)")
    ax.set_xlabel(r"$u_x$ (lattice units)")
    ax.set_ylabel("$y$ (lattice units)")
    ax.set_title(
        f"$H$=32 (ny=34), $\\tau_w$ err {100 * r['tau_w_rel_err']:.4f}%, "
        f"profile L2 {100 * r['profile_l2_rel_err']:.2f}%"
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGDIR / "profiles.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # --- figure 2: wall-shear convergence vs step count ------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    steps = [c[0] for c in CONV]
    err = [c[1] for c in CONV]
    drift = [c[2] for c in CONV]
    ax.semilogx(
        steps, [100 * e for e in err], "o-", color="tab:blue", label=r"$\tau_w$ rel err (%)"
    )
    ax.semilogx(
        steps,
        [d for d in drift],
        "s--",
        color="tab:orange",
        label="steady profile drift (1000 steps)",
    )
    ax.axhline(5.0, color="tab:red", ls=":", lw=1.2, label="5% tolerance")
    ax.axhline(1e-6, color="tab:green", ls=":", lw=1.2, label="1e-6 drift criterion")
    ax.set_xlabel("steps")
    ax.set_ylabel("error / drift")
    ax.set_title("H=32 wall-shear convergence (Gx=0.001, tau=0.8)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIGDIR / "convergence.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {FIGDIR / 'profiles.png'}")
    print(f"wrote {FIGDIR / 'convergence.png'}")


if __name__ == "__main__":
    main()
