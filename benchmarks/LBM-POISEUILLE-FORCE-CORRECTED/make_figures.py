#!/usr/bin/env python3
"""Generate report figures for benchmark LBM-POISEUILLE-FORCE-CORRECTED.

Reads the run results (runs/poiseuille_force_corrected/results.json) and the
sensitivity runs programmatically (no hardcoded numbers) and produces:

  fig1_profile.png   -- velocity profile u(y): numerical vs analytic parabola
                        (Guo et al. 2002 Eq. 2.13), with the relative-error
                        band and the 3% tolerance marked.
  fig2_field.png     -- u_x field contour of the steady channel (x-uniform
                        reconstruction from the wall-normal profile).
  fig3_shear.png     -- wall shear stress tau_w vs analytic Gx*H/2 across the
                        tau sensitivity rungs (0.6 / 0.8 / 1.0).

Usage::

    PYTHONPATH=src python benchmarks/LBM-POISEUILLE-FORCE-CORRECTED/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

MAIN = _REPO / "runs" / "poiseuille_force_corrected" / "results.json"
TAU06 = _REPO / "runs" / "poiseuille_force_corrected_tau06" / "results.json"
TAU10 = _REPO / "runs" / "poiseuille_force_corrected_tau10" / "results.json"


def main() -> int:
    res = json.loads(MAIN.read_text())
    y = np.array(res["profile"]["y_star"])
    u_num = np.array(res["profile"]["u_num"])
    u_exact = np.array(res["profile"]["u_exact"])
    H = float(res["H"])
    Gx = float(res["Gx"])
    nu = float(res["nu"])
    tol = 0.03

    # --- fig 1: velocity profile vs analytic ---------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(y, u_num, "o-", ms=4, lw=1.2, label=f"LBM (Guo force, H={int(H)})")
    ax.plot(y, u_exact, "--", lw=1.5, color="C3",
            label=f"analytic $u(y)=G_x/(2\\nu)\\,y\\,(H-y)$")
    ax.set_xlabel("$y$ (lattice units, wall at $y=0.5$)")
    ax.set_ylabel("$u_x$ (lattice units)")
    ax.set_title(f"Poiseuille profile  $G_x={Gx}$, $\\tau={res['tau']}$, "
                 f"$\\nu={nu:.4f}$  (max rel err {res['profile_max_rel_err']:.4%})")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_profile.png", dpi=150)
    plt.close(fig)

    # --- fig 2: u_x field contour (x-uniform reconstruction) -----------------
    nx = int(res["nx"])
    ny = int(res["ny"])
    field = np.zeros((ny, nx))
    for j, u in zip(range(1, ny - 1), u_num):
        field[j, :] = u
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    im = ax.imshow(field.T, origin="lower", aspect="auto", cmap="viridis",
                   extent=[0.5, ny - 1.5, 0, nx])
    ax.set_xlabel("$y$ (lattice rows)")
    ax.set_ylabel("$x$ (periodic)")
    ax.set_title("Steady $u_x$ field (x-periodic channel, half-way bounce-back)")
    cb = fig.colorbar(im, ax=ax, label="$u_x$")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_field.png", dpi=150)
    plt.close(fig)

    # --- fig 3: wall shear vs analytic across tau rungs -----------------------
    runs = [
        ("tau=0.6", json.loads(TAU06.read_text())),
        ("tau=0.8", res),
        ("tau=1.0", json.loads(TAU10.read_text())),
    ]
    taus = [r["tau"] for _, r in runs]
    tau_w_got = [r["tau_w_got"] for _, r in runs]
    tau_w_ref = Gx * H / 2.0
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(taus, tau_w_got, "o-", ms=6, lw=1.5, label="link-table $\\tau_w$ (Ladd 1994)")
    ax.axhline(tau_w_ref, color="C3", ls="--", lw=1.5,
               label=f"analytic $\\tau_w=G_x H/2={tau_w_ref:.4f}$")
    ax.set_xlabel("$\\tau$ (relaxation)")
    ax.set_ylabel("$\\tau_w$ (lattice units)")
    ax.set_title("Wall shear stress vs analytic momentum balance "
                 "(independent of $\\nu$)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_shear.png", dpi=150)
    plt.close(fig)

    print(f"wrote {OUT / 'fig1_profile.png'}, {OUT / 'fig2_field.png'}, "
          f"{OUT / 'fig3_shear.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
