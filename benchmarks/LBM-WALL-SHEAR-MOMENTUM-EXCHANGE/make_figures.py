#!/usr/bin/env python3
"""Generate report figures for benchmark LBM-WALL-SHEAR-MOMENTUM-EXCHANGE.

Reads runs/wall_shear_momentum_exchange/results.json and writes
runs/wall_shear_momentum_exchange/figures/profiles.png and
runs/wall_shear_momentum_exchange/figures/wall_shear.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent / "runs" / "wall_shear_momentum_exchange" / "results.json"
FIGDIR = HERE.parent.parent / "runs" / "wall_shear_momentum_exchange" / "figures"


def main() -> None:
    r = json.loads(RESULTS.read_text())
    FIGDIR.mkdir(parents=True, exist_ok=True)

    # --- figure 1: velocity profiles, numeric vs analytic ---------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, key in zip(axes, ("H8", "H16")):
        d = r[key]
        y = d["profile"]["y_star"]
        u_num = d["profile"]["u_num"]
        u_ex = d["profile"]["u_exact"]
        ax.plot(u_ex, y, "k-", lw=1.6, label="analytic $Gx\\, y(H-y)/2\\nu$")
        ax.plot(u_num, y, "o-", color="tab:blue", ms=4, lw=1.0, label="LBM (D2Q9 BGK+Guo)")
        ax.set_xlabel(r"$u_x$ (lattice units)")
        ax.set_ylabel("$y$ (lattice units)")
        ax.set_title(
            f"$H$={d['H']} (ny={d['ny']}), $\\tau_w$ err {100 * d['tau_w_rel_err']:.4f}%, "
            f"profile L2 {100 * d['profile_l2_rel_err']:.2f}%"
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(
        "Forced plane Poiseuille: velocity profile vs analytic (Gx=0.001, tau=0.8)", y=1.02
    )
    fig.tight_layout()
    fig.savefig(FIGDIR / "profiles.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # --- figure 2: wall shear stress, link-table extraction vs analytic -------
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    keys = ("H8", "H16")
    ref = [r[k]["tau_w_ref"] for k in keys]
    got = [r[k]["tau_w_got"] for k in keys]
    bot = [r[k]["tau_w_bottom"] for k in keys]
    top = [r[k]["tau_w_top"] for k in keys]
    x = range(len(keys))
    w = 0.2
    ax.bar([i - 1.5 * w for i in x], ref, w, label="analytic $Gx\\,H/2$", color="0.3")
    ax.bar([i - 0.5 * w for i in x], got, w, label="link-table mean", color="tab:blue")
    ax.bar([i + 0.5 * w for i in x], bot, w, label="bottom wall", color="tab:orange")
    ax.bar([i + 1.5 * w for i in x], top, w, label="top wall", color="tab:green")
    for i, k in enumerate(keys):
        ax.annotate(
            f"{100 * r[k]['tau_w_rel_err']:.4f}%",
            xy=(i, ref[i]),
            xytext=(i, ref[i] * 1.12),
            ha="center",
            fontsize=9,
        )
    ax.set_xticks(list(x))
    ax.set_xticks([i - w for i in x], minor=True)
    ax.set_xticklabels([f"$H$={r[k]['H']}" for k in keys])
    ax.set_ylabel(r"$\tau_w$ (lattice units $\rho u^2$)")
    ax.set_title("Wall shear stress: momentum-exchange extraction vs $Gx\\,H/2$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGDIR / "wall_shear.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {FIGDIR / 'profiles.png'}")
    print(f"wrote {FIGDIR / 'wall_shear.png'}")


if __name__ == "__main__":
    main()
