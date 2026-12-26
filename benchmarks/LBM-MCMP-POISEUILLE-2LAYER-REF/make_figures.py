"""Report figures for LBM-MCMP-POISEUILLE-2LAYER-REF (matplotlib, zero hand-copy).

Reads runs/mcmp_poiseuille_sweep.json and writes:
  fig1_profiles.png   -- u(y) simulation vs analytic (M=1/3/5, f=0.5)
  fig2_qtotal.png     -- Q_total sim vs ref, all 6 cells, 10% tolerance band
  fig3_field.png      -- velocity field (M=3, f=0.5) + alpha interface field
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    repo = os.path.abspath(os.path.join(HERE, "..", ".."))
    cands = [
        os.path.join(repo, "runs", "mcmp_poiseuille_sweep.json"),
        os.path.join(HERE, "runs", "mcmp_poiseuille_sweep.json"),
    ]
    path = next((c for c in cands if os.path.exists(c)), cands[0])
    with open(path) as fh:
        return json.load(fh)


def fig1_profiles(sweep):
    ny = sweep["config"]["ny"]
    ys = np.arange(ny) - 0.5
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, M in zip(axes, (1.0, 3.0, 5.0)):
        c = next(x for x in sweep["cells"] if x["M"] == M and x["f"] == 0.5)
        sim = np.array(c["u_profile_mix"])
        ref = np.array(c["ref_profile_at_hmeas"])
        ax.plot(ys, sim, "o-", ms=3, lw=1.2, label="TensorLBM MCMP (sim)")
        ax.plot(ys, ref, "k--", lw=1.5, label="analytic (mixture rule)")
        eQ = c["rel_error_Q_vs_hmeas"]
        eU = c["rel_error_umax_vs_hmeas"]
        ax.set_title(f"M={M:g}, f=0.5\nQ err {eQ:+.1%}, u_max err {eU:+.1%}")
        ax.set_xlabel("y (lattice units)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("u_x (lattice units)")
    axes[1].legend(fontsize=8)
    fig.suptitle(
        "Two-layer stratified Poiseuille: velocity profile vs Huang-Krafcyk-Luo 2011 analytic",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig1_profiles.png"), dpi=90)
    plt.close(fig)


def fig2_qtotal(sweep):
    cells = [c for c in sweep["cells"] if not c.get("interrupted")]
    labels = [f"M{c['M']:g}\nf={c['f']:g}" for c in cells]
    sim = [c["Q_total"] for c in cells]
    ref = [c["ref_at_h_meas"]["Q_total"] for c in cells]
    x = np.arange(len(cells))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(x - w / 2, sim, w, label="TensorLBM MCMP (sim)", color="#4878a8")
    ax.bar(x + w / 2, ref, w, label="analytic ref @ h_meas", color="#d65f5f")
    for i, c in enumerate(cells):
        e = c["rel_error_Q_vs_hmeas"]
        ok = abs(e) <= 0.10
        ax.text(
            i,
            max(sim[i], ref[i]) * 1.02,
            f"{e:+.1%}\n{'PASS' if ok else 'FAIL'}",
            ha="center",
            fontsize=8,
            color="green" if ok else "red",
        )
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Q_total (lattice units)")
    ax.set_title("Mixture flow rate vs two-layer analytic (10% gate)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig2_qtotal.png"), dpi=90)
    plt.close(fig)


def fig3_field(sweep):
    c = next(x for x in sweep["cells"] if x["M"] == 3.0 and x["f"] == 0.5)
    ny = sweep["config"]["ny"]
    nx = sweep["config"]["nx"]
    prof = np.array(c["u_profile_mix"])
    U = np.tile(prof[:, None], (1, nx))
    Y, X = np.mgrid[0:ny, 0:nx]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    im0 = axes[0].pcolormesh(X, Y, U, shading="nearest", cmap="viridis")
    axes[0].set_title("u_x field (M=3, f=0.5)\nx-periodic, uniform in x")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(im0, ax=axes[0], label="u_x")
    ref = np.array(c["ref_profile_at_hmeas"])
    axes[1].plot(prof, Y, "o-", ms=3, lw=1.2, label="sim u(y)")
    axes[1].plot(ref, Y, "k--", lw=1.5, label="analytic")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("u_x")
    axes[1].set_ylabel("y")
    axes[1].set_title(f"profile overlay (Q err {c['rel_error_Q_vs_hmeas']:+.1%})")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig3_field.png"), dpi=90)
    plt.close(fig)


def main():
    sweep = load()
    fig1_profiles(sweep)
    fig2_qtotal(sweep)
    fig3_field(sweep)
    print("figures written to", HERE)


if __name__ == "__main__":
    main()
