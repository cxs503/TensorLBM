"""Generate report figures from runs/mcmp_sym_profile.json (zero hand-copy).

Figures:
  fig_profiles.png    -- 2x3 panels: mixture velocity profile (sim vs analytic)
                         for each (M, H) cell, half-way coordinates.
  fig_convergence.png -- (a) L2 error vs H per M (grid convergence);
                         (b) L2 error vs M per H (viscosity-contrast sensitivity);
                         (c) Q error vs M per H.
  fig_diagnostics.png -- (a) spurious-current ratio vs M per H (diagnostic,
                         not a gate); (b) interface position error vs M per H.

Usage::

    python3 benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE/gen_figures.py \
        --in runs/mcmp_sym_profile.json --out-dir benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _cells(d):
    return [c for c in d["cells"] if not c.get("interrupted")]


def fig_profiles(d, out_dir):
    cells = _cells(d)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), sharex=False)
    for ax, c in zip(axes.ravel(), cells):
        ny = c["ny"]
        y = [j - 0.5 for j in range(ny)]  # half-way physical coordinates
        ax.plot(y, c["u_profile_ref"], "k-", lw=1.6, label="analytic (HKL 2011)")
        ax.plot(y, c["u_profile_sim"], "r.", ms=3.5, label="SC-MCMP sim")
        ax.axhline(0.0, color="0.8", lw=0.8)
        ax.set_title(f"M={c['M']:g}, H={c['H']}  (L2={c['l2_err'] * 100:.2f}%)", fontsize=10)
        ax.set_xlabel("y (lattice units, half-way)")
        ax.set_ylabel(r"$u_x$ (lattice units)")
        if c["M"] == 1:
            ax.set_ylabel(r"$u_x$ (lattice units)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
    fig.suptitle(
        "SC-MCMP two-layer Poiseuille, f=0.5: mixture velocity profile vs "
        "Huang-Krafcyk-Luo (2011) analytic",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p = os.path.join(out_dir, "fig_profiles.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_convergence(d, out_dir):
    cells = _cells(d)
    Ms = sorted({c["M"] for c in cells})
    Hs = sorted({c["H"] for c in cells})
    by = {(c["M"], c["H"]): c for c in cells}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    colors = {1: "tab:blue", 3: "tab:orange", 5: "tab:red"}
    ax = axes[0]
    for M in Ms:
        pts = [(H, by[(M, H)]["l2_err"] * 100) for H in Hs if (M, H) in by]
        ax.plot(
            [p[0] for p in pts], [p[1] for p in pts], "o-", color=colors.get(M), label=f"M={M:g}"
        )
    ax.axhline(5.0, color="k", ls="--", lw=1.0, label="tol 5%")
    ax.set_xlabel("H (channel height)")
    ax.set_ylabel("velocity-profile L2 error (%)")
    ax.set_title("(a) grid convergence (H=32 -> 64)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for H in Hs:
        pts = [(M, by[(M, H)]["l2_err"] * 100) for M in Ms if (M, H) in by]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "s-", label=f"H={H}")
    ax.axhline(5.0, color="k", ls="--", lw=1.0, label="tol 5%")
    ax.set_xlabel("M = nu_upper / nu_lower")
    ax.set_ylabel("velocity-profile L2 error (%)")
    ax.set_title("(b) viscosity-contrast sensitivity")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    for H in Hs:
        pts = [(M, by[(M, H)]["Q_error"] * 100) for M in Ms if (M, H) in by]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "s-", label=f"H={H}")
    ax.axhline(0.0, color="0.7", lw=0.8)
    ax.set_xlabel("M = nu_upper / nu_lower")
    ax.set_ylabel("flow-rate Q error (%)")
    ax.set_title("(c) flow-rate error (diagnostic)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(out_dir, "fig_convergence.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def fig_diagnostics(d, out_dir):
    cells = _cells(d)
    Ms = sorted({c["M"] for c in cells})
    Hs = sorted({c["H"] for c in cells})
    by = {(c["M"], c["H"]): c for c in cells}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    ax = axes[0]
    for H in Hs:
        pts = [(M, by[(M, H)]["spurious_ratio"]) for M in Ms if (M, H) in by]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "s-", label=f"H={H}")
    ax.set_xlabel("M = nu_upper / nu_lower")
    ax.set_ylabel(r"$\max|u_y|/\max|u_x|$ (fraction of $u_{max}$)")
    ax.set_title("(a) spurious transverse current (diagnostic, not a gate)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for H in Hs:
        pts = [(M, by[(M, H)]["interface_position_error"] * 100) for M in Ms if (M, H) in by]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "s-", label=f"H={H}")
    ax.axhline(5.0, color="k", ls="--", lw=1.0, label="5% (diagnostic band)")
    ax.set_xlabel("M = nu_upper / nu_lower")
    ax.set_ylabel("interface position error (%)")
    ax.set_title("(b) interface position error (diagnostic)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    p = os.path.join(out_dir, "fig_diagnostics.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="runs/mcmp_sym_profile.json")
    ap.add_argument("--out-dir", default="benchmarks/LBM-MCMP-POISEUILLE-SYM-PROFILE")
    args = ap.parse_args(argv)
    with open(args.inp) as fh:
        d = json.load(fh)
    os.makedirs(args.out_dir, exist_ok=True)
    for p in (
        fig_profiles(d, args.out_dir),
        fig_convergence(d, args.out_dir),
        fig_diagnostics(d, args.out_dir),
    ):
        print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
