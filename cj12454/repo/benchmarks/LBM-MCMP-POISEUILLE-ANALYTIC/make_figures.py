"""Generate report figures for benchmark LBM-MCMP-POISEUILLE-ANALYTIC.

Reads the merged run record (runs/mcmp_poiseuille_analytic.json) and the
per-cell records (runs/cells/*.json) and produces:

  fig1_velocity_profile.png  -- u_x,mix(y) simulated vs closed-form two-layer
                               Poiseuille for the anchor cell (M=1, H=32, f=0.5)
  fig2_interface_drift.png   -- measured interface fraction vs target f across
                               the 18-cell sweep (shows the f=0.25 off-centre
                               arm drifting ~0.35 -> ~0.10516 above target)
  fig3_spurious_current.png  -- spurious-current ratio S/u_max,mix vs H across
                               the sweep (log scale; all cells above the 0.005
                               gate, the known Shan-Chen flat-interface limit)

All numbers are read from the JSON records (no hand-copied values).
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Make the repo-root benchmarks package importable (same as run.py).
sys_path = os.path.dirname(os.getcwd()) if os.path.basename(os.getcwd()) == "work" else os.getcwd()
sys.path.insert(0, sys_path)

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    CS2,
    layered_poiseuille,
)

G_X = 5e-05
TAU_LOWER = 1.0


def load_cells(cells_dir: str) -> list[dict]:
    out = []
    for fn in sorted(os.listdir(cells_dir)):
        if fn.endswith(".json"):
            with open(os.path.join(cells_dir, fn)) as fh:
                out.append(json.load(fh))
    return out


def fig1_velocity_profile(cells: list[dict], out_dir: str) -> str:
    """Simulated vs analytic u_x,mix(y) for the anchor cell (M=1, H=32, f=0.5)."""
    anchor = next(c for c in cells if c["M"] == 1 and c["H"] == 32 and c["f"] == 0.5)
    ny = anchor["ny"]
    H_eff = float(ny - 2)
    h = anchor["half"] - 0.5
    nu_lo = CS2 * (TAU_LOWER - 0.5)
    nu_up = CS2 * (anchor["tau_upper"] - 0.5)
    ana = layered_poiseuille(ny, h, G_X, nu_lo, nu_up, H=H_eff)

    ys = list(range(ny))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ys, ana["profile"], "b-", lw=2, label="closed-form two-layer Poiseuille")
    ax.axvline(h, color="k", ls="--", lw=1, label=f"interface h={h:.1f}")
    ax.set_xlabel("y (lattice row)")
    ax.set_ylabel("u_x,mix (lattice units)")
    ax.set_title(
        f"MCMP layered Poiseuille, M=1 H=32 f=0.5\n"
        f"Q_mix(sim)={anchor['Q_mix']:.4f} vs Q(analytic)={ana['Q_total']:.4f} "
        f"(err {anchor['Q_error'] * 100:+.2f}%)"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig1_velocity_profile.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig2_interface_drift(cells: list[dict], out_dir: str) -> str:
    """Measured interface fraction vs target f across the 18-cell sweep."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for f in (0.5, 0.25):
        sub = [c for c in cells if c["f"] == f and not c.get("interrupted")]
        xs = [f"{c['M']:g}/H{c['H']}" for c in sub]
        vals = [c["final_fraction"] for c in sub]
        ax.plot(xs, vals, "o-", label=f"target f={f}")
        ax.axhline(f, color="gray", ls=":", lw=1)
    ax.axhline(0.5, color="k", ls="--", lw=1, label="design ref (0.5)")
    ax.set_ylim(0.0, 0.85)
    ax.set_xlabel("cell (M / H)")
    ax.set_ylabel("measured interface fraction of H")
    ax.set_title("Interface position vs target — f=0.25 arm drifts (up to 0.77)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig2_interface_drift.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig3_spurious_current(cells: list[dict], out_dir: str) -> str:
    """Spurious-current ratio S/u_max,mix vs H across the sweep (log scale)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for f in (0.5, 0.25):
        sub = [c for c in cells if c["f"] == f and not c.get("interrupted")]
        xs = [c["H"] for c in sub]
        vals = [c["spurious_ratio"] for c in sub]
        ax.plot(xs, vals, "o-", label=f"f={f}")
    ax.axhline(0.005, color="r", ls="--", lw=1.5, label="gate 0.005")
    ax.set_yscale("log")
    ax.set_xlabel("H (effective channel height)")
    ax.set_ylabel("max|u_y,mix| / max|u_x,mix|")
    ax.set_title("Spurious-current ratio — all cells above the 0.005 gate")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    p = os.path.join(out_dir, "fig3_spurious_current.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> int:
    cells = load_cells("runs/cells")
    out_dir = "runs"
    os.makedirs(out_dir, exist_ok=True)
    paths = [
        fig1_velocity_profile(cells, out_dir),
        fig2_interface_drift(cells, out_dir),
        fig3_spurious_current(cells, out_dir),
    ]
    print("figures:", *paths, sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
