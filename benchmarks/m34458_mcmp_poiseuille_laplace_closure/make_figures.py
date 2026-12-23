"""Render the closure figures from the Poiseuille / Laplace verdict records.

Figures (written to ``artifacts/figures/``):

* ``fig1_poiseuille_profiles.png`` — simulated vs analytic two-layer velocity
  profiles at ny=64/128 for the three viscosity ratios (M=0.1/1/10);
* ``fig2_poiseuille_gates.png`` — interface / flow / spurious gate errors vs
  the pre-declared tolerances (log scale), per (ny, M) cell;
* ``fig3_laplace.png`` — ``Delta p`` vs ``1/R`` with the ``sigma/R`` line
  (the Young-Laplace radius-independence check);
* ``fig4_spurious_baseline.png`` — the spurious-current baseline table
  (grid x coupling), ``S/u_max`` per row.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ART = os.path.join(REPO, "benchmarks", "m34458_mcmp_poiseuille_laplace_closure", "artifacts")
FIG = os.path.join(ART, "figures")


def _load(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def _poiseuille_cells() -> dict:
    out = {}
    for ny in (64, 128):
        for M in (0.1, 1.0, 10.0):
            p = os.path.join(ART, f"poiseuille_{ny}_{M}.json")
            if os.path.exists(p):
                out[f"{ny}/{M}"] = _load(p)
    return out


def fig1_profiles(cells: dict) -> str:
    """Simulated vs analytic two-layer velocity profiles."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for row, ny in enumerate((64, 128)):
        for col, M in enumerate((0.1, 1.0, 10.0)):
            tag = f"{ny}/{M}"
            if tag not in cells:
                axes[row, col].text(0.5, 0.5, "missing", ha="center")
                continue
            rec = cells[tag]
            ax = axes[row, col]
            y = list(range(rec["cell"]["ny"]))
            ax.plot(y, rec["run"]["u_profile"], "o-", ms=3, lw=1, label="sim")
            ax.plot(y, rec["analytical"]["profile"], "x--", ms=3, lw=1, label="analytic")
            ax.set_title(f"ny={ny}  M={M}")
            ax.set_xlabel("y")
            ax.set_ylabel("u_x")
            ax.legend(fontsize=8)
    fig.suptitle("Layered Poiseuille: simulated vs analytic two-layer profile")
    fig.tight_layout()
    p = os.path.join(FIG, "fig1_poiseuille_profiles.png")
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig2_gates(cells: dict) -> str:
    """Gate errors vs the pre-declared tolerances (log scale)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    labels = []
    for tag in sorted(cells):
        ny, M = tag.split(".")
        labels.append(f"{ny}/{M}")
    for ax, (key, tol, name) in zip(
        axes,
        [
            ("interface_err", 0.05, "interface err"),
            ("Q_err", 0.10, "|Q err|"),
            ("spurious_ratio_ifc", 0.005, "S_ifc/u_max"),
        ],
    ):
        vals = []
        for tag in sorted(cells):
            v = abs(cells[tag]["comparison"][key])
            vals.append(v)
        ax.bar(range(len(vals)), vals, color="steelblue")
        ax.axhline(tol, color="red", ls="--", lw=1, label=f"tol={tol}")
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=45, fontsize=8)
        ax.set_yscale("log")
        ax.set_title(name)
        ax.legend(fontsize=8)
    fig.suptitle("Poiseuille gate errors vs pre-declared tolerances")
    fig.tight_layout()
    p = os.path.join(FIG, "fig2_poiseuille_gates.png")
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig3_laplace(laplace: dict | None) -> str:
    """Delta p vs 1/R with the sigma/R line (Young-Laplace)."""
    fig, ax = plt.subplots(figsize=(8, 6))
    if laplace and "levels" in laplace:
        for lvl in laplace["levels"]:
            G = lvl["G_12"]
            xs, ys = [], []
            for case in lvl.get("cases", []):
                xs.append(1.0 / case["radius"])
                ys.append(case["dp"])
            ax.plot(xs, ys, "o", label=f"G_12={G:.3f}")
            # sigma/R line
            r = lvl["sigma_fit"]
            xs2 = [min(xs), max(xs)]
            ax.plot(xs2, [r * x for x in xs2], "--", lw=1,
                    label=f"sigma_fit/R (G={G:.3f})")
    ax.set_xlabel("1/R")
    ax.set_ylabel("Delta p")
    ax.set_title("Young-Laplace: Delta p vs 1/R (radius independence)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(FIG, "fig3_laplace.png")
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig4_spurious_baseline(laplace: dict | None) -> str:
    """Spurious-current baseline table (grid x coupling)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    if laplace and "spurious_baseline" in laplace:
        rows = laplace["spurious_baseline"].get("rows", [])
        xs = [f"n={r['n']}/G={r['G_12']:.3f}" for r in rows]
        ys = [r.get("spurious_ratio", r.get("u_max", 0)) for r in rows]
        ax.bar(range(len(xs)), ys, color="coral")
        ax.axhline(0.005, color="red", ls="--", lw=1, label="tol=0.005")
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(xs, rotation=45, fontsize=8)
        ax.set_yscale("log")
        ax.set_title("Spurious-current baseline: S/u_max per (grid x coupling)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(FIG, "fig4_spurious_baseline.png")
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> int:
    cells = _poiseuille_cells()
    laplace = None
    lp = os.path.join(ART, "laplace.json")
    if os.path.exists(lp):
        laplace = _load(lp)
    paths = {
        "fig1": fig1_profiles(cells),
        "fig2": fig2_gates(cells),
        "fig3": fig3_laplace(laplace),
        "fig4": fig4_spurious_baseline(laplace),
    }
    print(json.dumps(paths, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
