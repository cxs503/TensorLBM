#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-CLOSURE — figure generator (matplotlib, PNG).

Produces the report figures from the zero-hand-copy results JSON:
    fig1_cd_vs_re.png   — C_D(Re) vs Schiller-Naumann / Stokes / Clift-Gauvin
    fig2_wake_field.png — velocity-field snapshot (wake contour) for Re=100
    fig3_mesh_refine.png— mesh-refinement convergence (C_D vs D)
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

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO_ROOT / "artifacts" / "LBM-SPHERE-DRAG-SN-CLOSURE"
FIG_DIR = REPO_ROOT / "docs" / "m34457" / "figures"


def cd_ref_schiller_naumann(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def cd_ref_stokes(re: float) -> float:
    return 24.0 / re


def cd_ref_clift_gauvin(re: float) -> float:
    return 24.0 / re * (1.0 + 0.1315 * re ** (0.82 - 0.05 * math.log10(re)))


def main() -> None:
    results_path = ARTIFACTS / "results.json"
    if not results_path.exists():
        print("ERROR: results.json not found", file=sys.stderr)
        sys.exit(1)
    results = json.loads(results_path.read_text())
    cases = results["cases"]
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Fig 1: C_D vs Re ----
    re_vals = []
    cd_vals = []
    for tag in (
        "Re01_D20",
        "Re1_D40",
        "Re100_D24",
        "Re100_D40",
        "Re200_D24",
        "Re300_D24",
        "Re500_D40",
        "Re700_D24",
        "Re1000_D24",
    ):
        if tag in cases:
            re_vals.append(cases[tag]["re_eff"])
            cd_vals.append(cases[tag]["Cd"])
    re_arr = np.array(re_vals)
    cd_arr = np.array(cd_vals)
    re_curve = np.logspace(-1, 3, 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(
        re_curve,
        [cd_ref_schiller_naumann(r) for r in re_curve],
        "k-",
        lw=1.5,
        label="Schiller-Naumann (ref)",
    )
    ax.semilogx(re_curve, [cd_ref_stokes(r) for r in re_curve], "k--", lw=1, label="Stokes 24/Re")
    ax.semilogx(
        re_curve,
        [cd_ref_clift_gauvin(r) for r in re_curve],
        "k:",
        lw=1,
        label="Clift-Gauvin (cross)",
    )
    ax.semilogx(re_arr, cd_arr, "ro", ms=6, label="LBM (BFL + wet-node MEM)")
    # 8% band around S-N
    sn_lo = [cd_ref_schiller_naumann(r) * 0.92 for r in re_curve]
    sn_hi = [cd_ref_schiller_naumann(r) * 1.08 for r in re_curve]
    ax.fill_between(re_curve, sn_lo, sn_hi, color="gray", alpha=0.2, label="±8% band")
    ax.set_xlabel("Re")
    ax.set_ylabel("C_D")
    ax.set_title("Sphere drag C_D(Re) — BFL closure scan vs references")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_cd_vs_re.png", dpi=150)
    plt.close(fig)
    print(f"fig1 -> {FIG_DIR / 'fig1_cd_vs_re.png'}")

    # ---- Fig 2: wake field (Re=100, D=40) ----
    field_path = ARTIFACTS / "Re100_D40_field.npz"
    if field_path.exists():
        d = np.load(field_path)
        ux = d["ux"]
        # mid-plane (z = nz//2)
        mid = ux.shape[0] // 2
        fig, ax = plt.subplots(figsize=(8, 4))
        im = ax.imshow(ux[mid].T, origin="lower", cmap="RdBu_r", aspect="auto")
        ax.set_xlabel("x (lu)")
        ax.set_ylabel("y (lu)")
        ax.set_title("Streamwise velocity u_x — mid-plane, Re=100 D=40")
        plt.colorbar(im, ax=ax, label="u_x")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig2_wake_field.png", dpi=150)
        plt.close(fig)
        print(f"fig2 -> {FIG_DIR / 'fig2_wake_field.png'}")
    else:
        print("fig2: no field snapshot (Re100_D40_field.npz not found) — skipped")

    # ---- Fig 3: mesh refinement ----
    if "Re100_D24" in cases and "Re100_D48" in cases:
        d24 = cases["Re100_D24"]
        d48 = cases["Re100_D48"]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([24, 48], [d24["Cd"], d48["Cd"]], "bo-", ms=8)
        ax.axhline(d24["Cd_ref_SN"], color="k", ls="--", label="S-N ref")
        ax.set_xlabel("D (sphere diameter, lattice units)")
        ax.set_ylabel("C_D")
        ax.set_title("Mesh refinement: Re=100, D=24 vs D=48")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig3_mesh_refine.png", dpi=150)
        plt.close(fig)
        print(f"fig3 -> {FIG_DIR / 'fig3_mesh_refine.png'}")
    else:
        print("fig3: mesh-refinement pair not in results — skipped")


if __name__ == "__main__":
    main()
