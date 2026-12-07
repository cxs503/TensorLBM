#!/usr/bin/env python3
"""LBM-SPHERE-DRAG — report figures (matplotlib, zero hand-copy).

Usage::

    python3 benchmarks/LBM-SPHERE-DRAG/make_figures.py \
        --results runs/LBM-SPHERE-DRAG/results.json \
        --case benchmarks/LBM-SPHERE-DRAG/case.json \
        --out runs/LBM-SPHERE-DRAG/figures

Figures:
  fig1_cd_vs_step.png  — Cd_MEM time history per case vs Schiller-Naumann line
  fig2_cd_vs_re.png    — Cd vs Re: measured points vs SN correlation curve
  fig3_field.png       — final |u| mid-plane contour (if final_field.npz present)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def sn_cd(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def load_forces(case_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    p = case_dir / "forces.csv"
    steps, cd = [], []
    with open(p) as fh:
        for row in csv.DictReader(fh):
            steps.append(int(row["step"]))
            cd.append(float(row["cd_mem"]))
    return np.array(steps), np.array(cd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    results = json.loads(Path(args.results).read_text())
    case = json.loads(Path(args.case).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref_map = {int(r["re"]): r["value"] for r in case["ref"]}

    # ── fig 1: Cd vs step ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {10: "tab:blue", 50: "tab:orange", 100: "tab:red"}
    for c in results["cases"]:
        re = int(c["Re"])
        d = Path(c["output_dir"])
        steps, cd = load_forces(d)
        ax.plot(steps, cd, color=colors.get(re, "k"), lw=0.8,
                label=f"Re={re}, D={c['D_cells']} (MEM)")
        ax.axhline(ref_map[re], color=colors.get(re, "k"), ls="--", lw=1.0,
                   label=f"SN ref Re={re}: {ref_map[re]:.4f}")
    ax.set_xlabel("lattice step")
    ax.set_ylabel("Cd (Ladd MEM)")
    ax.set_title("Sphere drag: Cd time history vs Schiller-Naumann")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig1_cd_vs_step.png", dpi=140)
    plt.close(fig)

    # ── fig 2: Cd vs Re ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    re_curve = np.logspace(np.log10(1), np.log10(300), 200)
    ax.plot(re_curve, [sn_cd(r) for r in re_curve], "k-", lw=1.5,
            label="Schiller-Naumann (1933)")
    for c in results["cases"]:
        re = int(c["Re"])
        got = c["got"]["Cd_MEM_last100"]
        ax.plot(re, got, "o", ms=9, color=colors.get(re, "k"),
                markeredgecolor="k")
        ax.annotate(
            f"D={c['D_cells']}\n{got:.3f} vs {ref_map[re]:.3f}",
            (re, got), textcoords="offset points", xytext=(8, 8), fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Re")
    ax.set_ylabel("Cd")
    ax.set_title("Sphere drag coefficient vs Reynolds number")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out / "fig2_cd_vs_re.png", dpi=140)
    plt.close(fig)

    # ── fig 3: final field (if available) ───────────────────────────
    field = None
    for c in results["cases"]:
        p = Path(c["output_dir"]) / "final_field.npz"
        if p.exists():
            field = (p, int(c["Re"]))
            break
    if field is not None:
        p, re = field
        z = np.load(p)
        rho, ux, uy, uz = z["rho"], z["ux"], z["uy"], z["uz"]
        ny = rho.shape[1]
        mid = ny // 2
        u = np.sqrt(ux[:, mid, :]**2 + uy[:, mid, :]**2 + uz[:, mid, :]**2)
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(u.T, origin="lower", aspect="auto", cmap="viridis",
                       extent=[0, u.shape[2], 0, u.shape[0]])
        ax.set_xlabel("x (cells)")
        ax.set_ylabel("z (cells)")
        ax.set_title(f"Final |u| mid-plane (y=ny/2), Re={re}")
        fig.colorbar(im, ax=ax, label="|u| (lattice units)")
        fig.tight_layout()
        fig.savefig(out / "fig3_field.png", dpi=140)
        plt.close(fig)
    else:
        print("no final_field.npz found — fig3 skipped")

    print(f"figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
