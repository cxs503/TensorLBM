#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-RE10 — generate report figures from results.json (零手抄).

Figures:
  fig1: Cd vs step (force time history, last-100 mean annotated)
  fig2: Cd vs Re — Schiller-Naumann curve with the Re=10 point marked

Usage::

    python3 benchmarks/LBM-SPHERE-DRAG-RE10/make_figures.py \
        --results runs/LBM-SPHERE-DRAG-RE10/results.json \
        --out benchmarks/LBM-SPHERE-DRAG-RE10/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "figures"))
    args = ap.parse_args()

    results = json.loads(Path(args.results).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── fig1: Cd vs step (force time history) ─────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c in results["cases"]:
        tag = c["case"]
        forces_csv = Path(c["output_dir"]) / "forces.csv"
        if not forces_csv.exists():
            # fall back: reconstruct from results.json (no per-step history)
            ax.axhline(c["got"]["Cd_MEM_last100"], ls="--", lw=1.5, label=f"{tag} (last100 mean)")
            continue
        steps, cd = [], []
        with open(forces_csv) as fh:
            header = fh.readline().strip().split(",")
            for line in fh:
                row = line.strip().split(",")
                if len(row) < 2:
                    continue
                try:
                    steps.append(int(row[0]))
                    cd.append(float(row[1]))
                except ValueError:
                    continue
        ax.plot(steps, cd, lw=1.0, label=f"{tag} (per-step)")
        ax.axhline(
            c["got"]["Cd_MEM_last100"],
            ls="--",
            lw=1.5,
            label=f"{tag} last100={c['got']['Cd_MEM_last100']:.4f}",
        )
        ax.axhline(
            c["ref"]["Cd_SchillerNaumann"],
            ls=":",
            lw=1.5,
            color="k",
            label=f"SN ref={c['ref']['Cd_SchillerNaumann']:.4f}",
        )
    ax.set_xlabel("step")
    ax.set_ylabel("Cd (momentum exchange)")
    ax.set_title("LBM-SPHERE-DRAG-RE10 — Cd vs step (Re=10, D=40)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_cd_vs_step.png", dpi=150)
    plt.close(fig)

    # ── fig2: Cd vs Re — Schiller-Naumann curve with Re=10 point ──────────
    fig, ax = plt.subplots(figsize=(7, 4.5))
    re_curve = np.linspace(1, 100, 200)
    cd_curve = 24.0 / re_curve * (1.0 + 0.15 * re_curve**0.687)
    ax.plot(re_curve, cd_curve, lw=1.5, label="Schiller-Naumann")
    for c in results["cases"]:
        re = c["Re"]
        got = c["got"]["Cd_MEM_last100"]
        ref = c["ref"]["Cd_SchillerNaumann"]
        ax.plot(re, got, "o", ms=8, label=f"LBM Re={re:g} (got={got:.4f})")
        ax.plot(re, ref, "s", ms=6, mfc="none", mec="k", label=f"SN Re={re:g} (ref={ref:.4f})")
    ax.set_xlabel("Re")
    ax.set_ylabel("Cd")
    ax.set_title("LBM-SPHERE-DRAG-RE10 — Cd vs Re (Schiller-Naumann)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_cd_vs_re.png", dpi=150)
    plt.close(fig)

    print(f"figures -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
