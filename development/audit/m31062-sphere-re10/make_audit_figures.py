#!/usr/bin/env python3
"""m31062 (R2 independent re-audit) — report figures for BENCH-LBM-SPHERE-DRAG-RE10.

Reads the R2 re-run artifacts (runs/LBM-SPHERE-DRAG-RE10/results.json +
re10_d40/forces.csv) and writes:
  fig1_cd_vs_step.png  — Cd_MEM per sample (cd_mem column; NOTE: the case's
                         own make_figures.py plots row[1]=cd_pressure which is
                         all-zero in this engine build — see audit.json)
  fig2_cd_vs_re.png    — Schiller-Naumann curve + R2 got point + SN ref point
  fig3_windows.png     — sliding-window means vs step (convergence evidence)

Zero hand-copy: every number is read from the JSON/CSV artifacts.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "runs" / "LBM-SPHERE-DRAG-RE10"
OUT = RUNS / "m31062_figures"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = json.loads((RUNS / "results.json").read_text())
    c = results["cases"][0]
    ref = c["ref"]["Cd_SchillerNaumann"]
    got = c["got"]["Cd_MEM_last100"]

    forces_csv = Path(c["output_dir"]) / "forces.csv"
    steps, cd = [], []
    with open(forces_csv) as fh:
        for row in csv.DictReader(fh):
            steps.append(int(row["step"]))
            cd.append(float(row["cd_mem"]))
    steps = np.array(steps)
    cd = np.array(cd)

    # ── fig1: Cd_MEM vs step ───────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(steps, cd, lw=0.9, label="Cd_MEM per sample (every 10 steps)")
    ax.axhline(got, ls="--", lw=1.5, label=f"last-100 mean = {got:.5f} (R2 re-run)")
    ax.axhline(ref, ls=":", lw=1.5, color="k", label=f"Schiller-Naumann ref = {ref:.5f}")
    ax.set_xlabel("step")
    ax.set_ylabel("Cd (momentum exchange, Ladd 1994 standard)")
    ax.set_title("LBM-SPHERE-DRAG-RE10 — Cd vs step (Re=10, D=40, 4D domain)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_cd_vs_step.png", dpi=150)
    plt.close(fig)

    # ── fig2: Cd vs Re (SN curve + points) ────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4.5))
    re_curve = np.linspace(1, 100, 200)
    cd_curve = 24.0 / re_curve * (1.0 + 0.15 * re_curve**0.687)
    ax.plot(re_curve, cd_curve, lw=1.5, label="Schiller-Naumann (1933)")
    ax.plot(
        10.0,
        got,
        "o",
        ms=9,
        color="tab:red",
        label=f"R2 re-run got = {got:.5f} (err {(got - ref) / ref * 100:+.3f}%)",
    )
    ax.plot(10.0, ref, "s", ms=7, mfc="none", mec="k", label=f"SN ref = {ref:.5f}")
    ax.set_xlabel("Re")
    ax.set_ylabel("Cd")
    ax.set_title("LBM-SPHERE-DRAG-RE10 — Cd vs Re")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_cd_vs_re.png", dpi=150)
    plt.close(fig)

    # ── fig3: sliding-window means (convergence) ──────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4.5))
    w = 50
    means = np.array([cd[i : i + w].mean() for i in range(0, len(cd) - w + 1, 5)])
    msteps = np.array(steps[0::5])[: means.size]
    ax.plot(msteps, means, lw=1.2, label=f"mean over {w} samples ({w * 10} steps)")
    ax.axhline(ref, ls=":", lw=1.5, color="k", label=f"SN ref = {ref:.5f}")
    ax.axhspan(ref * 0.92, ref * 1.08, color="green", alpha=0.12, label="±8% tolerance band")
    ax.set_xlabel("step (window start)")
    ax.set_ylabel("Cd window mean")
    ax.set_title("LBM-SPHERE-DRAG-RE10 — sliding-window Cd (steady-state evidence)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_windows.png", dpi=150)
    plt.close(fig)

    print(f"figures -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
