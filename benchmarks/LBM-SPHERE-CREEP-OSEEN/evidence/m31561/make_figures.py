#!/usr/bin/env python3
"""Generate report figures for LBM-SPHERE-CREEP-OSEEN T1 rework2.

Reads ``runs/LBM-SPHERE-CREEP-OSEEN-convergence/postprocess/results.json`` (the
zero-hand-copy source) and produces:
  1. ``fig_convergence.png`` — Cd vs D (log-log) with Stokes/Oseen refs and
     the Richardson-extrapolated value.
  2. ``fig_error.png`` — relative error vs Stokes and Oseen per grid.

All numbers are read from results.json (no hand-copy).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[4]
RUN_ROOT = REPO_ROOT / "runs" / "LBM-SPHERE-CREEP-OSEEN-convergence"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=RUN_ROOT / "postprocess")
    output_dir = ap.parse_args().output_dir
    with (output_dir / "results.json").open() as f:
        rep = json.load(f)

    figs = []
    for re_key, v in rep["per_re"].items():
        ds = v["grids"]
        cds = v["Cd"]
        stokes = v["ref_Stokes"]
        oseen = v["ref_Oseen"]
        p = v["convergence"]["order_richardson"]
        cd_inf = v["convergence"]["Cd_extrapolated"]

        # Fig 1: convergence
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.loglog(ds, cds, "o-", color="tab:blue", label="LBM (wet-node MEM)")
        ax.axhline(stokes, color="tab:red", ls="--", label=f"Stokes 24/Re = {stokes:.1f}")
        ax.axhline(oseen, color="tab:green", ls=":", label=f"Oseen = {oseen:.1f}")
        ax.axhline(cd_inf, color="tab:purple", ls="-.", label=f"Richardson extrap = {cd_inf:.1f}")
        ax.set_xlabel("Sphere diameter D (cells)")
        ax.set_ylabel("Drag coefficient Cd")
        ax.set_title(
            f"{re_key} creeping-flow sphere drag — grid convergence\n(Richardson order p = {p:.2f})"
        )
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        out1 = output_dir / f"fig_convergence_{re_key.replace('Re', 're')}.png"
        fig.savefig(out1, dpi=150)
        figs.append(str(out1))

        # Fig 2: error per grid
        arms = v["arms"]
        err_st = [a["err_vs_Stokes_pct"] for a in arms]
        err_os = [a["err_vs_Oseen_pct"] for a in arms]
        fig, ax = plt.subplots(figsize=(7, 5))
        x = np.arange(len(ds))
        w = 0.35
        ax.bar(x - w / 2, err_st, w, label="vs Stokes", color="tab:red", alpha=0.7)
        ax.bar(x + w / 2, err_os, w, label="vs Oseen", color="tab:green", alpha=0.7)
        ax.axhline(0, color="k", lw=0.8)
        ax.axhline(15, color="k", ls="--", lw=0.8, label="±15 % gate")
        ax.axhline(-15, color="k", ls="--", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"D={d}" for d in ds])
        ax.set_ylabel("Relative error (%)")
        ax.set_title(f"{re_key} — Cd error vs Stokes / Oseen per grid")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out2 = output_dir / f"fig_error_{re_key.replace('Re', 're')}.png"
        fig.savefig(out2, dpi=150)
        figs.append(str(out2))

    print(json.dumps(figs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
