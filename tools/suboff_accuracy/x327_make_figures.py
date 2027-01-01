#!/usr/bin/env python3
"""X327: figure generator for the production-config GEMM-vs-eager equivalence report.

Plots (1) the per-cell relative field difference between the eager and GEMM paths
at the production configuration (L=12, 50 steps, fp64) and (2) the drag-coefficient
comparison.  Saves PNGs for the progress report.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)


def main() -> None:
    L, steps = 12.0, 50
    cfg = SuboffAdConfig(L=L, n_steps=steps, re=1000.0, u_in=0.06, device="cpu",
                         dtype="float64", solver="gemm", checkpoint=False)
    geom = SuboffAdGeometry(cfg.grid, {}, epsilon=cfg.epsilon, device="cpu", dtype=torch.float64)
    run_g = suboff_bare_hull_rollout(geom, cfg)
    cfg_e = SuboffAdConfig(L=L, n_steps=steps, re=1000.0, u_in=0.06, device="cpu",
                           dtype="float64", solver="eager", checkpoint=False)
    run_e = suboff_bare_hull_rollout(geom, cfg_e)

    # Per-cell relative field difference (direction-first, flattened over the 19 populations)
    fg = run_g.f.detach().cpu().numpy()
    fe = run_e.f.detach().cpu().numpy()
    denom = np.abs(fe).max(axis=0, keepdims=True).clip(min=1e-30)
    rel_diff = np.abs(fg - fe) / denom
    # Only fluid cells (w > 0.5) carry physical populations; solid interior is frozen
    w = run_g.weight.detach().cpu().numpy()
    fluid = w > 0.5

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    # Panel 1: histogram of per-cell relative field difference (fluid cells)
    ax = axes[0]
    vals = rel_diff[:, fluid].flatten()  # (19, n_fluid) -> 1D per-cell differences
    ax.hist(np.log10(vals + 1e-30), bins=40, color="steelblue", alpha=0.8)
    ax.set_xlabel("log10(per-cell |f_gemm - f_eager| / max|f_eager|)")
    ax.set_ylabel("cell count")
    ax.set_title(f"field rel diff (fluid cells), max={vals.max():.2e}")
    # Panel 2: drag coefficient (window-mean) comparison
    ax = axes[1]
    cd_g = float(suboff_drag_loss(run_g, cfg))
    cd_e = float(suboff_drag_loss(run_e, cfg_e))
    ax.bar(["GEMM", "eager"], [cd_g, cd_e], color=["coral", "seagreen"], width=0.5)
    ax.set_ylabel("C_d (window-mean, Ladd force)")
    ax.set_title(f"rel diff = {abs(cd_g - cd_e) / max(abs(cd_e), 1e-30):.2e}")
    fig.tight_layout()

    out = Path("docs/suboff_accuracy/X327_figure.png")
    fig.savefig(out, dpi=120)
    print(f"figure saved: {out}")

    # Also write the figure data for the report
    data = {
        "L": L, "steps": steps,
        "field_max_rel_diff": float(vals.max()),
        "cd_gemm": cd_g, "cd_eager": cd_e,
        "cd_rel_diff": float(abs(cd_g - cd_e) / max(abs(cd_e), 1e-30)),
        "n_fluid_cells": int(fluid.sum()),
    }
    Path("docs/suboff_accuracy/X327_figure_data.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )
    print("figure data written")


if __name__ == "__main__":
    main()
