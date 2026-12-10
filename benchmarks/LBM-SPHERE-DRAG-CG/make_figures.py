#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-CG — C_D(Re) curve figure (numbers read from results.json)."""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def cd_clift_gauvin(re):
    return 24.0 / re * (1.0 + 0.1315 * re ** (0.82 - 0.05 * math.log10(re)))


def main() -> int:
    results_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("artifacts/LBM-SPHERE-DRAG-CG/results.json")
    )
    data = json.loads(results_path.read_text())
    cases = data["cases"]

    re_lbm = [c["re_eff"] for c in cases]
    cd_lbm = [c["cd_window"] for c in cases]
    re_ref = np.logspace(0.8, 2.4, 100)
    cd_ref = [cd_clift_gauvin(r) for r in re_ref]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(re_ref, cd_ref, "-", color="tab:orange", lw=2, label="Clift-Gauvin (1978) correlation")
    ax.plot(re_lbm, cd_lbm, "o", color="tab:blue", ms=8, label="TensorLBM (BFL, D3Q19+MRT)")
    for c in cases:
        ax.annotate(
            f"Re={c['re_eff']:.0f}\n{c['err_pct_cg']:+.1f}%",
            (c["re_eff"], c["cd_window"]),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=8,
        )
    # 5% band around the correlation
    cd_lo = [v * 0.95 for v in cd_ref]
    cd_hi = [v * 1.05 for v in cd_ref]
    ax.fill_between(re_ref, cd_lo, cd_hi, color="tab:orange", alpha=0.15, label="±5% band")
    ax.set_xscale("log")
    ax.set_xlabel("Reynolds number Re")
    ax.set_ylabel("Drag coefficient $C_D$")
    ax.set_title("Sphere drag $C_D(Re)$: TensorLBM vs Clift-Gauvin")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    out = results_path.parent / "fig_cd_vs_re.png"
    fig.savefig(out, dpi=150)
    print(f"figure -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
