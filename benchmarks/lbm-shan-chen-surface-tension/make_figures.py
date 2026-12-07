#!/usr/bin/env python
"""Generate benchmark figures: dp vs 1/R linearity + pressure profile.

Reads ``results.json`` (zero hand-copy) and writes ``figures/*.png``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

with open(HERE / "results.json") as fh:
    res = json.load(fh)

rows = res["rows"]
R = np.array([r["R_eq"] for r in rows])
dp = np.array([r["dp_eos"] for r in rows])
x = 1.0 / R
sigma_o = res["fit_eos"]["sigma_through_origin"]
sigma_f = res["fit_eos"]["sigma_free_intercept"]
b = res["fit_eos"]["intercept"]

# --- Figure 1: dp vs 1/R (Laplace linearity) -------------------------------
fig, ax = plt.subplots(figsize=(6, 4.5))
xs = np.linspace(x.min() * 0.8, x.max() * 1.2, 100)
ax.plot(xs, sigma_o * xs, "k--", lw=1, label=f"$\\sigma_{{origin}}$={sigma_o:.4f}")
ax.plot(xs, sigma_f * xs + b, "r-", lw=1.5, label=f"$\\sigma_{{free}}$={sigma_f:.4f}, $b$={b:.2e}")
ax.plot(x, dp, "o", ms=8, color="tab:blue", zorder=5)
for i, r in enumerate(rows):
    ax.annotate(
        f"$R_{{eq}}$={r['R_eq']:.1f}\n$\\sigma_i$={r['sigma_eos']:.4f}",
        (x[i], dp[i]),
        textcoords="offset points",
        xytext=(8, -14),
        fontsize=8,
    )
ax.set_xlabel("$1/R_{eq}$  (lattice$^{-1}$)")
ax.set_ylabel("$\\Delta p$  (lattice)")
ax.set_title(
    "Shan-Chen Laplace law: $\\Delta p = \\sigma / R$\n"
    f"$R^2$={res['fit_eos']['R2']:.5f}, "
    f"max dev={res['fit_eos']['max_abs_dev_pct_through_origin']:.2f}%"
)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "laplace_linearity.png", dpi=150)
print("wrote", OUT / "laplace_linearity.png")

# --- Figure 2: per-radius sigma_i vs fitted sigma ---------------------------
fig, ax = plt.subplots(figsize=(6, 4))
sig_i = np.array([r["sigma_eos"] for r in rows])
dev = (sig_i - sigma_o) / sigma_o * 100.0
ax.bar([f"R={r['R_init']:.0f}" for r in rows], dev, color="tab:blue", alpha=0.8)
ax.axhline(0, color="k", lw=1)
ax.axhline(5, color="r", ls="--", lw=1, label="+5% (criterion)")
ax.axhline(-5, color="r", ls="--", lw=1)
ax.set_ylabel("$\\sigma_i$ deviation from $\\sigma_{origin}$ (%)")
ax.set_title(f"Per-radius consistency (max {np.abs(dev).max():.2f}%)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "sigma_consistency.png", dpi=150)
print("wrote", OUT / "sigma_consistency.png")
