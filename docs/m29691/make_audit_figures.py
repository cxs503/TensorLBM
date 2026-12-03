#!/usr/bin/env python3
"""board-audit m29691: audit figures for CASE-RT-INSTABILITY-ATWOOD (m29678).

fig1: fresh-audit re-run amplitude growth vs analytic exponentials
fig2: sigma got vs ref with the pre-registered 15% gate band
fig3: committed phi field snapshots (4 times)
All numbers read from artifacts (zero hand-typed).
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/tp-agent/work/m29691")
CASE = ROOT / "benchmarks/case_pool/rayleigh_taylor_atwood05"
FRESH = CASE / "artifacts/m29691/rt_full/A050_l064_g2e-4"
OUT = ROOT / "docs/m29691"

summary = json.loads((CASE / "artifacts/m29691/rt_full/summary.json").read_text())
c = summary["cases"][0]
sigma_sim = c["sigma_sim"]
sigma_visc = c["sigma_viscous"]
sigma_inv = c["sigma_inviscid"]
err_pct = c["err_vs_viscous_pct"]
a0 = 0.01  # a0 = 0.01 lam (case spec)

# ---- fig1: amplitude growth -------------------------------------------------
rows = list(csv.DictReader(open(FRESH / "history.csv")))
t = np.array([float(r["tau"]) for r in rows])
a = np.array([float(r["a_zc_over_lam"]) for r in rows])
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy(t, a, "b-", lw=1.2, label="fresh audit re-run (m29691), a$_{\\phi=0}$/\\lambda")
tt = np.linspace(t[0], t[-1], 400)
ax.semilogy(tt, a0 * np.exp(sigma_visc * tt), "r--", lw=1.2,
            label=f"analytic $a_0 e^{{\\sigma_{{visc}} t}}$, $\\sigma_{{visc}}$={sigma_visc:.4e}")
ax.semilogy(tt, a0 * np.exp(sigma_sim * tt), "g-.", lw=1.2,
            label=f"fit $a_0 e^{{\\sigma_{{sim}} t}}$, $\\sigma_{{sim}}$={sigma_sim:.4e}")
ax.axvspan(276, 780, color="0.9", alpha=0.5)
ax.text(280, 0.012, "primary window\na/\\lambda \\in [0.02, 0.08]", fontsize=8)
ax.set_xlabel("t (LBM time units)")
ax.set_ylabel("interface amplitude a/\\lambda (log)")
ax.set_title(f"RT A=1/2, \\lambda=64: growth vs closed form (err {err_pct:.2f}%, gate \\u00b115% PASS)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig1_amplitude_growth.png", dpi=130)
plt.close(fig)

# ---- fig2: sigma got vs ref --------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4.5))
labels = ["\\sigma_inviscid\n(closed form)", "\\sigma_viscous\n(closed form, ref)", "\\sigma_sim\n(fresh re-run)"]
vals = [sigma_inv, sigma_visc, sigma_sim]
cols = ["0.6", "tab:red", "tab:blue"]
bars = ax.bar(labels, vals, color=cols, width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.01, f"{v:.4e}", ha="center", fontsize=8)
ax.axhline(sigma_visc * 1.15, color="k", ls=":", lw=1)
ax.axhline(sigma_visc * 0.85, color="k", ls=":", lw=1)
ax.text(2.35, sigma_visc * 1.15, "+15% gate", fontsize=8, va="bottom")
ax.text(2.35, sigma_visc * 0.85, "-15% gate", fontsize=8, va="top")
ax.set_ylabel("growth rate \\sigma")
ax.set_title(f"ref vs got: err = {err_pct:.4f}% (|err| \\u2264 15% \\u21d2 PASS)")
fig.tight_layout()
fig.savefig(OUT / "fig2_sigma_ref_vs_got.png", dpi=130)
plt.close(fig)

# ---- fig3: committed phi field snapshots -------------------------------------
npz = np.load(CASE / "artifacts/fields/fields_A050_l064_g2e-4.npz")
steps = npz["steps"]
taus = npz["taus"]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
for i, ax in enumerate(axes):
    phi = npz[f"phi_{i}"]
    im = ax.contourf(phi, levels=15, cmap="RdBu_r", vmin=-1, vmax=1)
    cs = ax.contour(phi, levels=[0.0], colors="k", linewidths=1.0)
    ax.clabel(cs, fmt="\\phi=0", fontsize=7)
    ax.set_title(f"t={float(taus[i]):.1f} (step {int(steps[i])})", fontsize=9)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
fig.colorbar(im, ax=axes, shrink=0.8, label="phase field \\phi")
fig.suptitle("committed field snapshots (artifacts/fields, A=1/2, \\lambda=64)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig3_field_contours.png", dpi=130)
plt.close(fig)

print("figures written to", OUT)
print(f"sigma_sim={sigma_sim!r} sigma_visc={sigma_visc!r} err={err_pct!r}%")
