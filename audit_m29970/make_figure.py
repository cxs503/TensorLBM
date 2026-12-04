#!/usr/bin/env python3
"""m29988 board-audit figure: Laplace-law verification + report-bug discrepancy (EN labels)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

SRC = Path("/root/tp-agent/work/m29970/benchmarks/case_pool/mcmp_laplace/artifacts/summary.json")
OUT = Path("/root/tp-agent/work/m29988/audit_m29970/figures")
OUT.mkdir(parents=True, exist_ok=True)

s = json.loads(SRC.read_text())
lv = s["levels"][0]  # G=-2.5 hero

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

radii = [p["radius"] for p in lv["per_point"]]
sig_i = [p["sigma_i"] for p in lv["per_point"]]
sig_fit = lv["sigma_origin"]
rel = [100 * (p["sigma_i"] - sig_fit) / sig_fit for p in lv["per_point"]]

ax[0].scatter(radii, sig_i, s=80, c="tab:blue", label=r"$\sigma_i=\Delta p_i R_i$ (measured)")
ax[0].axhline(sig_fit, color="tab:red", ls="--", lw=1.5,
              label=f"$\\sigma_{{fit}}$ (through origin) = {sig_fit:.4f}")
for r, e in zip(radii, rel):
    ax[0].annotate(f"{e:+.2f}%", (r, sig_i[radii.index(r)]), textcoords="offset points",
                   xytext=(6, 8), fontsize=8)
ax[0].set_xlabel("measured radius $R$")
ax[0].set_ylabel(r"$\sigma_i = \Delta p_i \cdot R_i$")
ax[0].set_title("A. Laplace radius-independence (G=-2.5)\nall points within $\\pm$5% of $\\sigma_{fit}$")
ax[0].legend()
ax[0].grid(alpha=0.3)

reported = [-2054.201, -2106.125, -2123.868, -2138.581]  # from published report id=27355
true_rel = [1.705, 0.906, 1.799, 2.539]  # per_case_rel_err from summary.json
x = range(4)
w = 0.35
ax[1].bar([i - w / 2 for i in x], reported, w,
          label="published 'per-radius' rel_err (Route-B mislabeled)", color="tab:red")
ax[1].bar([i + w / 2 for i in x], true_rel, w,
          label="true Laplace per-case rel_err", color="tab:green")
ax[1].set_xticks(list(x))
ax[1].set_xticklabels([f"R={r:.1f}" for r in radii])
ax[1].set_ylabel("relative error [%]")
ax[1].set_yscale("symlog", linthresh=10)
ax[1].axhline(5, color="k", ls=":", lw=1, label="5% tolerance")
ax[1].set_title("B. Report defect: 'per-radius' table rel_err column\nshows Route-B data (-2054%) instead of Laplace (1.7%)")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUT / "audit_m29970_findings.png", dpi=150)
print("saved", OUT / "audit_m29970_findings.png")
