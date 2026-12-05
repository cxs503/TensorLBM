#!/usr/bin/env python3
"""m29232 audit figure: CASE-BACKSTEP-FVM-RE100 benchmark vs got (shear-zero caliper vs stream function).

Reads the tau-matched ladder from benchmarks/pending/backward_step/result.json
(never hand-copied) and plots both observables against the Armaly/Erturk anchors
with the registered 10%/5% tolerance bands.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
FIG = REPO / "outputs/backward_step_re100/m29232"
FIG.mkdir(parents=True, exist_ok=True)

res = json.loads((REPO / "benchmarks/pending/backward_step/result.json").read_text())
rows = res["ladder_tau_matched"]["rows"]

ARMALY = 3.05
ERTURK = 2.878

fig, ax = plt.subplots(figsize=(8, 5))
hs = [r["h_i"] for r in rows]
row1 = [r["xr_row1"] for r in rows]
psi = [r["xr_psi"] for r in rows]

ax.plot(hs, row1, "bo-", lw=2, ms=8, label="shear-zero caliper (registered metric)")
ax.plot(hs, psi, "rs-", lw=2, ms=8, label="stream function (m22680 PASS basis)")
ax.axhline(ARMALY, color="green", ls="--", lw=1.5, label=f"Armaly 1983 ({ARMALY})")
ax.axhline(ERTURK, color="orange", ls="--", lw=1.5, label=f"Erturk 2008 ({ERTURK})")

# tolerance bands (10% primary, 5% cross)
ax.axhspan(ARMALY * 0.9, ARMALY * 1.1, alpha=0.08, color="green", label="±10% (Armaly)")
ax.axhspan(ERTURK * 0.95, ERTURK * 1.05, alpha=0.08, color="orange", label="±5% (Erturk)")

for r in rows:
    ax.annotate(f"{r['xr_row1']:.3f}", (r["h_i"], r["xr_row1"]), textcoords="offset points",
                xytext=(0, -14), fontsize=8, color="blue")
    ax.annotate(f"{r['xr_psi']:.3f}", (r["h_i"], r["xr_psi"]), textcoords="offset points",
                xytext=(0, 10), fontsize=8, color="red")

ax.set_xlabel("h_in (grid cells)")
ax.set_ylabel("X1 / s (reattachment length)")
ax.set_title("CASE-BACKSTEP-FVM-RE100: registered metric vs m22680 PASS basis (Re=100)")
ax.legend(loc="lower right", fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
out = FIG / "audit_benchmark_vs_got.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
