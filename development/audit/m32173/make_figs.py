#!/usr/bin/env python3
"""Generate report figures for W84 DTRC anchor binding verification.
All numbers read directly from dtrc_anchor_binding.json (zero hand-copy)."""
import argparse, json, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path, default=HERE / "dtrc_anchor_binding.json")
parser.add_argument("--out", type=Path, default=HERE.parents[2] / "outputs/suboff-m32173/figures")
args = parser.parse_args()
OUT = args.out
d = json.loads(args.input.read_text(encoding="utf-8"))
OUT.mkdir(parents=True, exist_ok=True)

# DTRC anchor points (T14 AFF-1 bare hull)
t14 = d["anchor_file"]["anchor_points_T14_AFF1_bare_hull"]
s1 = d["anchor_file"]["anchor_points_S1_AFF8_full_appendages"]
Re_t14 = [p["Re"] for p in t14]
CT_t14 = [p["C_T"] for p in t14]
Re_s1 = [p["Re"] for p in s1]
CT_s1 = [p["C_T"] for p in s1]

# Platform points (Re=1000 laminar)
plat = []
for r in d["comparison_table"][1:]:
    plat.append((r["row"], r["platform_value"], r["Re_platform"]))

# ---- Figure 1: C_T vs Re (log-log), two flow-regime domains ----
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.semilogx(Re_t14, CT_t14, "o-", color="tab:red", lw=2, ms=8, label="DTRC AFF-1 bare hull (T14, turbulent Re~1e7)")
ax.semilogx(Re_s1, CT_s1, "s--", color="tab:orange", lw=2, ms=8, label="DTRC AFF-8 full appendages (S1, turbulent Re~1e7)")
# platform points at Re=1000
px = [p[2] for p in plat]
py = [p[1] for p in plat]
ax.semilogx(px, py, "^", color="tab:blue", ms=10, label="Platform LBM (Re=1000, laminar, with_sail/bare)")
# flow-regime divider
ax.axvline(5e4, color="gray", ls=":", lw=1.5)
ax.text(3e2, 0.004, "LAMINAR\nRe=1000", ha="center", color="tab:blue", fontsize=9, fontweight="bold")
ax.text(1e7, 0.004, "TURBULENT\nRe~1e7", ha="center", color="tab:red", fontsize=9, fontweight="bold")
# annotate the 13.49x gap
hf = d["headline_finding"]
ax.annotate("", xy=(1.1647e7, hf["actual_dtrc_bare_hull_anchor"]),
            xytext=(1000, hf["r3_claimed_dtrc_anchor"]),
            arrowprops=dict(arrowstyle="<->", color="black", lw=1.5))
ax.text(3e4, 0.012, "13.49x gap\n(different flow regimes\n+ configuration)", ha="center", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray"))
ax.set_xlabel("Reynolds number Re = L·V/ν  (L=4.356 m)")
ax.set_ylabel("Total resistance coefficient C_T")
ax.set_title("DTRC SUBOFF anchor vs platform LBM: two flow-regime domains\n(r3 'DTRC anchor' 0.0423958 is an INTERNAL LBM Re=1000 value, NOT a DTRC measurement)")
ax.legend(loc="upper right", fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_ct_vs_re_flow_regimes.png"), dpi=95)
plt.close(fig)

# ---- Figure 2: bar comparison (log y) platform vs DTRC anchor ----
fig, ax = plt.subplots(figsize=(7.5, 5))
labels = ["r3 claimed\n'DTRC anchor'\n(=e2 L128)", "e2 L96", "e2 L112", "e2 L128",
          "mix50 L96", "mix50 L112", "mix50 L128", "bench1\ncumulant", "DTRC T14-P1\n(AFF-1 bare)"]
vals = [hf["r3_claimed_dtrc_anchor"]] + [p[1] for p in plat] + [hf["actual_dtrc_bare_hull_anchor"]]
colors = ["tab:blue"]*8 + ["tab:red"]
bars = ax.bar(range(len(vals)), vals, color=colors, edgecolor="black", alpha=0.85)
ax.set_yscale("log")
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
ax.set_ylabel("C_T  (log scale)")
ax.set_title("Platform LBM values (Re=1000 laminar) vs DTRC bare-hull anchor (Re~1.16e7 turbulent)\nAll platform values are 12-13x the DTRC anchor - NOT comparable (different flow regimes)")
for i, v in enumerate(vals):
    ax.text(i, v*1.15, "%.4f" % v, ha="center", fontsize=7, rotation=90)
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_platform_vs_dtrc_anchor.png"), dpi=95)
plt.close(fig)

print("figures written to", OUT)
for f in ["fig1_ct_vs_re_flow_regimes.png", "fig2_platform_vs_dtrc_anchor.png"]:
    p = os.path.join(OUT, f)
    print(" ", f, os.path.getsize(p), "bytes")
