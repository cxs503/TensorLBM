#!/usr/bin/env python3
"""m29205 audit: render audit figures from the committed R4 table (zero hand-typing)."""
import csv
import base64
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("docs/m29205/table_r4.csv")))
base = [r for r in rows if r["tau"] == "0.8"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
arms = ["nt_post", "nt_pre", "naive_eps"]
colors = {"nt_post": "tab:red", "nt_pre": "tab:blue", "naive_eps": "tab:green"}
for arm in arms:
    for ny in ("16", "24"):
        pts = sorted(
            [(float(r["eps_s"]), float(r["profile_l2_pct"]))
             for r in base if r["arm"] == arm and r["ny"] == ny],
            key=lambda p: p[0],
        )
        ls = "-" if ny == "16" else "--"
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=colors[arm],
                marker="o", ms=4, label=f"{arm} ny={ny}")
ax.axhline(3.0, color="k", lw=0.8, ls=":", label="3% internal target")
ax.axhline(15.0, color="k", lw=1.2, ls="-.", label="15% owner ceiling")
ax.set_xlabel("eps_s (sub-cell solid fraction)")
ax.set_ylabel("profile L2 error vs analytic Couette [%]")
ax.set_title("R4 moving sub-cell wall: profile L2 error (tau=0.8)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7, ncol=2)

ax = axes[1]
for arm in ("nt_post", "naive_eps"):
    for ny in ("16", "24"):
        pts = sorted(
            [(float(r["eps_s"]), float(r["u_wall_recovered"]))
             for r in base if r["arm"] == arm and r["ny"] == ny],
            key=lambda p: p[0],
        )
        ls = "-" if ny == "16" else "--"
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=colors[arm],
                marker="s", ms=4, label=f"{arm} ny={ny}")
ax.axhline(1.0, color="k", lw=0.8, ls=":", label="u_wall = U (exact)")
ax.set_xlabel("eps_s (sub-cell solid fraction)")
ax.set_ylabel("u_wall_recovered (fit at y_b, /U)")
ax.set_title("Recovered wall velocity (tau=0.8)")
ax.set_xscale("log")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7, ncol=2)

fig.tight_layout()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=140)
png_b64 = base64.b64encode(buf.getvalue()).decode()
open("docs/m29205/fig_audit_m21235.png", "wb").write(buf.getvalue())
open("docs/m29205/fig_audit_m21235.b64", "w").write(png_b64)
print("figure bytes:", len(buf.getvalue()))

# programmatic number extraction for the report (zero hand-typing)
def got(arm, ny, eps, col):
    for r in base:
        if r["arm"] == arm and r["ny"] == ny and r["eps_s"] == eps:
            return r[col]
    return None

nums = {}
for arm in ("nt_post", "nt_pre", "naive_eps"):
    for eps in ("0.25", "0.5", "0.75", "1.0"):
        nums[f"{arm}_{eps}"] = {
            "l2_16": got(arm, "16", eps, "profile_l2_pct"),
            "l2_24": got(arm, "24", eps, "profile_l2_pct"),
            "uwall_16": got(arm, "16", eps, "u_wall_recovered"),
        }
import json
open("docs/m29205/nums_r4.json", "w").write(json.dumps(nums, indent=1))
print(json.dumps(nums, indent=1))
