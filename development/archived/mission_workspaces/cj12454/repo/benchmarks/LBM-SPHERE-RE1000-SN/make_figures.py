"""Generate report figures for LBM-SPHERE-RE1000-SN (mission 29893)."""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

REF = 0.438288140019997
TOL_LO, TOL_HI = REF * 0.92, REF * 1.08

# ---- load pilots ----
pilots = {}
for f in sorted(glob.glob(os.path.join(RUNS, "pilot_*.json"))):
    d = json.load(open(f))
    m = d["meta"]
    key = f"D{m['D']}_s{m['steps']}"
    pilots[key] = {"meta": m, "hist": d["history"]}

# ---- Fig 1: Cd vs step (time history) ----
fig, ax = plt.subplots(figsize=(8, 5))
colors = {
    "D16_s1000": "tab:blue",
    "D24_s1000": "tab:green",
    "D32_s1000": "tab:orange",
    "D24_s3000": "tab:red",
}
for key, p in pilots.items():
    h = p["hist"]
    steps = [e["step"] for e in h]
    cd = [e["cd"] for e in h]
    ax.plot(
        steps,
        cd,
        "-",
        lw=1.2,
        label=f"{key} (Cd={p['meta']['cd_mean']:.4f})",
        color=colors.get(key),
    )
ax.axhline(REF, color="k", ls="--", lw=1.5, label=f"S-N ref {REF:.4f}")
ax.axhspan(TOL_LO, TOL_HI, color="green", alpha=0.15, label="8% gate")
ax.set_xlabel("lattice step")
ax.set_ylabel("C_D (instantaneous, BFL ledger)")
ax.set_title("LBM-SPHERE-RE1000-SN: sphere drag time history (Re=1000)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "cd_vs_step.png"), dpi=150)
plt.close(fig)

# ---- Fig 2: D-dependence (1k steps) + time-dependence (D=24) ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

# D-dependence at 1k steps
ds = []
errs = []
for key, p in pilots.items():
    if p["meta"]["steps"] == 1000:
        ds.append(p["meta"]["D"])
        errs.append(p["meta"]["rel_err_pct"])
order = np.argsort(ds)
ds = np.array(ds)[order]
errs = np.array(errs)[order]
ax1.plot(ds, errs, "o-", color="tab:red", lw=1.5)
ax1.axhline(8, color="k", ls="--", lw=1.2, label="8% gate")
ax1.axhline(0, color="gray", lw=0.8)
ax1.set_xlabel("resolution D (cells per diameter)")
ax1.set_ylabel("rel error vs S-N (%)")
ax1.set_title("D-dependence (1000 steps)")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8)

# Time-dependence at D=24
steps = []
errs2 = []
for key, p in pilots.items():
    if p["meta"]["D"] == 24:
        steps.append(p["meta"]["steps"])
        errs2.append(p["meta"]["rel_err_pct"])
order = np.argsort(steps)
steps = np.array(steps)[order]
errs2 = np.array(errs2)[order]
ax2.plot(steps, errs2, "o-", color="tab:blue", lw=1.5)
ax2.axhline(8, color="k", ls="--", lw=1.2, label="8% gate")
ax2.axhline(0, color="gray", lw=0.8)
ax2.set_xlabel("steps")
ax2.set_ylabel("rel error vs S-N (%)")
ax2.set_title("Time-dependence (D=24)")
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8)

fig.suptitle("LBM-SPHERE-RE1000-SN: convergence (all pilots outside 8% gate)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "convergence.png"), dpi=150)
plt.close(fig)

print("figures written:", os.listdir(FIG))
