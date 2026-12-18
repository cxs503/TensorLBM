"""Analyze R2 pilot results for LBM-SPHERE-RE1000-SN (mission 30420).

Loads all pilot_*.json from evidence/, prints a summary table, and writes
figures (cd_vs_step, convergence) to figures/.  Zero-hand-copy: every
number in the table is read from the JSON meta.
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVID = os.path.join(HERE, "evidence")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

REF = 0.438288140019997
TOL_LO, TOL_HI = REF * 0.92, REF * 1.08

pilots = {}
for f in sorted(glob.glob(os.path.join(EVID, "pilot_*.json"))):
    d = json.load(open(f))
    m = d["meta"]
    key = f"D{m['D']}_u{m['u_lb']}_s{m['steps']}_d{m.get('down', 5)}"
    pilots[key] = {"meta": m, "hist": d["history"], "file": os.path.basename(f)}

print("=== R2 pilot summary (mission 30420) ===")
print(
    f"{'key':<28} {'D':>3} {'down':>4} {'steps':>6} {'Cd':>8} {'err%':>7} {'drift%':>7} {'div':>5} {'wall_s':>7}"
)
for key, p in sorted(pilots.items()):
    m = p["meta"]
    cd = m.get("cd_mean", float("nan"))
    err = m.get("rel_err_pct", float("nan"))
    drift = m.get("drift_pct", float("nan"))
    print(
        f"{key:<28} {m['D']:>3} {m.get('down', 5):>4} {m['steps']:>6} "
        f"{cd:>8.4f} {err:>7.2f} {drift:>7.2f} {str(m['diverged']):>5} {m['wall_s']:>7.1f}"
    )

# ---- Fig 1: Cd vs step (time history, finite runs only) ----
fig, ax = plt.subplots(figsize=(8, 5))
for key, p in sorted(pilots.items()):
    m = p["meta"]
    if m["diverged"]:
        continue
    h = p["hist"]
    steps = [e["step"] for e in h if np.isfinite(e["cd"])]
    cd = [e["cd"] for e in h if np.isfinite(e["cd"])]
    ax.plot(steps, cd, "-", lw=1.2, label=f"{key} (Cd={m['cd_mean']:.4f})")
ax.axhline(REF, color="k", ls="--", lw=1.5, label=f"S-N ref {REF:.4f}")
ax.axhspan(TOL_LO, TOL_HI, color="green", alpha=0.15, label="8% gate")
ax.set_xlabel("lattice step")
ax.set_ylabel("C_D (instantaneous, BFL ledger)")
ax.set_title("LBM-SPHERE-RE1000-SN R2: sphere drag time history (Re=1000)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "cd_vs_step_r2.png"), dpi=150)
plt.close(fig)

# ---- Fig 2: time-dependence at D=24 (u=0.05, down=5) ----
fig, ax = plt.subplots(figsize=(7, 4.5))
pts = []
for key, p in pilots.items():
    m = p["meta"]
    if m["D"] == 24 and m["u_lb"] == 0.05 and m.get("down", 5) == 5 and not m["diverged"]:
        pts.append((m["steps"], m["rel_err_pct"]))
pts.sort()
if pts:
    steps = [x[0] for x in pts]
    errs = [x[1] for x in pts]
    ax.plot(steps, errs, "o-", color="tab:blue", lw=1.5)
    ax.axhline(8, color="k", ls="--", lw=1.2, label="8% gate")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("steps")
    ax.set_ylabel("rel error vs S-N (%)")
    ax.set_title("Time-dependence (D=24, u=0.05, down=5D)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "convergence_r2.png"), dpi=150)
plt.close(fig)

print("figures written:", os.listdir(FIG))
