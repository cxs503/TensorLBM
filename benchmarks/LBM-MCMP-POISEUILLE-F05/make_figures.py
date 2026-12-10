"""Generate report figures for LBM-MCMP-POISEUILLE-F05 (round 2).

Zero hand-copy: every curve is read from
  runs/mcmp_poiseuille_f05_r3_fixed.json  (30k R2 run)
  runs/f05_long.json                (100k steady-state diagnostic, R2)
  ref.json                          (verified closed-form refs, H=31)
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

run = json.load(open(os.path.join(ROOT, "runs", "mcmp_poiseuille_f05_r3_fixed.json")))
try:
    long = json.load(open(os.path.join(ROOT, "runs", "f05_long.json")))
except Exception:
    long = {}
ref = json.load(open(os.path.join(HERE, "ref.json")))

G, nu, H = 5e-5, 1.0 / 6.0, 31.0
ny = 33
y = np.arange(ny)
u_ana = (G / (2 * nu)) * (y - 0.5) * (H - (y - 0.5))  # parabola, no-slip at 0.5 & H+0.5
u_ana = np.clip(u_ana, 0, None)

# ---- Fig 1: velocity profile vs analytic (30k R2) ----
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(y, u_ana, "k-", lw=2, label="analytic parabola (H=31)")
ax.plot(
    y,
    run["u_profile_mix"],
    "o-",
    ms=3,
    color="tab:red",
    label=f"LBM 30k steps (steady={run['gates'].get('steady')})",
)
ax.axhline(ref["refs"]["u_max"], color="k", ls=":", lw=1)
ax.text(2, ref["refs"]["u_max"] * 1.02, f"u_max ref={ref['refs']['u_max']:.4f}", fontsize=8)
ax.set_xlabel("y (row)")
ax.set_ylabel("u_x (lattice units)")
ax.set_title("F05 R3 (tau_upper fixed): streamwise velocity profile vs closed-form (M=1, f=0.5)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "profile.png"), dpi=100)
plt.close(fig)

# ---- Fig 2: convergence trend (100k diagnostic) ----
if long and long.get("history"):
    h = [x for x in long["history"] if x.get("finite")]
    steps = [x["step"] for x in h]
    q = [x["Q1"] + x["Q2"] for x in h]
    um = [x["u_max"] for x in h]
    sp = [x["spurious"] for x in h]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].plot(steps, q, "-o", ms=2, color="tab:red")
    axes[0].axhline(ref["refs"]["Q_total"], color="k", ls=":", lw=1)
    axes[0].set_title("Q1+Q2 (per-component sum)")
    axes[0].set_xlabel("step")
    axes[1].plot(steps, um, "-o", ms=2, color="tab:blue")
    axes[1].axhline(ref["refs"]["u_max"], color="k", ls=":", lw=1)
    axes[1].set_title("u_max (per-component)")
    axes[1].set_xlabel("step")
    axes[2].plot(steps, sp, "-o", ms=2, color="tab:green")
    axes[2].axhline(0.005 * ref["refs"]["u_max"], color="k", ls=":", lw=1)
    axes[2].set_title("spurious max|u_y|")
    axes[2].set_xlabel("step")
    for a in axes:
        a.grid(alpha=0.3)
    fig.suptitle(
        "F05 R3 (tau_upper fixed): 100k-step convergence (plateaus, still above analytic)", y=1.02
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "convergence.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)

# ---- Fig 3: interface (alpha) profile ----
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(
    run["alpha_profile"],
    y,
    "-o",
    ms=3,
    color="tab:purple",
    label=f"alpha (heavy fraction) 30k, phi_contrast={run.get('phi_contrast', float('nan')):.3f}",
)
ax.axhline(16.0, color="k", ls=":", lw=1)
ax.text(0.02, 16.4, "tanh centre = 16.0", fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("alpha (heavy fraction)")
ax.set_ylabel("y (row)")
ax.set_title("F05 R3 (tau_upper fixed): interface profile (stays stratified)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "interface.png"), dpi=100)
plt.close(fig)

print("figures written to", FIG)
for f in sorted(os.listdir(FIG)):
    print(" ", f, os.path.getsize(os.path.join(FIG, f)), "bytes")
