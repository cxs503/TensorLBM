#!/usr/bin/env python3
"""Generate report figures for the ABB Inamuro wet-node XVAL from the
committed run artifacts (zero hand-copying: every number read from
artifacts/antibb_wetnode_verification.json).

Writes:
  artifacts/fig_profiles.png   velocity profiles vs analytic (2 resolutions)
  artifacts/fig_convergence.png  L2 error vs resolution + wall-offset fit
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ART = Path("artifacts/antibb_wetnode_verification.json")
d = json.loads(ART.read_text())


def runs(mode, wall_mode="antibb"):
    return [r for r in d["channel_runs"] if r["mode"] == mode and r["wall_mode"] == wall_mode]


def analytic(setup_row, delta=0.0):
    ny = setup_row["ny"]
    H = (ny - 1) + 2.0 * delta
    y = np.arange(ny, dtype=float) + delta
    if setup_row["mode"] == "poiseuille":
        # force * y * (H-y) / (2 nu); recover force from u_max_analytic
        # u_max = force*(H/2)^2/(2 nu)  ->  force = u_max*8 nu / H^2
        nu = setup_row["nu"]
        # u_max = force*H^2/(8 nu)  ->  force = u_max*8 nu/H^2
        force = setup_row["u_max_analytic"] * 8.0 * nu / H**2
        return force * y * (H - y) / (2.0 * nu)
    else:  # couette
        ub = 0.05
        return ub * (1.0 - y / H)


# ---- figure 1: velocity profiles vs analytic -------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, mode in zip(axes, ("poiseuille", "couette")):
    for r in runs(mode):
        ny = r["ny"]
        prof = np.array(r["profile"])
        exact = analytic(r)
        y = np.arange(ny)
        ax.plot(prof[1:-1], y[1:-1], "o-", ms=4, lw=1.2,
                label=f"ABB wet node  ny={ny}  (L2 {r['err_delta0']*100:.2f}%)")
        ax.plot(exact[1:-1], y[1:-1], "k--", lw=1.5, label="analytic" if ny == 17 else "")
    ax.set_xlabel(r"$u_x$ (lattice units)")
    ax.set_ylabel("row $y$")
    ax.set_title(f"steady {mode} (nu={runs(mode)[0]['nu']})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.suptitle("Inamuro anti-bounceback wet-node BC: steady channel velocity profiles", y=1.02)
fig.tight_layout()
fig.savefig("artifacts/fig_profiles.png", dpi=130, bbox_inches="tight")
print("wrote artifacts/fig_profiles.png")

# ---- figure 2: convergence + wall offset ------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for mode, mk in (("poiseuille", "o"), ("couette", "s")):
    rs = runs(mode)
    ny = [r["ny"] for r in rs]
    err = [r["err_delta0"] * 100 for r in rs]
    ax.loglog(ny, err, mk + "-", label=mode)
ax.axhline(15, color="r", ls=":", lw=1, label="15% acceptance")
ax.set_xlabel("channel height ny (rows)")
ax.set_ylabel("L2 relative error (%)")
ax.set_title("grid convergence (ABB wet node)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
for r in runs("poiseuille"):
    ax.scatter([r["ny"]], [r["wall_offset_fit"]], marker="o",
               label=f"ABB ny={r['ny']}")
ax.axhline(0.0, color="g", ls="--", lw=1, label="ABB claim: wall on node (0)")
ax.axhline(0.5, color="orange", ls="--", lw=1, label="halfway bounce-back (0.5)")
ax.set_xlabel("channel height ny (rows)")
ax.set_ylabel("fitted no-slip offset (lattice units)")
ax.set_title("effective wall position")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("artifacts/fig_convergence.png", dpi=130, bbox_inches="tight")
print("wrote artifacts/fig_convergence.png")

# ---- print the comparison table numbers (for the report) --------------------
print("\n=== comparison table (from artifacts) ===")
for r in d["channel_runs"]:
    print(f"{r['mode']:10s} {r['wall_mode']:8s} ny={r['ny']:3d} "
          f"err={r['err_delta0']*100:7.3f}%  u_max_num={r['u_max_numeric']:.6f} "
          f"u_max_ana={r['u_max_analytic']:.6f}  delta={r['wall_offset_fit']:+.4f} "
          f"steps={r['steps_used']}")
print("\n=== closure comparison ===")
for r in d["closure_comparison"]:
    print(f"closure={r['closure']:6s} err={r['err_delta0']*100:7.3f}% "
          f"wall_ux={r['wall_node_ux']:.5f} (target 0.05)")
print("\n=== controls ===")
print("no_bc_control:", json.dumps(d["no_bc_control"]))
print("collision_ablation:", json.dumps(d["collision_ablation"]))
fp = d["uniform_flow_fixed_point"]
print("fixed_point exact max_ux_err:", fp["exact"]["max_ux_error"],
      " linear max_ux_err:", fp["linear"]["max_ux_error"])
