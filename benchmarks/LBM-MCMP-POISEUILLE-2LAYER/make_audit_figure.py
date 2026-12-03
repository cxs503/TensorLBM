"""Generate re-audit figures for LBM-MCMP-POISEUILLE-2LAYER (m29585).

Reads the independent re-run output and the from-scratch closed-form,
plots the velocity profile (sim vs both wall-convention analytic refs)
and the Q_total error bar chart. Zero hand-typed numbers.
"""

import json, os, math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
rec = json.load(open(os.path.join(ROOT, "runs", "mcmp_poiseuille_ny33.json")))
run = rec["run"]
ny = 33
y = list(range(ny))
u_sim = run["u_profile_mix"]

# from-scratch closed-form (independent), both conventions
G = 5e-5
NU_LO, NU_UP = 1 / 6, 1 / 12


def solve(H, h):
    a_lo = -G / (2 * NU_LO)
    a_up = -G / (2 * NU_UP)
    k = NU_UP / NU_LO
    b_up = (a_up * (h * h - H * H) - a_lo * h * h) / (H - h + k * h)
    b_lo = k * b_up
    c_up = -a_up * H * H - b_up * H
    prof = []
    for j in range(ny):
        yy = float(j)
        prof.append(a_lo * yy * yy + b_lo * yy if yy <= h else a_up * yy * yy + b_up * yy + c_up)
    return prof


hw = solve(31.0, 15.5)
cc = solve(32.0, 16.0)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].plot(y, u_sim, "o-", ms=4, lw=1.4, color="tab:blue", label="LBM sim (u_mix, 30000 steps)")
ax[0].plot(y, hw, "--", lw=1.6, color="tab:green", label="closed-form half-way (H=31,h=15.5)")
ax[0].plot(y, cc, ":", lw=1.6, color="tab:red", label="closed-form cell-centre (H=32,h=16)")
ax[0].axvline(15.5, color="gray", ls="-.", lw=0.8)
ax[0].axvline(16.0, color="gray", ls="-.", lw=0.8)
ax[0].set_xlabel("row y")
ax[0].set_ylabel("u_mix (lattice units)")
ax[0].set_title("Two-layer Poiseuille velocity profile (ny=33)")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

comp = rec["comparison"]
tags = ["halfway/component", "halfway/mixture", "cellcentre/component", "cellcentre/mixture"]
errs = [comp[t]["err_Q_mix"] * 100 for t in tags]
cols = ["tab:green", "tab:orange", "tab:red", "tab:purple"]
bars = ax[1].bar(range(4), errs, color=cols, alpha=0.85)
ax[1].axhline(5, color="k", ls="--", lw=1)
ax[1].axhline(-5, color="k", ls="--", lw=1)
ax[1].axhline(0, color="k", lw=0.8)
for i, e in enumerate(errs):
    ax[1].text(i, e + (0.4 if e >= 0 else -0.9), f"{e:+.2f}%", ha="center", fontsize=8)
ax[1].set_xticks(range(4))
ax[1].set_xticklabels(["hw/comp", "hw/mixt", "cc/comp", "cc/mixt"], fontsize=8)
ax[1].set_ylabel("err Q_total (%)")
ax[1].set_title("Q_total error vs reference (gate = ±5%)")
ax[1].grid(alpha=0.3, axis="y")

fig.tight_layout()
out = os.path.join(HERE, "audit_figure.png")
fig.savefig(out, dpi=110)
print("saved", out)
