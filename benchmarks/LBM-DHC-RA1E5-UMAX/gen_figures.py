#!/usr/bin/env python3
"""Generate report figures for LBM-DHC-RA1E5-UMAX from dumped fields (zero hand-copy)."""

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "runs")
FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)

ux = np.load(os.path.join(RUNS, "dhc_field_ux.npy"))
uy = np.load(os.path.join(RUNS, "dhc_field_uy.npy"))
T = np.load(os.path.join(RUNS, "dhc_field_T.npy"))
uxc = np.load(os.path.join(RUNS, "dhc_centerline_ux.npy"))

N = ux.shape[0]
H = N - 2
alpha = 0.02 / 0.71
y = (np.arange(N) - 0.5) / H  # physical y in [0,1]
x = (np.arange(N) - 0.5) / H
u_max_diff = float(np.max(np.abs(ux[:, N // 2]))) * H / alpha
REF = 34.72

# ---- Fig 1: horizontal velocity field ux (diffusion-scaled) ----
fig, ax = plt.subplots(figsize=(6.4, 5.6))
U = ux * H / alpha
cs = ax.contourf(x, y, U, levels=24, cmap="RdBu_r")
fig.colorbar(cs, ax=ax, label=r"$u_x H/\alpha$ (diffusion-scaled)")
ax.axvline(0.5, color="k", lw=0.8, ls="--")
ax.set_xlabel("x/H")
ax.set_ylabel("y/H")
ax.set_title(
    "de Vahl Davis cavity Ra=1e5 Pr=0.71, N=64\nhorizontal velocity field $u_x$ (300000 steps)"
)
ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_ux_field.png"), dpi=100)
plt.close(fig)

# ---- Fig 2: temperature field ----
fig, ax = plt.subplots(figsize=(6.4, 5.6))
cs = ax.contourf(x, y, T, levels=24, cmap="coolwarm")
fig.colorbar(cs, ax=ax, label="T (hot wall=1, cold wall=0)")
ax.set_xlabel("x/H")
ax.set_ylabel("y/H")
ax.set_title("Temperature field T (left hot T=1, right cold T=0)")
ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_T_field.png"), dpi=100)
plt.close(fig)

# ---- Fig 3: centre-line profile + u_max ref vs got ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
Uc = uxc * H / alpha
a1.plot(Uc, y, "b-", lw=2, label="LBM N=64 (this re-run)")
a1.axhline(y[np.argmax(np.abs(Uc))], color="r", ls=":", lw=1)
a1.set_xlabel(r"$u_x H/\alpha$ (diffusion-scaled)")
a1.set_ylabel("y/H")
a1.set_title("Vertical centre-line $u_x$ profile")
a1.grid(alpha=0.3)
a1.legend()

labels = ["de Vahl Davis 1983\n(Table 1, ref)", "LBM N=64\n(this re-run)"]
vals = [REF, u_max_diff]
bars = a2.bar(labels, vals, color=["#888", "#2b6cb0"], width=0.5)
for b, v in zip(bars, vals):
    a2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", fontsize=11)
a2.set_ylabel(r"$u_{max}$ (diffusion-scaled)")
a2.set_title(
    f"u_max: ref {REF} vs got {u_max_diff:.2f}\nrel err {abs(u_max_diff - REF) / REF * 100:.2f}% (tol 8%)"
)
a2.set_ylim(0, max(vals) * 1.15)
a2.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_centerline_umax.png"), dpi=100)
plt.close(fig)

print("u_max_diff =", u_max_diff)
print("rel_err =", abs(u_max_diff - REF) / REF)
print("figures written to", FIG)
