"""Schematic figures: staggered-grid layout and the time-step algorithm."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "paper")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 8, "figure.dpi": 200, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})


# --------------------------------------------------------------- (a) MAC grid
fig, ax = plt.subplots(figsize=(3.4, 3.0))
nx, ny = 5, 4
for i in range(nx + 1):
    ax.plot([i, i], [0, ny], color="0.75", lw=0.6, zorder=0)
for j in range(ny + 1):
    ax.plot([0, nx], [j, j], color="0.75", lw=0.6, zorder=0)

ax.add_patch(Rectangle((0.75, 0), 1.0, ny, color="C0", alpha=0.13, lw=0, zorder=1))

for i in range(nx):
    for j in range(ny):
        ax.plot(i + 0.5, j + 0.5, "o", ms=2.8, color="C3", zorder=3)
for i in range(nx + 1):
    for j in range(ny):
        ax.plot(i, j + 0.5, "o", ms=3.2, mfc="white", mec="C2", mew=0.8,
                zorder=3)
for i in range(nx):
    for j in range(ny + 1):
        ax.plot(i + 0.5, j, "s", ms=3.0, mfc="white", mec="C4", mew=0.8,
                zorder=3)

ax.text(-0.35, 4.30, "o   p, φ, ρ, μ  at cell centres", fontsize=7.5, color="C3")
ax.text(-0.35, 3.92, "○   u on x-faces        □   v on y-faces", fontsize=7.5,
        color="0.25")
ax.text(-0.35, -0.55, "shaded: interface band |φ| < 0.98, about 4η wide",
        fontsize=7.5, color="C0")
ax.set_xlim(-0.4, nx + 0.1)
ax.set_ylim(-0.95, ny + 0.6)
ax.set_aspect("equal")
ax.axis("off")
fig.savefig(os.path.join(OUT, "fig_mac_lattice.png"))
plt.close(fig)


# --------------------------------------------------------------- (b) flow chart
fig, ax = plt.subplots(figsize=(5.9, 3.3))
ax.axis("off")
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)

boxes = [
    (9.0, "predict u*: WENO5 advection + SSP-RK3, compact MAC viscous, "
          "Fs = μ grad φ, ρg"),
    (7.7, "advance φ: Cahn–Hilliard diffusion, then liquid-volume fix"),
    (6.4, "transport ρg: flux form, masked by solid χ (no mass into bodies)"),
    (5.1, "per-parcel quasi-static relaxation  =>  pg = cg²·ρg"),
    (3.8, "projection: div((1/ρ) grad p) = div(u*)/Δt − β(p − pg)"),
    (2.5, "correct u = u* − Δt (1/ρ) grad p,  verify div u ≈ 0"),
]
for (y, txt) in boxes:
    ax.add_patch(FancyBboxPatch((0.8, y - 0.5), 7.9, 1.0,
                                boxstyle="round,pad=0.05,rounding_size=0.12",
                                lw=0.7, edgecolor="0.35", facecolor="0.97"))
    ax.text(1.0, y, txt, va="center", fontsize=6.8)

for y0, y1 in ((9.0, 7.7), (7.7, 6.4), (6.4, 5.1), (5.1, 3.8), (3.8, 2.5)):
    ax.add_patch(FancyArrowPatch((4.7, y0 - 0.55), (4.7, y1 + 0.55),
                                 arrowstyle="-|>", mutation_scale=9, lw=0.7,
                                 color="0.35"))
ax.add_patch(FancyArrowPatch((8.8, 2.4), (8.8, 9.5),
                             connectionstyle="arc3,rad=-0.42",
                             arrowstyle="-|>", mutation_scale=9, lw=0.7,
                             color="0.55", linestyle="--"))
ax.text(9.42, 5.9, "next step", rotation=90, va="center", fontsize=6.8,
        color="0.45")
fig.savefig(os.path.join(OUT, "fig_algorithm.png"))
plt.close(fig)
print("schematic written")
