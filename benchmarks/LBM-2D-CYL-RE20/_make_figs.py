#!/usr/bin/env python3
"""Generate report figures for LBM-2D-CYL-RE20 R2 from the D=40 checkpoint."""

import base64
import io
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# D2Q9 lattice constants
C = np.array(
    [
        [0, 0],
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
        [1, -1],
    ],
    dtype=np.float64,
)

ckpt = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("/tmp/cj13466/cj13466/repo/runs/cyl_re20_D40/checkpoint.npz")
)
outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("runs/cyl_re20_D40")

ck = np.load(ckpt)
f = ck["f"].astype(np.float64)
fx = ck["fx"]
D = 40
u_in = 0.05
q_dyn = 0.5 * u_in * u_in * D
cd = fx / q_dyn

# --- Figure 1: Cd vs time (convergence) ---
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(
    np.arange(1, len(cd) + 1),
    cd,
    lw=0.8,
    color="tab:blue",
    label="LBM (frozen-solid + surface MEM)",
)
ax.axhline(2.05, color="tab:red", ls="--", lw=1.5, label="Norberg 1993 (Cd=2.05)")
ax.axhspan(2.05 * 0.92, 2.05 * 1.08, color="tab:red", alpha=0.12, label="±8% tolerance")
ax.set_xlabel("time step")
ax.set_ylabel("$C_d$")
ax.set_title("LBM-2D-CYL-RE20 R2: drag coefficient vs time (D=40)")
ax.legend()
ax.set_ylim(0, 6)
fig.tight_layout()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=120)
fig1_b64 = base64.b64encode(buf.getvalue()).decode()
plt.close(fig)

# --- Figure 2: velocity magnitude field ---
rho = f.sum(0)
ux = (C[:, 0].reshape(9, 1, 1) * f).sum(0) / rho
uy = (C[:, 1].reshape(9, 1, 1) * f).sum(0) / rho
umag = np.sqrt(ux**2 + uy**2)

# cylinder mask (for overlay)
ny, nx = umag.shape
yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
x_cyl, y_cyl = 5.0 * D, ny / 2.0
radius = D / 2.0
solid = (xx - x_cyl) ** 2 + (yy - y_cyl) ** 2 < (radius - 0.01) ** 2

fig, ax = plt.subplots(figsize=(10, 4))
im = ax.imshow(
    umag, origin="lower", cmap="viridis", aspect="auto", extent=[0, nx, 0, ny], vmin=0, vmax=0.08
)
ax.contour(
    solid, levels=[0.5], colors="white", linewidths=1.5, extent=[0, nx, 0, ny], origin="lower"
)
ax.set_xlabel("x (lattice)")
ax.set_ylabel("y (lattice)")
ax.set_title("LBM-2D-CYL-RE20 R2: velocity magnitude field at step 14000 (D=40)")
cb = fig.colorbar(im, ax=ax, label="$|u|$ (lattice)")
fig.tight_layout()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=120)
fig2_b64 = base64.b64encode(buf.getvalue()).decode()
plt.close(fig)

outdir.mkdir(parents=True, exist_ok=True)
with open(outdir / "fig_cd_time.png", "wb") as fh:
    fh.write(base64.b64decode(fig1_b64))
with open(outdir / "fig_velocity.png", "wb") as fh:
    fh.write(base64.b64decode(fig2_b64))

print(json_dump := '{"fig_cd_time": "%s", "fig_velocity": "%s"}' % (fig1_b64[:80], fig2_b64[:80]))
