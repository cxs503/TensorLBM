#!/usr/bin/env python3
"""R1 audit figures: field evolution + sigma^2(t) vs analytic & independent FD."""

import base64
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import make_blob  # noqa: E402

from tensorlbm.scalar_transport import (  # noqa: E402
    scalar_collision,
    scalar_equilibrium,
    scalar_macroscopic,
    scalar_stream,
    tau_from_diffusivity,
)

L, nu, sigma0, n_steps = 128, 0.05, 2.0, 1500
tau = tau_from_diffusivity(nu)
dev = torch.device("cpu")
ux = torch.zeros((L, L), device=dev)
uy = torch.zeros((L, L), device=dev)
c0 = make_blob(L, sigma0, dev, torch.float32)
g = scalar_equilibrium(c0, ux, uy)

snap = {0: c0.clone()}
for step in range(1, n_steps + 1):
    c = scalar_macroscopic(g)
    g = scalar_collision(g, c, ux, uy, tau)
    g = scalar_stream(g)
    if step in (500, 1000, 1500):
        snap[step] = scalar_macroscopic(g).clone()

# ---- fig 1: field evolution ----
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
x = np.arange(L)
xx, yy = np.meshgrid(x, x, indexing="ij")
for ax, t in zip(axes, (0, 500, 1000, 1500)):
    f = snap[t].numpy()
    im = ax.pcolormesh(xx, yy, f, cmap="viridis", shading="auto")
    ax.set_title(f"t = {t} steps")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("Passive scalar blob, D2Q5 BGK LBM, u=0, periodic L=128, nu_s=0.05 (R1 rerun)")
fig.tight_layout()
fig.savefig(HERE / "figures/audit_fig1_field_evolution.png", dpi=110)
plt.close(fig)

# ---- fig 2: sigma^2(t) vs analytic & independent FD ----
res = json.load(open("runs/lbm_scalar_diffusion_gaussian/results.json"))
t = np.asarray(res["times"], float)
vx = np.asarray(res["var_x"], float)
fd = json.load(open("runs/lbm_scalar_diffusion_gaussian/ref_check_fd.json"))

fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot(t, vx, "o-", ms=4, lw=1.2, label="LBM D2Q5 BGK (R1 rerun)")
ax.plot(
    t,
    sigma0**2 + 2 * nu * t,
    "k--",
    lw=1.5,
    label="analytic heat kernel: $\\sigma_0^2 + 2\\nu_s t$",
)
ax.plot(
    t,
    sigma0**2 + fd["slope_x_per_lattice_step"] * t,
    "g:",
    lw=1.5,
    label="independent FTCS FD (slope %.6f)" % fd["slope_x_per_lattice_step"],
)
ax.set_xlabel("t (lattice steps)")
ax.set_ylabel(r"$\sigma_x^2$ (cell$^2$)")
ax.set_title(r"Second-moment growth: slope LBM = %.6f vs ref $2\nu_s$ = 0.100000" % res["slope_x"])
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "figures/audit_fig2_sigma2_vs_time.png", dpi=110)
plt.close(fig)

out = []
for p in ("figures/audit_fig1_field_evolution.png", "figures/audit_fig2_sigma2_vs_time.png"):
    b = base64.b64encode((HERE / p).read_bytes()).decode()
    out.append({"name": p.split("/")[-1], "png_base64": b, "bytes": len(b)})
    print(p, "b64_bytes=", len(b))
json.dump(out, open("/tmp/audit_figs.json", "w"))
print("OK")
