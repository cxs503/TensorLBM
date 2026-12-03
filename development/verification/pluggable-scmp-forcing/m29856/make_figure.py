"""Generate the benchmark figure: (a) radial density profiles for guo vs edm
at R=14, (b) Young-Laplace dp vs 1/R_eq fit for both schemes, (c) the
momentum-injection identity residuals.  Writes ``figure_benchmark.png``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUTPUT = os.path.join(REPO, "outputs", "pluggable_scmp_forcing_m29856")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

import ref_sc_numpy as ref  # noqa: E402
from run_xval import _seed_droplet  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--results", default=os.path.join(OUTPUT, "results.json"))
parser.add_argument("--out", default=os.path.join(OUTPUT, "figure_benchmark.png"))
args = parser.parse_args()

T_R = 0.08
L = 64

# --------------------------------------------------------------------------
# (a) radial density profiles at R=14 (ref arm, both schemes)
# --------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

profiles = {}
for scheme in ("guo", "edm"):
    rho0 = _seed_droplet(L, 14.0)
    f = ref.equilibrium(rho0, np.zeros_like(rho0), np.zeros_like(rho0))
    for _ in range(2000):
        f = ref.step(f, 1.0, 1.0, scheme, T_R)
    rho, _, _ = ref.macroscopic(f)
    ny, nx = rho.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.sqrt((yy - ny / 2.0) ** 2 + (xx - nx / 2.0) ** 2)
    rmax = int(min(ny, nx) / 2) - 1
    bins = np.arange(0, rmax + 1)
    rho_avg = np.array([rho[(r >= b) & (r < b + 1)].mean() for b in bins])
    profiles[scheme] = (bins, rho_avg)

mw = ref.maxwell_phase_cs(T_R)
for scheme, (bins, rho_avg) in profiles.items():
    axes[0].plot(bins, rho_avg, label=f"{scheme}", lw=2)
axes[0].axhline(mw["rho_l"], color="k", ls="--", lw=1, label=f"Maxwell $\\rho_l$={mw['rho_l']:.3f}")
axes[0].axhline(mw["rho_v"], color="k", ls=":", lw=1, label=f"Maxwell $\\rho_v$={mw['rho_v']:.3f}")
axes[0].set_xlabel("r (cells)")
axes[0].set_ylabel("$\\rho$")
axes[0].set_title("(a) radial density profile, R=14")
axes[0].legend(fontsize=8)
axes[0].set_xlim(0, 32)

# --------------------------------------------------------------------------
# (b) Young-Laplace dp vs 1/R_eq
# --------------------------------------------------------------------------
with open(args.results) as source:
    res = json.load(source)
for key, v in res["laplace"].items():
    arm, scheme = key.split(":")
    if arm != "ref":
        continue
    Rs = [p["Req"] for p in v["per_radius"]]
    dps = [p["dp"] for p in v["per_radius"]]
    axes[1].plot(1.0 / np.array(Rs), dps, "o-", label=f"{scheme} (R$^2$={v['r2']:.3f})", lw=2)
    # fit line
    A = np.vstack([1.0 / np.array(Rs), np.ones_like(Rs)]).T
    (slope, intercept), *_ = np.linalg.lstsq(A, dps, rcond=None)
    rfit = np.linspace(min(Rs), max(Rs), 50)
    axes[1].plot(1.0 / rfit, slope / rfit + intercept, "--", lw=1, alpha=0.6)
axes[1].set_xlabel("$1/R_{eq}$")
axes[1].set_ylabel("$\\Delta p$")
axes[1].set_title("(b) Young-Laplace $\\Delta p = \\sigma / R$")
axes[1].legend(fontsize=8)

# --------------------------------------------------------------------------
# (c) momentum-injection identity residuals
# --------------------------------------------------------------------------
mom = res["momentum_identity"]
schemes = ["guo", "edm", "velocity_shift"]
x = np.arange(len(schemes))
momx = [mom[f"repo:{s}"]["momx_err"] for s in schemes]
momy = [mom[f"repo:{s}"]["momy_err"] for s in schemes]
axes[2].semilogy(x, momx, "o-", label="repo $\\Sigma c_x \\Delta f - F_x$", lw=2)
axes[2].semilogy(x, momy, "s-", label="repo $\\Sigma c_y \\Delta f - F_y$", lw=2)
axes[2].axhline(1e-12, color="k", ls="--", lw=1, label="machine precision (1e-12)")
axes[2].set_xticks(x)
axes[2].set_xticklabels(schemes)
axes[2].set_ylabel("residual")
axes[2].set_title("(c) momentum-injection identity")
axes[2].legend(fontsize=8)

fig.tight_layout()
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig.savefig(args.out, dpi=150)
print(f"wrote {args.out}")
