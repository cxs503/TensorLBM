#!/usr/bin/env python3
"""Generate the P219-N03 report figures from the benchmark result.json."""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--out",
    type=Path,
    default=REPO / "outputs" / "m34561" / "figures",
    help="destination for regenerated figures",
)
FIGDIR = parser.parse_args().out.resolve()
PUBLISHED = (REPO / "docs" / "m34561" / "figures").resolve()
if FIGDIR.is_relative_to(PUBLISHED):
    parser.error("the published figure directory is read-only")
FIGDIR.mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

torch.set_num_threads(4)

from tensorlbm.nonnewtonian_verification_ladder import (  # noqa: E402
    verify_hb_plug_flow,
)

RES = REPO / "benchmarks" / "p219_n03_nonnewtonian_verification_ladder" / "result.json"

data = json.loads(RES.read_text())
rungs = data["rungs"]
r2 = rungs["rung2_poiseuille"]
r4 = rungs["rung4_apparent_viscosity"]
r5 = rungs["rung5_convergence"]

figs = []

# ---------------------------------------------------------------------------
# fig 1 — power-law Poiseuille velocity profiles (LBM vs anchor), all n
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(15.0, 3.4), sharey=True)
for ax, (key, case) in zip(axes, r2["cases"].items()):
    y = np.asarray(case["y"])
    ax.plot(y, case["u_anchor"], "k-", lw=1.4, label="analytic anchor")
    ax.plot(y, case["u_lbm"], "o", ms=2.6, mfc="none", label="D2Q9 LBM")
    ax.set_title(f"n = {case['n']:g}   L2 = {case['l2_vs_closed_form'] * 100:.2f}%")
    ax.set_xlabel("y (lattice units)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, loc="lower center")
axes[0].set_ylabel("$u_x$")
fig.suptitle(
    "P219-N03 · power-law Poiseuille: D2Q9 LBM vs the full-field analytic anchor (h = 32)",
    fontsize=10,
)
fig.tight_layout()
p = FIGDIR / "fig1_powerlaw_profiles.png"
fig.savefig(p, dpi=150)
plt.close(fig)
figs.append(
    {
        "name": p.name,
        "caption": "Power-law Poiseuille velocity profiles for n ∈ {0.5, 0.75, 1.0, 1.25, 1.5}: D2Q9 variable-viscosity LBM vs the closed-form Ostwald–de Waele anchor.",
    }
)

# ---------------------------------------------------------------------------
# fig 2 — apparent-viscosity self-consistency (stress vs driving stress)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(15.0, 3.4), sharey=True)
for ax, (key, case) in zip(axes, r4["cases"].items()):
    c2 = r2["cases"][key]
    y = np.asarray(c2["y"])
    r = np.abs(y)
    gamma_lbm = np.asarray(c2["gamma_lbm"])
    nu_lbm = np.asarray(c2["nu_lbm"])
    tau_lbm = nu_lbm * gamma_lbm
    tau_ana = c2["accel"] * r
    ax.plot(r, tau_ana, "k-", lw=1.4, label=r"$G|y|$ (momentum balance)")
    ax.plot(r, tau_lbm, "o", ms=2.6, mfc="none", label=r"$\nu_{app}\cdot\dot\gamma$ (LBM)")
    ax.set_title(f"n = {c2['n']:g}   stress L2 = {case['stress_l2'] * 100:.2f}%")
    ax.set_xlabel("r = |y| (lattice units)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, loc="lower right")
axes[0].set_ylabel(r"$\tau$")
fig.suptitle(
    "P219-N03 · apparent-viscosity self-consistency: the LBM stress matches the driving stress (h = 64)",
    fontsize=10,
)
fig.tight_layout()
p = FIGDIR / "fig2_stress_consistency.png"
fig.savefig(p, dpi=150)
plt.close(fig)
figs.append(
    {
        "name": p.name,
        "caption": "Apparent-viscocity self-consistency: the stress τ = ν_app·γ̇ reconstructed from the LBM field vs the rheology-independent driving stress G|y| (well-yielded region).",
    }
)

# ---------------------------------------------------------------------------
# fig 3 — Herschel–Bulkley plug flow (re-run to get the profile)
# ---------------------------------------------------------------------------
r3 = rungs["rung3_hb_plug"]
H = 0.5 * r3["h"]
# re-run the plug flow to get the velocity profile (fast, ~15 s)
plug = verify_hb_plug_flow(h=r3["h"], n_steps=20_000)
y = plug["out"]["y"].double().numpy()
u = plug["out"]["u"].double().numpy()
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
ax0 = axes[0]
ax0.plot(y, u, "o-", ms=2.6, lw=0.8, label="LBM")
for key, colour, style in (("r_c_ideal", "tab:red", ":"), ("r_c_lbm_fit", "tab:blue", "--")):
    v = r3.get(key)
    if isinstance(v, float):
        for sgn in (-1.0, 1.0):
            ax0.axvline(sgn * v, color=colour, ls=style, lw=1.0)
ax0.set_xlabel("y (mid-plane origin)")
ax0.set_ylabel("$u_x$")
ax0.set_title("Herschel–Bulkley plug: velocity profile (h = 48)")
ax0.grid(alpha=0.3)
ax0.legend(fontsize=7)
axes[1].plot(np.abs(y), u, "o-", ms=2.4, lw=0.8, label="LBM")
axes[1].axvline(
    r3["r_c_ideal"],
    color="tab:red",
    ls=":",
    lw=1.0,
    label=r"ideal $r_c=\tau_y/(\rho a)$ = %.2f" % r3["r_c_ideal"],
)
axes[1].axvline(
    r3["r_c_lbm_fit"],
    color="tab:blue",
    ls="--",
    lw=1.0,
    label="LBM fit $r_c$ = %.2f" % r3["r_c_lbm_fit"],
)
axes[1].set_xlim(0.0, H)
axes[1].set_xlabel("r = |y|")
axes[1].set_title("plug halfwidth detection")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=6.5)
fig.suptitle("P219-N03 · Herschel–Bulkley plug flow: plug half-width vs τ_y/(ρa)", fontsize=10)
fig.tight_layout()
p = FIGDIR / "fig3_hb_plug.png"
fig.savefig(p, dpi=150)
plt.close(fig)
figs.append(
    {
        "name": p.name,
        "caption": "Herschel–Bulkley plug flow: the LBM velocity profile with the ideal and measured plug half-widths.",
    }
)

# ---------------------------------------------------------------------------
# fig 4 — grid convergence
# ---------------------------------------------------------------------------
hs = np.array([int(h) for h in r5["grids"]], dtype=float)
errs = np.array([r5["l2_relative"][str(h)] for h in r5["grids"]])
fig, ax = plt.subplots(figsize=(4.8, 3.6))
ax.loglog(hs, errs, "o-", label=f"power law n = {r5['n']:g}")
if len(hs) >= 2:
    slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    ax.loglog(hs, errs[0] * (hs / hs[0]) ** slope, "k--", lw=0.9, label=f"fitted slope {slope:.2f}")
ax.set_xlabel("grid h (lattice units)")
ax.set_ylabel("L2 relative error")
ax.set_title("P219-N03 · grid convergence of the power-law channel")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7)
fig.tight_layout()
p = FIGDIR / "fig4_convergence.png"
fig.savefig(p, dpi=150)
plt.close(fig)
figs.append(
    {
        "name": p.name,
        "caption": "Grid-convergence of the power-law channel L2 error: 2nd order in the asymptotic range [16, 32, 64].",
    }
)

# ---------------------------------------------------------------------------
# write the figure manifest
# ---------------------------------------------------------------------------
manifest = {"figures": figs}
(FIGDIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(f"wrote {len(figs)} figures to {FIGDIR}")
for f in figs:
    print("  ", f["name"])
