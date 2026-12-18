#!/usr/bin/env python3
"""R2 figure generation for benchmark LBM-SC-MCMP-PSI-FIELD (m32306).

Reads ``diag_r2_results.json`` (summary metrics) and re-runs short
(5000-step) versions of the spec / narrow cases to extract the field
clouds and radial profiles.  Produces:

  * fig_field_r2.png   -- rho1 / rho2 / rho_tot field clouds (spec case)
  * fig_profile_r2.png -- radial psi profile vs the spec's 5.0/1.0 step
  * fig_gsweep_r2.png  -- coexistence (rho1_liq, rho1_gas, rho_tot) vs G_12

All numbers come from the live simulation (no hand-typing).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from tensorlbm.mcmp_verification import simulate_static_droplet  # noqa: E402

OUT = Path(__file__).resolve().parent


def make_ic(rhoL=5.0, rhoV=1.0, eps=0.1):
    return {"rho1_in": rhoL - eps, "rho2_in": eps, "rho1_out": eps, "rho2_out": rhoV - eps}


def run_short(G_12, n, w, steps=5000, threads=8):
    torch.set_num_threads(threads)
    ic = make_ic()
    r = simulate_static_droplet(
        G_12=G_12,
        n=n,
        radius_init=20.0,
        rho1_in=ic["rho1_in"],
        rho2_in=ic["rho2_in"],
        rho1_out=ic["rho1_out"],
        rho2_out=ic["rho2_out"],
        steps=steps,
        tau1=1.0,
        tau2=1.0,
        u_eq="mixture",
        interface_width=w,
        stop_tol=1e-2,
        check_every=500,
        device="cpu",
    )
    return r["rho1"], r["rho2"], r["ux"], r["uy"]


def main() -> None:
    # ---- load summary ----
    summary = json.loads((OUT / "diag_r2_results.json").read_text())
    runs = {r["tag"]: r for r in summary["runs"]}

    # ---- field clouds (spec case, short run) ----
    rho1, rho2, ux, uy = run_short(-1.2, 128, 16.0)
    rho_tot = rho1 + rho2
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, field, title in zip(
        axes, (rho1, rho2, rho_tot), ("rho1 (comp-1)", "rho2 (comp-2)", "rho_tot (total)")
    ):
        im = ax.imshow(field.cpu().numpy(), cmap="RdBu_r", origin="lower")
        ax.set_title(f"{title}  [G_12=-1.2, w=16, 5000 steps]")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("LBM-SC-MCMP-PSI-FIELD R2: compositional separation vs uniform total density")
    fig.tight_layout()
    fig.savefig(OUT / "fig_field_r2.png", dpi=120)
    plt.close(fig)
    print("  wrote fig_field_r2.png")

    # ---- radial profile (spec case) ----
    c = 64
    yy, xx = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
    rr = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    r1_np = rho1.cpu().numpy()
    r2_np = rho2.cpu().numpy()
    rt_np = rho_tot.cpu().numpy()
    bins = np.linspace(0, 64, 65)
    r1_prof = [r1_np[(rr >= b) & (rr < b + 1)].mean() for b in bins[:-1]]
    r2_prof = [r2_np[(rr >= b) & (rr < b + 1)].mean() for b in bins[:-1]]
    rt_prof = [rt_np[(rr >= b) & (rr < b + 1)].mean() for b in bins[:-1]]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(bins[:-1], r1_prof, "b-", label="rho1 (comp-1)")
    ax.plot(bins[:-1], r2_prof, "r-", label="rho2 (comp-2)")
    ax.plot(bins[:-1], rt_prof, "k--", label="rho_tot (total)")
    ax.axhline(5.0, color="g", ls=":", label="spec rhoL=5.0")
    ax.axhline(1.0, color="g", ls=":", label="spec rhoV=1.0")
    ax.axvline(20.0, color="gray", ls="--", label="R_init=20")
    ax.set_xlabel("r (lattice units)")
    ax.set_ylabel("density")
    ax.set_title("Radial profile: model separates by composition, total density ~uniform")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_profile_r2.png", dpi=120)
    plt.close(fig)
    print("  wrote fig_profile_r2.png")

    # ---- G sweep ----
    gs = [r["G_12"] for r in runs.values() if r["tag"].startswith("sweep")]
    r1_in = [r["rho1_in"] for r in runs.values() if r["tag"].startswith("sweep")]
    r1_out = [r["rho1_out"] for r in runs.values() if r["tag"].startswith("sweep")]
    rt_in = [r["rho_tot_in"] for r in runs.values() if r["tag"].startswith("sweep")]
    rt_out = [r["rho_tot_out"] for r in runs.values() if r["tag"].startswith("sweep")]
    # drop NaN (diverged) points
    ok = [i for i in range(len(gs)) if np.isfinite(r1_in[i])]
    gs = [gs[i] for i in ok]
    r1_in = [r1_in[i] for i in ok]
    r1_out = [r1_out[i] for i in ok]
    rt_in = [rt_in[i] for i in ok]
    rt_out = [rt_out[i] for i in ok]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(gs, r1_in, "bo-", label="rho1_liq (comp-1)")
    ax.plot(gs, r1_out, "bs--", label="rho1_gas (comp-1)")
    ax.plot(gs, rt_in, "ko-", label="rho_tot_liq")
    ax.plot(gs, rt_out, "ks--", label="rho_tot_gas")
    ax.axhline(5.0, color="g", ls=":", label="spec rhoL=5.0")
    ax.axhline(1.0, color="g", ls=":", label="spec rhoV=1.0")
    ax.set_xlabel("G_12 (library sign, <0 = phase separation)")
    ax.set_ylabel("coexistence density")
    ax.set_title("G sweep: compositional contrast grows with |G|, total density ~1.5-1.6")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_gsweep_r2.png", dpi=120)
    plt.close(fig)
    print("  wrote fig_gsweep_r2.png")


if __name__ == "__main__":
    with torch.no_grad():
        main()
