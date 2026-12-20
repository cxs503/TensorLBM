#!/usr/bin/env python3
"""Root-cause analysis for LBM-MCMP-POISEUILLE-M5 (hard_dsv4).

Quantitative evidence chain: what continuum equation does the 'viscous'
u_eq coupling actually solve at M=5?  We measure the effective viscosity
nu_eff = -G / u'' from the model's steady mixture profile and compare it
against (a) the per-component viscosities, (b) the density-weighted mixture
viscosity, and (c) the coupled 'viscous' two-component system.

All numbers come from the actual run record (zero hand-copy).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))

from benchmarks.verified.mcmp_stratified_poiseuille.analytic import (  # noqa: E402
    CS2,
    layer_viscosities,
    layered_reference,
)

# ---- case parameters (from the run script's actual arguments) -------------
NY = 33
TAU_LOWER = 1.0
TAU_UPPER = 3.0
G_X = 5e-5
RHO_HEAVY = 0.7
RHO_LIGHT = 0.3
H = 31.0  # measured half-way wall convention (H = ny - 2)
HALF = 15.5  # volume-conserving interface (h = half - 0.5)


def load_baseline() -> dict:
    p = os.path.join(HERE, "baseline_full.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"run record {p} not present -- run diag first")
    return json.load(open(p))


def second_derivative(u: np.ndarray) -> np.ndarray:
    """Central second difference on the unit lattice (u''_j = u_{j+1}-2u_j+u_{j-1})."""
    d = np.zeros_like(u)
    d[1:-1] = u[2:] - 2.0 * u[1:-1] + u[:-2]
    return d


def main() -> None:
    rec = load_baseline()
    u_mix = np.array(rec["u_profile_mix"])
    u1 = np.array(rec["u_profile_1"])
    u2 = np.array(rec["u_profile_2"])
    alpha = np.array(rec["alpha_profile"])
    rho1 = RHO_HEAVY * alpha + RHO_LIGHT * (1.0 - alpha)
    rho2 = RHO_LIGHT * alpha + RHO_HEAVY * (1.0 - alpha)
    rho_tot = rho1 + rho2

    nu1 = CS2 * (TAU_LOWER - 0.5)  # 1/6
    nu2 = CS2 * (TAU_UPPER - 0.5)  # 5/6
    nu_mix = (rho1 * nu1 + rho2 * nu2) / rho_tot  # density-weighted mixture

    # effective viscosity the model's mixture profile would imply if it solved
    # (nu_eff u')' = -G  ->  nu_eff = -G / u''
    d2u = second_derivative(u_mix)
    nu_eff = np.full_like(d2u, np.nan)
    ok = np.abs(d2u) > 1e-8
    nu_eff[ok] = -G_X / d2u[ok]

    # per-row velocity split (co-motion check)
    split = u1 - u2

    # ---- reference (verified: halfway + mixture) ---------------------------
    nu_l, nu_u = layer_viscosities(TAU_LOWER, TAU_UPPER, RHO_HEAVY, RHO_LIGHT, "mixture")
    ref = layered_reference(NY, dict(H=H, h=HALF), G_X, nu_l, nu_u)

    # ---- coupled 'viscous' system (from tests/test_mcmp_poiseuille_m5_viscous_bias.py)
    # nu_sigma u_sigma'' + G + (u_visc - u_sigma)/tau_sigma = 0
    def solve_viscous_coupled(nu1_, nu2_, tau1, tau2, r1, r2, y):
        dy = y[1] - y[0]
        N = len(y)
        A = np.zeros((2 * N, 2 * N))
        b = np.zeros(2 * N)
        for i in range(N):
            w1 = r1[i] / tau1
            w2 = r2[i] / tau2
            wt = w1 + w2
            r = 2 * i
            A[r, r] = -2 * nu1_ / dy**2 + w1 / (wt * tau1) - 1 / tau1
            if i > 0:
                A[r, r - 2] = nu1_ / dy**2
            if i < N - 1:
                A[r, r + 2] = nu1_ / dy**2
            A[r, r + 1] = w2 / (wt * tau1)
            b[r] = -G_X
            r = 2 * i + 1
            A[r, r] = -2 * nu2_ / dy**2 + w2 / (wt * tau2) - 1 / tau2
            if i > 0:
                A[r, r - 2] = nu2_ / dy**2
            if i < N - 1:
                A[r, r + 2] = nu2_ / dy**2
            A[r, r - 1] = w1 / (wt * tau2)
            b[r] = -G_X
        A[0, :] = 0
        A[0, 0] = 1
        b[0] = 0
        A[1, :] = 0
        A[1, 1] = 1
        b[1] = 0
        A[2 * N - 2, :] = 0
        A[2 * N - 2, 2 * N - 2] = 1
        b[2 * N - 2] = 0
        A[2 * N - 1, :] = 0
        A[2 * N - 1, 2 * N - 1] = 1
        b[2 * N - 1] = 0
        sol = np.linalg.solve(A, b)
        u1s = sol[0::2]
        u2s = sol[1::2]
        umix = (r1 * u1s + r2 * u2s) / (r1 + r2)
        return u1s, u2s, umix

    # use the model's steady alpha profile (sharp interface at rows 15-16)
    y = np.arange(NY, dtype=float)
    u1c, u2c, umix_c = solve_viscous_coupled(nu1, nu2, TAU_LOWER, TAU_UPPER, rho1, rho2, y)

    # ---- report -------------------------------------------------------------
    rows = list(range(1, NY - 1))
    print("=== per-row effective viscosity (model mixture profile) ===")
    print(f"{'j':>3} {'y':>5} {'u_mix':>9} {'u1-u2':>9} {'nu_mix':>9} {'nu_eff':>9}")
    for j in rows:
        print(
            f"{j:>3} {j:>5.1f} {u_mix[j]:>9.6f} {split[j]:>9.6f} "
            f"{nu_mix[j]:>9.5f} {nu_eff[j]:>9.5f}"
        )

    print("\n=== layer-averaged effective viscosity ===")
    lower = [j for j in rows if j < 15]
    upper = [j for j in rows if j > 16]
    for tag, js in (("lower (y<15)", lower), ("upper (y>16)", upper)):
        print(
            f"{tag}: nu_mix mean={np.mean(nu_mix[js]):.5f} "
            f"nu_eff mean={np.nanmean(nu_eff[js]):.5f} "
            f"(nu1={nu1:.5f}, nu2={nu2:.5f})"
        )

    print("\n=== flow-rate comparison ===")
    Q_model = float(u_mix.sum())
    Q_ref = ref["Q_total"]
    Q_coupled = float(umix_c.sum())
    print(f"Q_model (discrete sum)      = {Q_model:.6f}")
    print(
        f"Q_ref   (integral, verified) = {Q_ref:.6f}   err={100 * (Q_model - Q_ref) / Q_ref:+.3f}%"
    )
    print(
        f"Q_coupled (viscous system)   = {Q_coupled:.6f}   err={100 * (Q_model - Q_coupled) / Q_coupled:+.3f}%"
    )
    print(f"Q_coupled vs Q_ref           = {100 * (Q_coupled - Q_ref) / Q_ref:+.3f}%")

    # discrete sum of the reference profile sampled at the model's row positions
    # (halfway convention: fluid rows j=1..31 sit at y=j-0.5)
    prof_hw = []
    for j in range(NY):
        yy = j - 0.5
        if yy <= 0.0 or yy >= H:
            prof_hw.append(0.0)
        elif yy <= HALF:
            prof_hw.append(ref["a_low"] * yy * yy + ref["b_low"] * yy)
        else:
            prof_hw.append(ref["a_up"] * yy * yy + ref["b_up"] * yy + ref["c_up"])
    Q_ref_hw_sum = float(np.sum(prof_hw))
    print(
        f"Q_ref halfway discrete sum    = {Q_ref_hw_sum:.6f}   err={100 * (Q_model - Q_ref_hw_sum) / Q_ref_hw_sum:+.3f}%"
    )

    out = {
        "Q_model": Q_model,
        "Q_ref_integral": Q_ref,
        "Q_ref_halfway_discrete_sum": Q_ref_hw_sum,
        "Q_coupled_viscous": Q_coupled,
        "err_model_vs_ref": (Q_model - Q_ref) / Q_ref,
        "err_model_vs_coupled": (Q_model - Q_coupled) / Q_coupled,
        "err_coupled_vs_ref": (Q_coupled - Q_ref) / Q_ref,
        "nu_eff_lower_mean": float(np.nanmean(nu_eff[lower])),
        "nu_eff_upper_mean": float(np.nanmean(nu_eff[upper])),
        "nu_mix_lower_mean": float(np.mean(nu_mix[lower])),
        "nu_mix_upper_mean": float(np.mean(nu_mix[upper])),
        "max_velocity_split": float(np.max(np.abs(split[1:-1]))),
    }
    os.makedirs(
        os.path.join(REPO, "artifacts", "agentbench", "LBM-MCMP-POISEUILLE-M5", "dsv4"),
        exist_ok=True,
    )
    with open(
        os.path.join(
            REPO, "artifacts", "agentbench", "LBM-MCMP-POISEUILLE-M5", "dsv4", "root_cause.json"
        ),
        "w",
    ) as f:
        json.dump(out, f, indent=2)
    print("\nwrote artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/dsv4/root_cause.json")


if __name__ == "__main__":
    main()
