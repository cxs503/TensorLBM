#!/usr/bin/env python3
"""Independent R2 re-verification of BENCH-LBM-COUPETTE-LINEAR (mission 33729).

Reviewer-side script (does NOT trust mission 33728's report):
  A. Derive the reference values from first principles using the repo's D2Q9
     constants (cs^2, nu=(tau-1/2)/3, H_eff=ny-2) and check both design refs.
  B. Recompute the error metrics from the reviewer's own rerun of the spec
     command (runs/audit_rerun.json) with independent code.
  C. Run a from-scratch pure-numpy D2Q9 Couette solver (no tensorlbm solver
     calls, no run.py calls) at the spec parameters and compare its profile to
     the torch-based run.py output.
  D. Re-measure convergence/sensitivity (IC from rest, grid, precision) and a
     population-level momentum-flux stress estimate.

Writes docs/m33729/audit_independent.json.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
CASE = os.path.join(REPO, "benchmarks", "LBM-COUPETTE-LINEAR")
sys.path.insert(0, os.path.join(REPO, "src"))


CS2 = 1.0 / 3.0


# ---------------------------------------------------------------------------
# A. Reference derivation
# ---------------------------------------------------------------------------
def reference_check(tau=0.8, U_lid=0.1, ny=32):
    nu = (tau - 0.5) / 3.0
    H = ny - 2  # half-way BB walls at y=0.5 and y=ny-1.5
    slope = U_lid / H
    tau_w = nu * slope
    return {
        "nu_formula": "nu = (tau - 0.5)/3",
        "nu": nu,
        "H_eff": H,
        "u_profile_slope": slope,
        "wall_shear_stress": tau_w,
        "Re": U_lid * H / nu,
        "design_slope": 0.003333,
        "design_wall_shear_stress": 0.000444,
        "slope_vs_design_rel": abs(slope - 0.003333) / 0.003333,
        "tau_w_vs_design_rel": abs(tau_w - 0.000444) / 0.000444,
        "nu_implied_by_design_tau_w": 0.000444 * H / U_lid,
        "tau_implied_by_design_nu_0.1333": 3 * 0.1333 + 0.5,
    }


# ---------------------------------------------------------------------------
# B. Recompute errors from the reviewer's rerun JSON
# ---------------------------------------------------------------------------
def recompute_from_rerun(path):
    with open(path) as fh:
        r = json.load(fh)
    p = r["params"]
    U_lid, tau, ny = p["U_lid"], p["tau"], p["ny"]
    H = ny - 2
    nu = (tau - 0.5) / 3.0
    u_num = np.asarray(r["u_profile_numerical"], dtype=float)
    y = np.arange(1, ny - 1, dtype=float) - 0.5
    u_ana = U_lid * y / H
    rel = np.abs(u_num - u_ana) / np.abs(u_ana + 1e-12)
    # slope by least-squares fit (independent of the endpoint formula in run.py)
    A = np.vstack([y, np.ones_like(y)]).T
    coef, *_ = np.linalg.lstsq(A, u_num, rcond=None)
    slope_fit = float(coef[0])
    intercept_fit = float(coef[1])
    slope_end = float((u_num[-1] - u_num[0]) / (y[-1] - y[0]))
    max_dev_from_line = float(np.max(np.abs(u_num - (slope_fit * y + intercept_fit))))
    return {
        "nu": nu,
        "H": H,
        "u_profile_max_rel_err": float(np.max(rel)),
        "u_profile_mean_rel_err": float(np.mean(rel)),
        "u_profile_l2_rel_err": float(np.linalg.norm(u_num - u_ana) / np.linalg.norm(u_ana)),
        "slope_ols": slope_fit,
        "slope_endpoint": slope_end,
        "linear_fit_intercept": intercept_fit,
        "max_dev_from_fitted_line": max_dev_from_line,
        "wall_shear_stress_from_ols": nu * slope_fit,
        "rel_err_slope_ols_vs_analytic": abs(slope_fit - U_lid / H) / (U_lid / H),
        "rel_err_tau_w_vs_audited": abs(nu * slope_fit - nu * U_lid / H) / (nu * U_lid / H),
        "rel_err_tau_w_vs_design_000444": abs(nu * slope_fit - 0.000444) / 0.000444,
        "run_params": p,
        "run_results_block": r["results"],
    }


# ---------------------------------------------------------------------------
# C. From-scratch pure-numpy D2Q9 Couette solver (pre-streaming half-way BB)
# ---------------------------------------------------------------------------
# D2Q9 layout: q0 rest, 1:E 2:N 3:W 4:S, 5:NE 6:NW 7:SW 8:SE
C_NP = np.array(
    [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=np.float64
)
W_NP = np.array(
    [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36], dtype=np.float64
)
OPP_NP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)


def equilibrium_np(rho, ux, uy):
    cu = C_NP[:, 0].reshape(9, 1, 1) * ux[None] + C_NP[:, 1].reshape(9, 1, 1) * uy[None]
    u2 = (ux * ux + uy * uy)[None]
    return W_NP.reshape(9, 1, 1) * rho[None] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)


def numpy_couette(
    nx=32, ny=32, U_lid=0.1, tau=0.8, steps=2000, avg_steps=200, init="analytic", dtype=np.float32
):
    H = ny - 2
    wall = np.zeros((ny, nx), dtype=bool)
    wall[0, :] = True
    wall[-1, :] = True
    u_wall = np.zeros((ny, nx), dtype=dtype)
    u_wall[-1, :] = U_lid

    if init == "analytic":
        yy = np.arange(ny, dtype=dtype)
        u0 = np.clip(U_lid * (yy - 0.5) / H, 0.0, U_lid)[:, None] * np.ones((1, nx), dtype=dtype)
    else:
        u0 = np.zeros((ny, nx), dtype=dtype)
    u0[0, :] = 0.0
    u0[-1, :] = 0.0
    rho0 = np.ones((ny, nx), dtype=dtype)
    f = equilibrium_np(rho0, u0, np.zeros_like(u0)).astype(dtype)

    def step(f):
        f_pre = f.copy()
        # BGK collision
        rho = f.sum(axis=0)
        ux = (C_NP[:, 0].reshape(9, 1, 1) * f).sum(axis=0) / rho
        uy = (C_NP[:, 1].reshape(9, 1, 1) * f).sum(axis=0) / rho
        feq = equilibrium_np(rho, ux, uy)
        f_post = f - (f - feq) / tau
        # pre-streaming half-way bounce-back with Ladd moving-wall injection.
        # Wall-cell populations are not physical; the Ladd term must use the
        # fluid-side density (here the adjacent fluid row, rho ~ 1), NOT the
        # sum of the wall-cell populations (which is incomplete by
        # construction because only the fluid->wall directions are stored).
        f_bb = f_post.copy()
        f_bb[:, wall] = f_pre[OPP_NP][:, wall]
        cu = C_NP[:, 0].reshape(9, 1) * u_wall[wall][None, :]
        rho_adj = np.concatenate([rho[1, :], rho[-2, :]])  # bottom row then top row
        f_bb[:, wall] += (2.0 * W_NP.reshape(9, 1) * rho_adj[None, :] * cu) / CS2
        # stream (periodic x, zero-velocity padding in y outside the domain)
        out = np.zeros_like(f_bb)
        for q in range(9):
            cx, cy = int(C_NP[q, 0]), int(C_NP[q, 1])
            src = np.roll(f_bb[q], shift=cx, axis=1)
            shifted = np.zeros_like(src)
            if cy == 0:
                shifted[:] = src
            elif cy == 1:
                shifted[1:, :] = src[:-1, :]
            else:
                shifted[:-1, :] = src[1:, :]
            out[q] = shifted
        return out

    for _ in range(steps):
        f = step(f)

    prof = np.zeros(ny)
    flux = np.zeros(ny)
    for _ in range(avg_steps):
        f = step(f)
        rho = f.sum(axis=0)
        ux = (C_NP[:, 0].reshape(9, 1, 1) * f).sum(axis=0) / rho
        uy = (C_NP[:, 1].reshape(9, 1, 1) * f).sum(axis=0) / rho
        prof += ux[:, 0]
        pi_xy = (f * (C_NP[:, 0] * C_NP[:, 1]).reshape(9, 1, 1)).sum(axis=0) - rho * ux * uy
        flux += pi_xy.mean(axis=1)
    prof /= avg_steps
    flux /= avg_steps

    u_num = prof[1 : ny - 1]
    y = np.arange(1, ny - 1, dtype=float) - 0.5
    u_ana = U_lid * y / H
    rel = np.abs(u_num - u_ana) / np.abs(u_ana + 1e-12)
    flux_fluid = flux[1 : ny - 1]
    tau_w_flux = float((1.0 - 1.0 / (2.0 * tau)) * (-flux_fluid.mean()))
    return {
        "max_rel_error": float(rel.max()),
        "mean_rel_error": float(rel.mean()),
        "slope_endpoint": float((u_num[-1] - u_num[0]) / (y[-1] - y[0])),
        "tau_w_flux": tau_w_flux,
        "flux_flatness_rel": float(
            np.max(np.abs(flux_fluid - flux_fluid.mean())) / abs(flux_fluid.mean())
        ),
        "u_profile_numerical": u_num.tolist(),
    }


def main():
    out = {}
    out["reference"] = reference_check()

    # B. reviewer rerun
    rerun_path = os.path.join(REPO, "runs", "audit_rerun.json")
    out["rerun_recompute"] = recompute_from_rerun(rerun_path)

    # compare to m33728 committed results/verdict
    with open(os.path.join(CASE, "results.json")) as fh:
        committed = json.load(fh)
    with open(os.path.join(CASE, "verdict.json")) as fh:
        verdict = json.load(fh)
    rc = out["rerun_recompute"]
    out["vs_m33728"] = {
        "committed_max_rel_error": committed["results"]["max_rel_error"],
        "reviewer_max_rel_error": rc["u_profile_max_rel_err"],
        "abs_diff_max_rel_error": abs(
            committed["results"]["max_rel_error"] - rc["u_profile_max_rel_err"]
        ),
        "committed_slope": committed["results"]["u_profile_slope_numerical"],
        "reviewer_slope_ols": rc["slope_ols"],
        "verdict_got_slope": verdict["got"]["u_profile_slope"],
        "verdict_got_tau_w": verdict["got"]["wall_shear_stress"],
        "verdict_got_max_rel_err": verdict["got"]["u_profile_max_rel_err"],
        "u_profiles_max_abs_diff": float(
            np.max(
                np.abs(
                    np.asarray(committed["u_profile_numerical"])
                    - np.asarray(json.load(open(rerun_path))["u_profile_numerical"])
                )
            )
        ),
    }

    # C. from-scratch numpy solver, spec parameters
    t0 = __import__("time").time()
    npres = numpy_couette(32, 32, 0.1, 0.8, 2000, 200, "analytic", np.float32)
    npres["elapsed_s"] = __import__("time").time() - t0
    out["numpy_independent_solver"] = npres
    rr = json.load(open(rerun_path))
    out["numpy_vs_runpy"] = {
        "max_rel_error_diff": abs(npres["max_rel_error"] - rc["u_profile_max_rel_err"]),
        "slope_diff": abs(npres["slope_endpoint"] - rc["slope_endpoint"]),
        "tau_w_flux_vs_analytic_rel": abs(npres["tau_w_flux"] - 0.0003333333333333333)
        / 0.0003333333333333333,
        "profile_max_abs_diff": float(
            np.max(
                np.abs(
                    np.asarray(npres["u_profile_numerical"]) - np.asarray(rr["u_profile_numerical"])
                )
            )
        ),
        "flux_flatness_rel": npres["flux_flatness_rel"],
    }

    # D. sensitivity re-measurement with run.py's own run_couette (kwargs only)
    import importlib.util

    spec = importlib.util.spec_from_file_location("couette_run", os.path.join(CASE, "run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sens = {"ic_zero": {}, "grid": {}, "precision": {}}
    for s in (2000, 8000):
        r = mod.run_couette(8, 32, 0.1, 0.8, s, init="zero", avg_steps=200)
        sens["ic_zero"][str(s)] = r["results"]["max_rel_error"]
    for H in (50, 70):
        r = mod.run_couette(8, H + 2, 0.1, 0.8, 4000, init="analytic", avg_steps=200)
        sens["grid"][str(H)] = r["results"]["max_rel_error"]
    r64 = mod.run_couette(32, 32, 0.1, 0.8, 2000, init="analytic", avg_steps=200, dtype="float64")
    sens["precision"]["float64_max_rel_error"] = r64["results"]["max_rel_error"]
    sens["precision"]["float64_mass_drift_total"] = r64["results"]["mass_drift_total"]
    sens["precision"]["float32_mass_drift_total"] = rc["run_results_block"]["mass_drift_total"]
    out["sensitivity_recheck"] = sens

    with open(os.path.join(HERE, "audit_independent.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(
        json.dumps(
            {
                k: out[k]
                for k in ("reference", "numpy_vs_runpy", "vs_m33728", "sensitivity_recheck")
            },
            indent=2,
        )[:4000]
    )
    print("reviewer max_rel_err=", rc["u_profile_max_rel_err"])
    print("saved docs/m33729/audit_independent.json")


if __name__ == "__main__":
    main()
