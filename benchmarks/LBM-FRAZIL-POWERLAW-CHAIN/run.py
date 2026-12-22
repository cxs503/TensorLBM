#!/usr/bin/env python3
"""One-click reproduction of the LBM-FRAZIL-POWERLAW-CHAIN benchmark.

Campaign node p54w30-n08 (frazil/grease-ice suspension power-law rheology).

Runs the full chain and writes machine-readable artifacts with zero
hand-typed numbers:

* ``<out>/results.json`` -- every number used by the report
* ``benchmarks/LBM-FRAZIL-POWERLAW-CHAIN/verdict.json`` -- PASS/FAIL per
  predeclared criterion (a)-(e)

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-POWERLAW-CHAIN/run.py \
        --out runs/lbm_frazil_powerlaw_chain
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.frazil_lbm import (  # noqa: E402
    poiseuille_analytic_profile,
    run_powerlaw_poiseuille,
)
from tensorlbm.frazil_rheology import (  # noqa: E402
    DEFAULT_N_PACKED,
    DEFAULT_PHI_MAX,
    frazil_apparent_viscosity,
    frazil_consistency_index,
    frazil_flow_index,
    relative_viscosity_krieger_dougherty,
)
from tensorlbm.frazil_settling_lbm import run_settling_column  # noqa: E402
from tensorlbm.frazil_suspension import (  # noqa: E402
    DEFAULT_D_FRAZIL,
    MU_WATER,
    RHO_ICE,
    RHO_WATER,
    concentration_sweep,
    hindered_settling_velocity,
    richardson_zaki_exponent,
    single_particle_settling_velocity,
)

BENCH_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Independent reference evaluations (pure Python, no torch)
# ---------------------------------------------------------------------------

def kd_closed_form_pure_python(c_v: float, phi_max: float, eta: float) -> float:
    """Krieger-Dougherty (1959) evaluated in pure Python float arithmetic."""
    return math.pow(1.0 - c_v / phi_max, -eta * phi_max)


def rz_closed_form_pure_python(c_v: float, v_s0: float, m: float, phi_max: float) -> float:
    """Richardson-Zaki (1944) evaluated in pure Python float arithmetic."""
    return v_s0 * math.pow(1.0 - c_v / phi_max, m)


# ---------------------------------------------------------------------------
# Criterion (a): c_v -> 0 => mu_eff -> mu_w, error < 1%
# ---------------------------------------------------------------------------

def criterion_a() -> dict:
    out: dict = {"shear_rates": [], "errors": [], "einstein_dilute": []}
    for gamma in (0.01, 0.1, 1.0, 10.0, 100.0):
        mu, _ = frazil_apparent_viscosity(0.0, gamma, mu_water=MU_WATER)
        mu = float(torch.as_tensor(mu).reshape(-1)[0])
        out["shear_rates"].append(gamma)
        out["errors"].append(abs(mu / MU_WATER - 1.0))
    # Einstein dilute limit: KD must agree with 1 + [eta] c_v to O(c_v^2)
    for c_v in (1e-6, 1e-5, 1e-4, 1e-3):
        kd = float(relative_viscosity_krieger_dougherty(c_v))
        einstein = 1.0 + 2.5 * c_v
        out["einstein_dilute"].append(
            {"c_v": c_v, "kd": kd, "einstein": einstein, "abs_dev": abs(kd - einstein)}
        )
    max_err = max(out["errors"])
    out["max_error"] = max_err
    out["pass"] = bool(max_err < 0.01)
    return out


# ---------------------------------------------------------------------------
# Criterion (b): power-law Poiseuille LBM vs analytic, error < 5%
# ---------------------------------------------------------------------------

def _poiseuille_case(n: float, p: dict) -> dict:
    h_half = 0.5 * float(p["H"])
    gamma_wall = (n + 1.0) * p["u_ref"] / (n * h_half)
    K = p["nu_ref"] * gamma_wall ** (1.0 - n)
    ax = p["nu_ref"] * gamma_wall / h_half
    t0 = time.time()
    res = run_powerlaw_poiseuille(
        n=n,
        K=K,
        ax=ax,
        H=p["H"],
        nx=p["nx"],
        nu_max=p["nu_max"],
        max_steps=p["max_steps"],
        tol=p["tol"],
        avg_steps=p["avg_steps"],
        closure=p["closure"],
        init=p["init"],
    )
    u_exact, _ = poiseuille_analytic_profile(p["H"], n, K, ax)
    u_num = res["profile"].double()
    l2 = float(torch.linalg.vector_norm(u_num - u_exact) / torch.linalg.vector_norm(u_exact))
    q_num = float(u_num.sum())
    q_exact = float(u_exact.sum())
    return {
        "n": n,
        "K": K,
        "ax": ax,
        "gamma_wall": gamma_wall,
        "steps": int(res["steps"]),
        "wall_time_s": round(time.time() - t0, 2),
        "flow_rate_relative_error": abs(q_num - q_exact) / q_exact,
        "l2_relative_error": l2,
        "peak_relative_error": abs(float(u_num.max()) - float(u_exact.max())) / float(u_exact.max()),
        "q_num": q_num,
        "q_exact": q_exact,
        "u_max_num": float(u_num.max()),
        "u_max_exact": float(u_exact.max()),
        "profile_num": [float(v) for v in u_num],
        "profile_exact": [float(v) for v in u_exact],
    }


def criterion_b(p: dict) -> dict:
    cases = [_poiseuille_case(n, p) for n in p["n_values"]]
    # the predeclared quantity is the flow rate (Q); L2/peak are reported
    max_err = max(c["flow_rate_relative_error"] for c in cases)
    return {
        "cases": cases,
        "max_error": max_err,
        "max_l2_error": max(c["l2_relative_error"] for c in cases),
        "max_peak_error": max(c["peak_relative_error"] for c in cases),
        "pass": bool(max_err < 0.05),
    }


# ---------------------------------------------------------------------------
# Criterion (c): hindered settling vs Richardson-Zaki, error < 10%
# ---------------------------------------------------------------------------

def criterion_c(p: dict) -> dict:
    # (i) closure vs independent closed form
    single = single_particle_settling_velocity(
        DEFAULT_D_FRAZIL, rho_particle=RHO_ICE, rho_fluid=RHO_WATER, mu_fluid=MU_WATER
    )
    v_s0_si = float(single["velocity"])
    re_p = float(single["reynolds"])
    m = float(richardson_zaki_exponent(re_p))
    closure_rows = []
    for c_v in (0.05, 0.1, 0.2, 0.3, 0.4):
        v_num = float(hindered_settling_velocity(c_v, v_s0_si, exponent=m, phi_max=DEFAULT_PHI_MAX))
        v_ref = rz_closed_form_pure_python(c_v, v_s0_si, m, DEFAULT_PHI_MAX)
        closure_rows.append(
            {"c_v": c_v, "v_num": v_num, "v_ref": v_ref, "rel_error": abs(v_num - v_ref) / v_ref}
        )
    # (ii) LBM settling column: interface must fall at v_s(c0)
    col = p["lbm_settling_column"]
    t0 = time.time()
    run = run_settling_column(
        col["c0"],
        v_s0=col["v_s0"],
        exponent=col["exponent"],
        H=col["H"],
        nx=col["nx"],
        max_steps=col["max_steps"],
        check_every=col["check_every"],
        travel_cells=col["travel_cells"],
    )
    v_expected = rz_closed_form_pure_python(
        col["c0"], col["v_s0"], col["exponent"], DEFAULT_PHI_MAX
    )
    v_lbm = float(run["interface_velocity"])
    lbm_err = abs(v_lbm - v_expected) / v_expected
    return {
        "single_particle": {"v_s0_si": v_s0_si, "re_p": re_p, "m": m},
        "closure_rows": closure_rows,
        "lbm_column": {
            "c0": col["c0"],
            "v_expected": v_expected,
            "v_lbm": v_lbm,
            "rel_error": lbm_err,
            "mass_drift": float(run["mass_drift"]),
            "steps": int(run["steps"]),
            "wall_time_s": round(time.time() - t0, 2),
        },
        "max_error": max(
            max(r["rel_error"] for r in closure_rows), lbm_err
        ),
        "pass": bool(
            max(max(r["rel_error"] for r in closure_rows), lbm_err) < 0.10
        ),
    }


# ---------------------------------------------------------------------------
# Criterion (d): Krieger-Dougherty viscosity vs analytic, error < 5%
# ---------------------------------------------------------------------------

def criterion_d() -> dict:
    rows = []
    for c_v in (0.05, 0.1, 0.2, 0.3, 0.4):
        mu_num = float(relative_viscosity_krieger_dougherty(c_v, DEFAULT_PHI_MAX))
        mu_ref = kd_closed_form_pure_python(c_v, DEFAULT_PHI_MAX, 2.5)
        rows.append(
            {
                "c_v": c_v,
                "mu_r_num": mu_num,
                "mu_r_ref": mu_ref,
                "rel_error": abs(mu_num - mu_ref) / mu_ref,
            }
        )
    max_err = max(r["rel_error"] for r in rows)
    return {"rows": rows, "max_error": max_err, "pass": bool(max_err < 0.05)}


# ---------------------------------------------------------------------------
# Criterion (e): full chain, n=1 degradation
# ---------------------------------------------------------------------------

def criterion_e() -> dict:
    checks: dict = {}
    n0 = float(frazil_flow_index(0.0))
    k0 = float(frazil_consistency_index(0.0, mu_water=MU_WATER))
    checks["n_at_cv0"] = n0
    checks["K_at_cv0"] = k0
    mu_errors = []
    for gamma in (0.01, 0.1, 1.0, 10.0, 100.0):
        mu, n = frazil_apparent_viscosity(0.0, gamma, mu_water=MU_WATER)
        mu = float(torch.as_tensor(mu).reshape(-1)[0])
        mu_errors.append(abs(mu / MU_WATER - 1.0))
        checks[f"n_at_gamma_{gamma}"] = float(n)
    checks["mu_app_errors"] = mu_errors
    # n=1.0 LBM member of criterion (b) is the Newtonian degradation run
    return {
        **checks,
        "max_error": max(mu_errors),
        "pass": bool(
            abs(n0 - 1.0) < 1e-12
            and abs(k0 - MU_WATER) / MU_WATER < 1e-12
            and max(mu_errors) < 0.01
        ),
    }


# ---------------------------------------------------------------------------
# Physical answer: mu_eff(c_v) and v_s(c_v) over c_v = 0 -> 0.4
# ---------------------------------------------------------------------------

def physical_answer() -> dict:
    cv_grid = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    sweep = concentration_sweep(
        tuple(cv_grid),
        (0.1, 1.0, 10.0, 100.0),
        diameter=DEFAULT_D_FRAZIL,
        rho_particle=RHO_ICE,
        rho_fluid=RHO_WATER,
        mu_water=MU_WATER,
        phi_max=DEFAULT_PHI_MAX,
        n_packed=DEFAULT_N_PACKED,
    )
    rows = []
    for row in sweep["rows"]:
        rows.append(
            {
                "c_v": row["concentration"],
                "mu_relative_kd": row["mu_relative_kd"],
                "flow_index": row["flow_index"],
                "consistency_index": row["consistency_index"],
                "mu_eff_shear_1": row["mu_eff_shear_1"],
                "mu_eff_at_shear_rates": row["mu_eff_at_shear_rates"],
                "settling_velocity_ratio": row["settling_velocity_ratio"],
                "drag_amplification": row["drag_amplification"],
                "flow_capacity_ratio": row["flow_capacity_ratio"],
            }
        )
    return {
        "single_particle": sweep["single_particle"],
        "rows": rows,
        "mu_eff_cv0_to_cv04": {
            "mu_r_at_0": rows[0]["mu_relative_kd"],
            "mu_r_at_04": rows[-1]["mu_relative_kd"],
            "growth_factor": rows[-1]["mu_relative_kd"] / rows[0]["mu_relative_kd"],
        },
        "v_s_decay_cv0_to_cv04": {
            "v_s_ratio_at_0": rows[0]["settling_velocity_ratio"],
            "v_s_ratio_at_04": rows[-1]["settling_velocity_ratio"],
            "decay_factor": rows[0]["settling_velocity_ratio"] / rows[-1]["settling_velocity_ratio"],
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/lbm_frazil_powerlaw_chain")
    args = ap.parse_args()

    case = json.loads((BENCH_DIR / "case.json").read_text())
    p = case["parameters"]

    t0 = time.time()
    results = {
        "benchmark": case["benchmark"],
        "campaign_node": case["campaign_node"],
        "parameters": p,
        "criteria": {
            "a_dilute_limit": criterion_a(),
            "b_poiseuille": criterion_b(p["lbm_poiseuille"]),
            "c_settling": criterion_c(p),
            "d_krieger_dougherty": criterion_d(),
            "e_full_chain": criterion_e(),
        },
        "physical_answer": physical_answer(),
        "wall_time_s": round(time.time() - t0, 2),
    }

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    verdict = {
        "benchmark": case["benchmark"],
        "campaign_node": case["campaign_node"],
        "mission_id": case["mission_id"],
        "verdict": "PASS" if all(c["pass"] for c in results["criteria"].values()) else "FAIL",
        "criteria": {
            name: {
                "pass": c["pass"],
                "max_error": c["max_error"],
                "tolerance": case["criteria"][name]["tolerance"],
            }
            for name, c in results["criteria"].items()
        },
        "repro_cmd": case["repro_cmd"],
        "artifacts": [str(out_dir / "results.json"), str(BENCH_DIR / "verdict.json")],
    }
    (BENCH_DIR / "verdict.json").write_text(json.dumps(verdict, indent=2))

    print(json.dumps(verdict["criteria"], indent=2))
    print(f"verdict: {verdict['verdict']}  (wall {verdict and results['wall_time_s']} s)")
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
