"""One-click reproducible runner for benchmark LBM-FRAZIL-KD-VERIFIED.

Verifies the frazil-ice suspension relative-viscosity closure

    mu_r(phi) = (1 - phi/phi_max)^(-[eta]*phi_max),   phi_max=0.60, [eta]=2.5

implemented in ``tensorlbm.frazil_rheology.relative_viscosity_krieger_dougherty``
against the Krieger & Dougherty (1959) closed form at phi = 0.1, 0.2, 0.3, 0.4.

Pure closure evaluation: no lattice-Boltzmann simulation is run.  The
benchmark reuses the existing TensorLBM capability (no re-implementation of
the correlation) and adds supporting checks around it:

  G1  mu_r(phi) vs the case-spec independent closed form at 4 concentrations
      (gate: rel_error <= 10% == case tolerance).
  G2  Einstein (1906) dilute limit: d(mu_r)/dphi at phi=0 equals [eta] (1e-3).
  G3  Boundary phi=0 -> mu_r == 1 exactly.
  G4  Out-of-domain guard: phi >= phi_max and phi < 0 raise FrazilRheologyError.
  I1  Tensor container parity: torch tensor input (float64) matches scalar path.
  I2  Sensitivity: logarithmic sensitivity d ln(mu_r)/d ln(phi_max) and
      d ln(mu_r)/d ln(phi) by central differences (informational).
  I3  Precision sensitivity: float32 vs float64 deviation (informational).

Step-0 reference check (independent recomputation in-environment, float64):
    phi=0.1 -> 1.314534138012399
    phi=0.2 -> 1.8371173070873836
    phi=0.3 -> 2.8284271247461903
    phi=0.4 -> 5.196152422706634
All four match the design values to machine precision; no correction needed.

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-VERIFIED/run.py \
        --phi 0.1,0.2,0.3,0.4 --phi-max 0.6 --intrinsic 2.5 \
        --out runs/lbm_frazil_kd_verified

Writes ``results.json`` and ``verdict.json`` into ``--out``. An explicit
JSON output file receives a sibling ``<stem>.verdict.json``. Exit code
0 = PASS, 1 = FAIL.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.frazil_rheology import (  # noqa: E402
    FrazilRheologyError,
    relative_viscosity_krieger_dougherty,
)

DEFAULT_PHI = [0.1, 0.2, 0.3, 0.4]
PHI_MAX = 0.60
INTRINSIC = 2.5
EINSTEIN_SLOPE_TOL = 1e-3
EINSTEIN_EPS = 1e-6
MISSION_ID = 35438
ROUND = 1
BENCHMARK = "LBM-FRAZIL-KD-VERIFIED"
ANCHOR = "BENCH-LBM-FRAZIL-KD-VERIFIED"


def _load_case() -> dict:
    with open(HERE / "case.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _independent_ref(formula: str, phi: float, phi_max: float, intrinsic: float) -> float:
    """Evaluate the case-spec independent formula (no repo code involved)."""
    ns = {"phi": phi, "phi_max": phi_max, "intrinsic_viscosity": intrinsic}
    return float(eval(formula, {"__builtins__": {}}, ns))  # noqa: S307 - spec formula


def _guard_check(phi_max: float, intrinsic: float) -> dict:
    """Out-of-domain guard must raise for phi >= phi_max and phi < 0."""
    out = {}
    for label, phi in (("phi_eq_phi_max", phi_max), ("phi_negative", -0.1)):
        try:
            relative_viscosity_krieger_dougherty(phi, phi_max, intrinsic)
            out[label] = {"raised": False, "pass": False}
        except FrazilRheologyError as exc:
            out[label] = {"raised": True, "pass": True, "message": str(exc)}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def _tensor_parity(phi_list, phi_max: float, intrinsic: float) -> dict:
    """torch float64 tensor path must match the scalar path bit-for-bit."""
    try:
        import torch

        t = torch.tensor(phi_list, dtype=torch.float64)
        got_t = relative_viscosity_krieger_dougherty(t, phi_max, intrinsic).tolist()
        got_s = [relative_viscosity_krieger_dougherty(p, phi_max, intrinsic) for p in phi_list]
        diffs = [abs(a - b) for a, b in zip(got_t, got_s)]
        return {
            "max_abs_diff": max(diffs),
            "pass": max(diffs) == 0.0,
            "tensor_values": got_t,
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"pass": False, "error": f"{type(exc).__name__}: {exc}"}


def _sensitivities(phi_max: float, intrinsic: float) -> dict:
    """Logarithmic sensitivities of mu_r at the mid sweep point phi=0.3."""
    phi = 0.3
    h = 1e-4
    mu0 = relative_viscosity_krieger_dougherty(phi, phi_max, intrinsic)

    pm_lo = relative_viscosity_krieger_dougherty(phi, phi_max * (1 - h), intrinsic)
    pm_hi = relative_viscosity_krieger_dougherty(phi, phi_max * (1 + h), intrinsic)
    ph_lo = relative_viscosity_krieger_dougherty(phi * (1 - h), phi_max, intrinsic)
    ph_hi = relative_viscosity_krieger_dougherty(phi * (1 + h), phi_max, intrinsic)
    dln_dln_pm = (math.log(pm_hi) - math.log(pm_lo)) / (
        math.log(phi_max * (1 + h)) - math.log(phi_max * (1 - h))
    )
    dln_dln_phi = (math.log(ph_hi) - math.log(ph_lo)) / (
        math.log(phi * (1 + h)) - math.log(phi * (1 - h))
    )
    # analytic: ln mu = -[eta]*phi_max*ln(1-phi/phi_max)
    ana_phi = intrinsic * phi_max * phi / (phi_max - phi)
    ana_pm = math.log(mu0) - intrinsic * phi * phi_max / (phi_max - phi)
    return {
        "phi": phi,
        "mu_r_at_phi": mu0,
        "dln_mu_dln_phi_max": dln_dln_pm,
        "analytic_dln_mu_dln_phi_max": ana_pm,
        "dln_mu_dln_phi": dln_dln_phi,
        "analytic_dln_mu_dln_phi": ana_phi,
        "note": "informational: shows the closure's steepness near the packed limit",
    }


def _precision_sensitivity(phi_list, phi_max: float, intrinsic: float) -> dict:
    """Evaluate the same closed form in float32 and compare to float64."""
    def _f32(phi: float) -> float:
        import numpy as np

        p = np.float32(phi)
        pm = np.float32(phi_max)
        k = np.float32(-intrinsic * phi_max)
        return float((np.float32(1.0) - p / pm) ** k)

    devs = {}
    for phi in phi_list:
        v64 = relative_viscosity_krieger_dougherty(phi, phi_max, intrinsic)
        v32 = _f32(phi)
        devs[phi] = abs(v32 - v64) / abs(v64)
    return {
        "rel_dev_float32_vs_float64": devs,
        "max_rel_dev": max(devs.values()),
        "note": "informational: case spec pins dtype=float64",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phi", default=",".join(map(str, DEFAULT_PHI)), help="comma-separated concentrations"
    )
    ap.add_argument("--phi-max", type=float, default=PHI_MAX)
    ap.add_argument("--intrinsic", type=float, default=INTRINSIC)
    ap.add_argument(
        "--out",
        default="runs/lbm_frazil_kd_verified",
        help="output directory or .json result file (a verdict is written alongside it)",
    )
    args = ap.parse_args()

    case = _load_case()
    phi_list = [float(x) for x in args.phi.split(",") if x.strip()]
    phi_max = args.phi_max
    intrinsic = args.intrinsic
    rel_tol = float(case["tolerance"]["rel_tol"])
    formula = case["params"]["independent_formula"]

    ref_by_phi = {}
    for r in case["ref"]:
        key = r["quantity"]
        ref_by_phi[float(key.split("=")[1].rstrip(")"))] = r

    # --- G1: sweep, module value vs independent closed form ------------------
    sweep = []
    for phi in phi_list:
        got = relative_viscosity_krieger_dougherty(phi, phi_max, intrinsic)
        ref_design = ref_by_phi.get(phi)
        ref_indep = _independent_ref(formula, phi, phi_max, intrinsic)
        design_dev = (
            abs(ref_design["value"] - ref_indep) / abs(ref_indep) if ref_design else None
        )
        rel_err = abs(got - ref_indep) / abs(ref_indep)
        sweep.append(
            {
                "phi": phi,
                "got": got,
                "ref_design": ref_design["value"] if ref_design else None,
                "ref_independent": ref_indep,
                "design_vs_independent_rel_dev": design_dev,
                "rel_error": rel_err,
                "pass": rel_err <= rel_tol,
            }
        )

    # --- G2: Einstein (1906) dilute-limit slope ------------------------------
    einstein = None
    if case["params"].get("include_einstein_limit_check"):
        slope = (
            relative_viscosity_krieger_dougherty(EINSTEIN_EPS, phi_max, intrinsic) - 1.0
        ) / EINSTEIN_EPS
        slope_err = abs(slope - intrinsic) / intrinsic
        phi_lo = min(phi_list)
        kd_lo = relative_viscosity_krieger_dougherty(phi_lo, phi_max, intrinsic)
        einstein_lo = 1.0 + intrinsic * phi_lo
        einstein = {
            "slope_at_zero": slope,
            "expected": intrinsic,
            "rel_error": slope_err,
            "tolerance": EINSTEIN_SLOPE_TOL,
            "pass": slope_err <= EINSTEIN_SLOPE_TOL,
            "dilute_crosscheck": {
                "phi": phi_lo,
                "mu_kd": kd_lo,
                "mu_einstein_linear": einstein_lo,
                "rel_dev": abs(kd_lo - einstein_lo) / einstein_lo,
                "note": (
                    "informational only: the dilute law 1+[eta]*phi is valid for "
                    "phi ~< 0.05; deviation at the lowest sweep point is expected"
                ),
            },
        }

    # --- G3: zero-concentration boundary -------------------------------------
    zero_check = {
        "got": relative_viscosity_krieger_dougherty(0.0, phi_max, intrinsic),
        "expected": 1.0,
        "pass": relative_viscosity_krieger_dougherty(0.0, phi_max, intrinsic) == 1.0,
    }

    # --- G4: out-of-domain guard ---------------------------------------------
    guard = _guard_check(phi_max, intrinsic)

    # --- I1..I3 informational cross-checks -----------------------------------
    tensor_parity = _tensor_parity(phi_list, phi_max, intrinsic)
    sensitivities = _sensitivities(phi_max, intrinsic)
    precision = _precision_sensitivity(phi_list, phi_max, intrinsic)

    gates = {
        "G1_mu_r_vs_closed_form": all(s["pass"] for s in sweep),
        "G2_einstein_slope": einstein["pass"] if einstein else True,
        "G3_phi_zero_identity": zero_check["pass"],
        "G4_domain_guard": guard["pass"],
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"

    # --- outputs ---------------------------------------------------------------
    out = Path(args.out)
    if out.suffix == ".json":
        results_path = out
        verdict_path = out.with_name(f"{out.stem}.verdict.json")
    else:
        results_path = out / "results.json"
        verdict_path = out / "verdict.json"
    archived_verdict = HERE / "verdict.json"
    if archived_verdict.resolve() in (results_path.resolve(), verdict_path.resolve()):
        ap.error("--out would overwrite the archived benchmark verdict")
    results_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "benchmark": BENCHMARK,
        "anchor": ANCHOR,
        "mission_id": MISSION_ID,
        "params": {
            "phi": phi_list,
            "phi_max": phi_max,
            "intrinsic_viscosity": intrinsic,
            "dtype": case["params"].get("dtype"),
            "independent_formula": formula,
        },
        "sweep": sweep,
        "einstein_limit_check": einstein,
        "zero_concentration_check": zero_check,
        "domain_guard": guard,
        "tensor_parity": tensor_parity,
        "sensitivity": sensitivities,
        "precision_sensitivity": precision,
        "gates": gates,
        "tolerance": case["tolerance"],
        "verdict": verdict,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    ref_block = {
        f"mu_r(phi={s['phi']})": {
            "value": s["ref_independent"],
            "design_value": s["ref_design"],
            "source": (
                "Krieger & Dougherty (1959), Trans. Soc. Rheol. 3(1):137-152; "
                "mu_r=(1-phi/phi_max)^(-[eta]*phi_max), phi_max=0.60, [eta]=2.5; "
                "independently recomputed in-environment from the case-spec formula"
            ),
        }
        for s in sweep
    }
    got_block = {str(s["phi"]): s["got"] for s in sweep}
    err_block = {str(s["phi"]): s["rel_error"] for s in sweep}
    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "benchmark": BENCHMARK,
        "anchor": ANCHOR,
        "ref": ref_block,
        "got": got_block,
        "rel_error": err_block,
        "tolerance": case["tolerance"],
        "supporting_checks": {
            "einstein_limit_check": einstein,
            "zero_concentration_check": zero_check,
            "domain_guard": guard,
            "tensor_parity": tensor_parity,
            "sensitivity": sensitivities,
            "precision_sensitivity": precision,
            "gates": gates,
        },
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-VERIFIED/run.py "
            f"--phi {','.join(map(str, phi_list))} --phi-max {phi_max} "
            f"--intrinsic {intrinsic} --out {args.out}"
        ),
        "artifacts": [str(results_path), str(verdict_path)],
        "notes": (
            "Pure closure evaluation (no LBM simulation): verifies "
            "tensorlbm.frazil_rheology.relative_viscosity_krieger_dougherty against the "
            "analytic Krieger & Dougherty (1959) closed form at phi=0.1/0.2/0.3/0.4 "
            "(phi_max=0.60, [eta]=2.5, float64). Step-0 reference check: all four design "
            "values reproduce the in-environment recomputation to machine precision; no "
            "correction needed. Supporting checks: Einstein (1906) dilute slope = [eta] "
            "within 1e-3, phi=0 identity, out-of-domain guard (phi>=phi_max, phi<0), "
            "torch float64 tensor parity, logarithmic sensitivity and float32/float64 "
            "precision sensitivity (informational)."
        ),
    }
    with verdict_path.open("w", encoding="utf-8") as f:
        json.dump(verdict_doc, f, indent=2, ensure_ascii=False)

    print(
        json.dumps(
            {
                "verdict": verdict,
                "gates": gates,
                "results": str(results_path),
                "max_rel_error": max(s["rel_error"] for s in sweep),
            },
            indent=2,
        )
    )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
