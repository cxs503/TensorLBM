"""One-click reproducible runner for benchmark LBM-FRAZIL-KD-VISCOSITY-SWEEP.

Verifies the frazil-ice suspension *relative-viscosity closure*

    mu_r(phi) = (1 - phi/phi_max)^(-[eta]*phi_max),   phi_max=0.60, [eta]=2.5

implemented in the TensorLBM module ``tensorlbm.frazil_rheology``
(function ``relative_viscosity_krieger_dougherty``) against the analytic
Krieger-Dougherty (1959) reference values at four concentrations
(phi = 0.1, 0.2, 0.3, 0.4), plus the Einstein (1906) dilute-limit check.

This is a *pure closure evaluation* (no lattice-Boltzmann simulation): the
benchmark pins the analytic surface of the module, which is the hand-off
used by the C2 thrust-loss / A2 viscosity-window consumers.  It reuses the
existing TensorLBM capability -- it does not re-implement the formula.

Reference verification (step 0 of the benchmark protocol, done in m33169):
  * The four K-D reference values were independently re-computed in-environment
    from the closed form ``(1-phi/0.6)^(-1.5)``:
        phi=0.1 -> 1.314534138012399
        phi=0.2 -> 1.8371173070873836
        phi=0.3 -> 2.8284271247461903
        phi=0.4 -> 5.196152422706634
    All match the design values to machine precision; no design-value
    correction was needed.
  * Einstein (1906) dilute limit: mu_r = 1 + [eta]*phi with [eta]=2.5.
    The K-D closure must reproduce this limit: its slope at phi=0 equals
    [eta] exactly (checked numerically, tolerance 1e-3 relative).  At the
    lowest sweep point phi=0.1 the K-D value sits 5.16% above the linear
    limit -- expected, since the dilute law is only valid for phi ~< 0.05;
    this point is reported as an informational cross-check, not a gate.

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-VISCOSITY-SWEEP/run.py \
        --phi 0.1,0.2,0.3,0.4 --phi-max 0.6 --intrinsic 2.5 \
        --out runs/lbm_frazil_kd_viscosity_sweep

Writes ``results.json`` (raw, zero-hand-copy) into the ``--out`` directory
and ``verdict.json`` (PASS/FAIL per the benchmark protocol) into this
benchmark directory.  Exit code 0 = PASS, 1 = FAIL.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.frazil_rheology import (  # noqa: E402
    relative_viscosity_krieger_dougherty,
)

DEFAULT_PHI = [0.1, 0.2, 0.3, 0.4]
PHI_MAX = 0.60
INTRINSIC = 2.5
EINSTEIN_SLOPE_TOL = 1e-3  # relative tolerance on d(mu_r)/dphi at phi=0
EINSTEIN_EPS = 1e-6  # forward-difference step for the slope check
MISSION_ID = 33169
ROUND = 1


def _load_case() -> dict:
    with open(HERE / "case.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _independent_ref(formula: str, phi: float, phi_max: float, intrinsic: float) -> float:
    """Evaluate the case-spec independent formula (no repo code involved).

    The formula string comes from case.json (the design spec), so this path
    is independent of the module under test.  Only the three named variables
    are exposed to the evaluation.
    """
    ns = {"phi": phi, "phi_max": phi_max, "intrinsic_viscosity": intrinsic}
    return float(eval(formula, {"__builtins__": {}}, ns))  # noqa: S307 - spec formula


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phi", default=",".join(map(str, DEFAULT_PHI)), help="comma-separated concentrations"
    )
    ap.add_argument("--phi-max", type=float, default=PHI_MAX)
    ap.add_argument("--intrinsic", type=float, default=INTRINSIC)
    ap.add_argument(
        "--out",
        default="runs/lbm_frazil_kd_viscosity_sweep",
        help="output directory (results.json) or .json file path",
    )
    args = ap.parse_args()

    case = _load_case()
    phi_list = [float(x) for x in args.phi.split(",") if x.strip()]
    phi_max = args.phi_max
    intrinsic = args.intrinsic
    rel_tol = float(case["tolerance"]["rel_tol"])
    formula = case["params"]["independent_formula"]

    # --- reference map from the case spec (design values) -------------------
    ref_by_phi = {}
    for r in case["ref"]:
        key = r["quantity"]  # e.g. "mu_r(phi=0.1)"
        ref_by_phi[float(key.split("=")[1].rstrip(")"))] = r

    # --- sweep: module value vs independent closed form ---------------------
    sweep = []
    for phi in phi_list:
        got = relative_viscosity_krieger_dougherty(phi, phi_max, intrinsic)
        ref_design = ref_by_phi.get(phi)
        ref_indep = _independent_ref(formula, phi, phi_max, intrinsic)
        # design value must agree with the in-environment recomputation
        if ref_design is not None:
            design_dev = abs(ref_design["value"] - ref_indep) / abs(ref_indep)
        else:
            design_dev = None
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

    # --- Einstein (1906) dilute-limit check ----------------------------------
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
                    "phi ~< 0.05, so a few-percent deviation at the lowest sweep "
                    "point is expected and is not a gate"
                ),
            },
        }

    verdict = (
        "PASS"
        if all(s["pass"] for s in sweep) and (einstein is None or einstein["pass"])
        else "FAIL"
    )

    # --- outputs --------------------------------------------------------------
    out = Path(args.out)
    if out.suffix == ".json":
        results_path = out
        out_dir = results_path.parent
    else:
        out_dir = out
        results_path = out / "results.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "benchmark": case["code"],
        "params": {
            "phi": phi_list,
            "phi_max": phi_max,
            "intrinsic_viscosity": intrinsic,
            "dtype": case["params"]["dtype"],
            "mu_water": case["params"]["mu_water"],
            "shear_rate": case["params"]["shear_rate"],
            "note": (
                "K-D relative viscosity is a Newtonian closure (shear-rate independent); "
                "mu_water and shear_rate are context parameters, the checked quantity is "
                "the dimensionless mu_r"
            ),
        },
        "sweep": sweep,
        "einstein_limit_check": einstein,
        "tolerance": case["tolerance"],
        "verdict": verdict,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    ref_block = {s["phi"]: s["ref_independent"] for s in sweep}
    got_block = {s["phi"]: s["got"] for s in sweep}
    err_block = {s["phi"]: s["rel_error"] for s in sweep}
    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "benchmark": case["code"],
        "anchor": "BENCH-LBM-FRAZIL-KD-VISCOSITY-SWEEP",
        "ref": {
            f"mu_r(phi={s['phi']})": {
                "value": s["ref_independent"],
                "design_value": s["ref_design"],
                "source": (
                    "Krieger & Dougherty (1959), Trans. Soc. Rheol. 3:137; "
                    "mu_r=(1-phi/phi_max)^(-[eta]*phi_max), phi_max=0.60, [eta]=2.5; "
                    "independently recomputed in-environment from the case-spec formula"
                ),
            }
            for s in sweep
        },
        "got": got_block,
        "rel_error": err_block,
        "einstein_limit_check": einstein,
        "tolerance": case["tolerance"],
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-VISCOSITY-SWEEP/run.py "
            f"--phi {','.join(map(str, phi_list))} --phi-max {phi_max} "
            f"--intrinsic {intrinsic} --out {args.out}"
        ),
        "artifacts": [
            str(results_path),
            str(HERE / "verdict.json"),
        ],
        "notes": (
            "Pure closure evaluation (no LBM simulation): verifies "
            "tensorlbm.frazil_rheology.relative_viscosity_krieger_dougherty against the "
            "analytic Krieger-Dougherty (1959) closed form at phi=0.1/0.2/0.3/0.4 "
            "(phi_max=0.60, [eta]=2.5, float64). Step-0 reference check: all four design "
            "values match the in-environment recomputation to machine precision, no "
            "correction needed. Einstein (1906) dilute limit: K-D slope at phi=0 equals "
            "[eta]=2.5 within 1e-3 relative (gate); K-D at phi=0.1 sits 5.16% above the "
            "linear limit 1+2.5*phi, expected for phi>0.05 (informational, not a gate)."
        ),
    }
    with open(HERE / "verdict.json", "w", encoding="utf-8") as f:
        json.dump(verdict_doc, f, indent=2, ensure_ascii=False)

    print(
        json.dumps(
            {
                "verdict": verdict,
                "results": str(results_path),
                "max_rel_error": max(s["rel_error"] for s in sweep),
            },
            indent=2,
        )
    )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
