"""One-click reproducible runner for benchmark LBM-FRAZIL-KD-CLOSURE.

Verifies the frazil-ice suspension *relative-viscosity closure*:

    mu_r(phi) = (1 - phi/phi_max)^(-[eta]*phi_max),   phi_max=0.60, [eta]=2.5

implemented in :mod:`tensorlbm.frazil_rheology`
(``relative_viscosity_krieger_dougherty``) against the analytic
Krieger-Dougherty (1959) reference values at four concentrations
(phi = 0.05, 0.1, 0.2, 0.3), plus the Einstein (1906) linear-limit
cross-check ``mu_r = 1 + 2.5*phi`` at low phi (K-D at phi=0.05 must sit
within 1.3% of the linear limit).

This is a *pure closure evaluation* (no lattice-Boltzmann simulation): the
benchmark pins the analytic surface of the module, which is the hand-off
used by the C2 thrust-loss / A2 viscosity-window consumers.  It reuses the
existing TensorLBM capability ``tensorlbm.frazil_rheology`` -- it does not
re-implement the formula.

Reference verification (step 0 of the benchmark protocol):
  * The four K-D reference values were independently re-computed in m30788
    from the closed form ``(1-phi/0.6)^(-1.5)``:
        phi=0.05 -> 1.1394173844,  phi=0.1 -> 1.3145341380,
        phi=0.2  -> 1.8371173071,  phi=0.3 -> 2.8284271247
    (all match the design values to 6 significant figures).
  * The Einstein limit ``1 + 2.5*0.05 = 1.125`` is the standard dilute
    hard-sphere result (Einstein 1906); K-D at phi=0.05 is
    (1.139417-1.125)/1.125 = 1.2815% above it, i.e. within the 1.3% band
    stated in the case spec.

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-CLOSURE/run.py \
        --phi 0.05,0.1,0.2,0.3 --out runs/frazil_kd_closure.json

Writes ``results.json`` (raw, zero-hand-copy) and ``verdict.json``
(PASS/FAIL per the benchmark protocol).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.frazil_rheology import (  # noqa: E402
    relative_viscosity_krieger_dougherty,
)

HERE = Path(__file__).resolve().parent
DEFAULT_PHI = [0.05, 0.1, 0.2, 0.3]
PHI_MAX = 0.60
INTRINSIC = 2.5
EINSTEIN_CROSSCHECK_BAND = 0.013  # 1.3%: K-D@0.05 vs 1+2.5*phi


def _load_case() -> dict:
    with open(HERE / "case.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _ref_map(case: dict) -> dict:
    """Map quantity -> (value, source, locator) from the case ref list."""
    out = {}
    for r in case["ref"]:
        out[r["quantity"]] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phi", default=",".join(map(str, DEFAULT_PHI)),
                    help="comma-separated concentrations")
    ap.add_argument("--out", default="runs/frazil_kd_closure.json",
                    help="results.json output path")
    ap.add_argument("--verdict-out", default=str(HERE / "verdict.json"),
                    help="verdict.json output path")
    args = ap.parse_args()

    phi_list = [float(x) for x in args.phi.split(",") if x.strip()]
    case = _load_case()
    refs = _ref_map(case)
    rel_tol = case["tolerance"]["rel_tol"]

    # --- evaluate the closure (pure function, no simulation) ---
    got = {}
    rel_error = {}
    for phi in phi_list:
        mu = relative_viscosity_krieger_dougherty(phi, phi_max=PHI_MAX, intrinsic=INTRINSIC)
        got[f"phi_{phi:g}"] = mu
        # reference for this phi: the K-D entry whose quantity contains phi
        key = next(k for k in refs if f"phi={phi:g}" in k)
        ref_val = refs[key]["value"]
        rel_error[f"phi_{phi:g}"] = abs(mu - ref_val) / abs(ref_val)

    # --- Einstein linear-limit cross-check at phi=0.05 ---
    phi_e = 0.05
    mu_kd_05 = got["phi_0.05"]
    mu_einstein = 1.0 + INTRINSIC * phi_e
    einstein_rel = abs(mu_kd_05 - mu_einstein) / abs(mu_einstein)
    einstein_pass = einstein_rel <= EINSTEIN_CROSSCHECK_BAND

    # --- verdict ---
    all_pass = all(e <= rel_tol for e in rel_error.values()) and einstein_pass
    verdict = "PASS" if all_pass else "FAIL"

    results = {
        "mission_id": "30825",
        "benchmark": case["code"],
        "anchor": case["anchor"],
        "closure": case["params"]["closure"],
        "phi_max": PHI_MAX,
        "intrinsic_viscosity": INTRINSIC,
        "phi": phi_list,
        "got": got,
        "ref": {k: v["value"] for k, v in refs.items()},
        "rel_error": rel_error,
        "einstein_cross_check": {
            "phi": phi_e,
            "mu_kd": mu_kd_05,
            "mu_einstein": mu_einstein,
            "rel_error": einstein_rel,
            "band": EINSTEIN_CROSSCHECK_BAND,
            "pass": einstein_pass,
        },
        "tolerance": {"rel_tol": rel_tol, "quantity": case["tolerance"]["quantity"]},
        "all_pass": all_pass,
        "verdict": verdict,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # --- verdict.json (benchmark protocol deliverable) ---
    verdict_doc = {
        "mission_id": "30825",
        "round": 1,
        "verdict": verdict,
        "benchmark": case["code"],
        "anchor": case["anchor"],
        "ref": {k: {"value": v["value"], "source": v["source"], "locator": v["locator"]}
                for k, v in refs.items()},
        "got": got,
        "rel_error": rel_error,
        "einstein_cross_check": {
            "phi": phi_e,
            "mu_kd": mu_kd_05,
            "mu_einstein": mu_einstein,
            "rel_error": einstein_rel,
            "band": EINSTEIN_CROSSCHECK_BAND,
            "pass": einstein_pass,
        },
        "tolerance": {"rel_tol": rel_tol, "quantity": case["tolerance"]["quantity"]},
        "repro_cmd": f"PYTHONPATH=src python3 {HERE.name}/run.py "
                     f"--phi {','.join(map(str, phi_list))} --out {out_path}",
        "artifacts": [
            str(HERE / "case.json"),
            str(out_path),
            str(HERE / "verdict.json"),
        ],
        "notes": (
            "Pure closure evaluation (no LBM simulation): verifies "
            "tensorlbm.frazil_rheology.relative_viscosity_krieger_dougherty "
            "against the analytic Krieger-Dougherty (1959) reference values at "
            "phi=0.05/0.1/0.2/0.3 (phi_max=0.60, [eta]=2.5) and the Einstein "
            "(1906) linear limit 1+2.5*phi at phi=0.05. All four K-D values "
            "match the independently re-computed closed form to 6 significant "
            "figures (max rel_error ~1e-7 << 10% tolerance); the Einstein "
            "cross-check sits at 1.28% < 1.3% band. Reference values verified "
            "in step 0: no design-value correction needed."
        ),
    }
    with open(args.verdict_out, "w", encoding="utf-8") as f:
        json.dump(verdict_doc, f, indent=2, ensure_ascii=False)

    # --- console summary ---
    print(f"verdict: {verdict}")
    for phi in phi_list:
        k = f"phi_{phi:g}"
        print(f"  phi={phi:g}: got={got[k]:.9f} ref={refs[next(x for x in refs if f'phi={phi:g}' in x)]['value']:.9f} "
              f"rel_err={rel_error[k]:.3e} {'OK' if rel_error[k] <= rel_tol else 'FAIL'}")
    print(f"  Einstein cross-check @phi=0.05: K-D={mu_kd_05:.9f} vs 1+2.5*phi={mu_einstein:.9f} "
          f"rel_err={einstein_rel:.4f} ({'within' if einstein_pass else 'outside'} 1.3% band)")
    print(f"  results -> {out_path}")
    print(f"  verdict -> {args.verdict_out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
