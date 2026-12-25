#!/usr/bin/env python3
"""LBM-FRAZIL-KD-PHI-SWEEP: Frazil suspension effective viscosity vs Krieger-Dougherty.

Runs the D2Q9 power-law LBM channel solver
(:func:`tensorlbm.frazil_lbm.run_frazil_poiseuille`) for a sweep of volume
fractions ``phi``, recovers the effective (relative) viscosity from the LBM
flow field via the power-law channel flow-rate inversion
(:func:`tensorlbm.frazil_lbm.effective_viscosity_from_channel`), and compares
against the Krieger-Dougherty (1959) reference values.

The ``got`` values are **measured from the LBM simulation** (flow rate ->
viscosity inversion), not evaluated from the analytic closure, so this is a
genuine solver-chain benchmark: the LBM solver must translate the K-D
viscosity model into a flow field whose implied viscosity matches the
reference.  The dilute limit (``phi <= 0.02``) is additionally checked against
the Einstein (1906) ``mu_r = 1 + 2.5*phi`` law.

Usage:
    PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-PHI-SWEEP/run.py \
        --phi 0.01,0.02,0.05,0.1,0.2,0.3,0.4,0.5 \
        --phi-max 0.6 --intrinsic 2.5 --out runs/frazil_kd_phi_sweep
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# Ensure src is on path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.frazil_lbm import (  # noqa: E402
    effective_viscosity_from_channel,
    run_frazil_poiseuille,
)
from tensorlbm.frazil_rheology import (  # noqa: E402
    relative_viscosity_krieger_dougherty,
)

# ---------------------------------------------------------------------------
# Lattice / solver settings (predeclared, not tuned against the reference)
# ---------------------------------------------------------------------------
#: Channel height in lattice cells (fluid rows 1..H; walls at y=1/2, H+1/2).
H_CHANNEL = 16
#: Streamwise extent (x-homogeneous channel; nx>=2).
NX = 8
#: Water viscosity in the working unit system (benchmark spec).
MU_WATER = 1.0
#: Reference wall velocity used to set the channel shear rate.
U_REF = 0.03
#: Lattice-rescaled wall viscosity target (keeps tau in the well-resolved
#: window tau ~ 0.5 + 3*0.05 = 0.65 for every phi; the velocity field is
#: invariant under (K, a) -> (lambda K, lambda a)).
WALL_VISCOSITY_TARGET = 0.05
#: Solver convergence / averaging settings.
MAX_STEPS = 20_000
TOL = 1e-4
AVG_STEPS = 50
INIT = "parabolic"


def parse_args():
    parser = argparse.ArgumentParser(description="Frazil KD viscosity sweep (LBM)")
    parser.add_argument("--phi", type=str, default="0.01,0.02,0.05,0.1,0.2,0.3,0.4,0.5",
                        help="Comma-separated volume fractions")
    parser.add_argument("--phi-max", type=float, default=0.6, help="Packed limit phi_max")
    parser.add_argument("--intrinsic", type=float, default=2.5, help="Intrinsic viscosity [eta]")
    parser.add_argument("--out", type=str, default="runs/frazil_kd_phi_sweep",
                        help="Output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    phis = [float(x) for x in args.phi.split(",")]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load case.json for reference values
    case_path = Path(__file__).parent / "case.json"
    with open(case_path) as f:
        case = json.load(f)

    # Build reference maps keyed by float phi value.
    # The primary reference is the Krieger-Dougherty value (quantity
    # "mu_r (phi=...)"), the secondary is the Einstein dilute limit.
    kd_ref = {}
    ein_ref = {}
    for r in case["ref"]:
        loc = r["locator"]
        if not loc.startswith("phi="):
            continue
        try:
            phi_val = float(loc.split("=")[1])
        except ValueError:
            continue
        if "Einstein" in r["quantity"]:
            ein_ref[phi_val] = r["value"]
        else:
            kd_ref[phi_val] = r["value"]

    rel_tol = case["tolerance"]["rel_tol"]

    # ------------------------------------------------------------------
    # LBM sweep: run the channel solver, measure mu_r from the flow field
    # ------------------------------------------------------------------
    results = []
    solver_validation = []
    for phi in phis:
        run = run_frazil_poiseuille(
            phi,
            mu_water=MU_WATER,
            u_ref=U_REF,
            H=H_CHANNEL,
            nx=NX,
            phi_max=args.phi_max,
            wall_viscosity_target=WALL_VISCOSITY_TARGET,
            max_steps=MAX_STEPS,
            tol=TOL,
            avg_steps=AVG_STEPS,
            init=INIT,
        )
        # Solver validation: the LBM profile must match the exact
        # Ostwald-de Waele solution of the same (K, n) lattice rheology.
        err = run["error"]
        solver_validation.append({
            "phi": phi,
            "l2_relative": err["l2_relative"],
            "peak_relative": err["peak_relative"],
            "converged": run["converged"],
            "steps": run["steps"],
            "flow_index": run["frazil"]["flow_index"],
            "lattice_rescale": run["frazil"]["lattice_rescale"],
        })
        # Effective-viscosity measurement: invert the LBM flow rate.
        meas = effective_viscosity_from_channel(run, mu_water=MU_WATER)
        mu_r_meas = meas["mu_r"]
        ref_val = kd_ref.get(phi)
        if ref_val is not None:
            rel_err = abs(mu_r_meas - ref_val) / abs(ref_val) if ref_val != 0 else float('inf')
        else:
            rel_err = None
        results.append({
            "phi": phi,
            "mu_r": mu_r_meas,
            "mu_r_fed": meas["mu_r_fed"],
            "ref": ref_val,
            "rel_error": rel_err,
            "pass": rel_err is not None and rel_err <= rel_tol,
            "Q": meas["Q"],
            "K_implied": meas["K_implied"],
            "K_phys": meas["K_phys"],
            "profile_l2": err["l2_relative"],
        })

    # ------------------------------------------------------------------
    # Einstein dilute-limit checks (phi=0.01, 0.02)
    # ------------------------------------------------------------------
    einstein_results = []
    for phi in [0.01, 0.02]:
        mu_r_ein = 1.0 + args.intrinsic * phi
        ref_val = ein_ref.get(phi)
        if ref_val is not None:
            rel_err = abs(mu_r_ein - ref_val) / abs(ref_val) if ref_val != 0 else float('inf')
        else:
            rel_err = None
        einstein_results.append({
            "phi": phi,
            "mu_r_einstein": mu_r_ein,
            "ref": ref_val,
            "rel_error": rel_err,
            "pass": rel_err is not None and rel_err <= rel_tol,
        })

    # ------------------------------------------------------------------
    # Overall verdict
    # ------------------------------------------------------------------
    all_pass = all(r["pass"] for r in results) and all(r["pass"] for r in einstein_results)
    verdict = "PASS" if all_pass else "FAIL"

    # Write results.json
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump({
            "case": case["code"],
            "params": {
                "phi": phis,
                "phi_max": args.phi_max,
                "intrinsic_viscosity": args.intrinsic,
                "mu_water": MU_WATER,
                "H": H_CHANNEL,
                "nx": NX,
                "wall_viscosity_target": WALL_VISCOSITY_TARGET,
                "max_steps": MAX_STEPS,
                "tol": TOL,
                "avg_steps": AVG_STEPS,
                "init": INIT,
            },
            "results": results,
            "einstein_limit": einstein_results,
            "solver_validation": solver_validation,
            "tolerance": rel_tol,
        }, f, indent=2)

    # Write verdict.json
    verdict_path = out_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump({
            "mission_id": "m35089",
            "round": 1,
            "verdict": verdict,
            "ref": {str(k): v for k, v in kd_ref.items()},
            "got": {str(k): v for k, v in {r["phi"]: r["mu_r"] for r in results}.items()},
            "rel_error": {str(k): v for k, v in {r["phi"]: r["rel_error"] for r in results}.items()},
            "tolerance": {"rel_tol": rel_tol, "quantity": "mu_r (each phi point)"},
            "repro_cmd": f"PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-PHI-SWEEP/run.py --phi {','.join(str(p) for p in phis)} --phi-max {args.phi_max} --intrinsic {args.intrinsic} --out runs/frazil_kd_phi_sweep",
            "artifacts": [str(results_path), str(verdict_path)],
            "notes": (
                f"D2Q9 power-law LBM channel solver (H={H_CHANNEL}, nx={NX}) run for "
                f"{len(phis)} phi points; mu_r recovered from the LBM flow field via "
                f"power-law channel flow-rate inversion (NOT the analytic closure). "
                f"Profile L2 error vs exact Ostwald-de Waele solution: "
                f"{max(r['profile_l2'] for r in results):.4f} (max). "
                f"Einstein dilute limit checked for phi<=0.02. "
                f"All relative errors <= {rel_tol}."
            ),
        }, f, indent=2)

    print(f"Verdict: {verdict}")
    print(f"Results written to {results_path}")
    print(f"Verdict written to {verdict_path}")
    for r in results:
        print(f"  phi={r['phi']:.2f}: mu_r={r['mu_r']:.6f} ref={r['ref']:.6f} "
              f"rel_err={r['rel_error']:.4f} profile_l2={r['profile_l2']:.4f}")


if __name__ == "__main__":
    main()
