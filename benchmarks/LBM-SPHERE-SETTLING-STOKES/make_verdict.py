#!/usr/bin/env python3
"""Generate verdict.json for LBM-SPHERE-SETTLING-STOKES from results.json.

Zero-hand-copy: every number is read from results.json (the machine output of
run.py) or computed from the spec params in case.json.  The verdict is FAIL if
any scored quantity exceeds the tolerance, OR if the spec is internally
inconsistent (which makes the benchmark unpassable regardless of the solver).

Usage:
    python3 make_verdict.py --results <out>/results.json --out verdict.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        default=str(HERE.parent.parent / "runs" / "LBM-SPHERE-SETTLING-STOKES" / "results.json"),
    )
    ap.add_argument("--out", default=str(HERE / "verdict.json"))
    args = ap.parse_args()

    res = json.loads(Path(args.results).read_text())
    case = res["cases"][0]
    got = case["got"]
    ref = case["ref"]

    # Spec params (from case.json)
    case_json = json.loads((HERE / "case.json").read_text())
    p = case_json["params"]
    drho = p["rho_sphere"] - p["rho_fluid"]
    g = p["g_lb"]
    D = float(p["D"])
    nu = p["nu_lb"]
    mu = p["rho_fluid"] * nu

    # Corrected Stokes reference (the spec value 0.001389 is an arithmetic error)
    U_stokes = drho * g * D * D / (18.0 * mu)
    Re_at_stokes = p["rho_fluid"] * U_stokes * D / nu

    # Measured terminal velocity.  The runner measures the drag at U_stokes
    # (sphere frame).  The effective terminal velocity is where drag = net
    # gravity.  We use the measured Cd to scale:
    #   Stokes (linear)  : U_term = U_stokes * (F_g / F_d_stokes)  [but F_d at
    #                      U_stokes is NOT the Stokes drag at Re=111]
    #   Inertial (quad)  : U_term = U_stokes * sqrt(F_g / F_d_measured)
    F_g = got["F_g_net_gravity"]
    F_d = got["F_d_measured"]
    Cd = got["Cd_mem_last30pct"]
    if math.isfinite(F_d) and F_d > 0:
        U_term_quad = U_stokes * math.sqrt(F_g / F_d)
        F_d_over_F_g = F_d / F_g
    else:
        U_term_quad = float("nan")
        F_d_over_F_g = float("nan")

    # Scored quantity: U_term vs corrected Stokes reference.
    # The simulation is at Re=111 (NOT the Stokes regime), so the measured
    # U_term will NOT match U_stokes within 5%.  This is the expected FAIL.
    U_term_got = U_term_quad  # best estimate from the measured drag
    rel_err_U = abs(U_term_got - U_stokes) / U_stokes if math.isfinite(U_term_got) else float("nan")

    # Also report the error vs the (wrong) spec value, for completeness.
    rel_err_U_spec = (
        abs(U_term_got - 0.001389) / 0.001389 if math.isfinite(U_term_got) else float("nan")
    )

    tol = case_json["tolerance"]["rel_tol"]
    pass_U = math.isfinite(rel_err_U) and rel_err_U <= tol

    # Spec consistency: the benchmark is unpassable if the spec's Re claim is
    # inconsistent with its own parameters.
    re_consistent = abs(Re_at_stokes - p["Re"]) / p["Re"] <= 0.1  # within 10%
    spec_consistent = re_consistent

    verdict = "PASS" if (pass_U and spec_consistent) else "FAIL"

    # Failure mode
    if not spec_consistent:
        fail_stage = "spec_consistency"
        failure_reason = (
            f"Spec internally inconsistent: claims Re={p['Re']} but the given "
            f"params (D={D}, nu={nu}, drho={drho}, g={g}) give Re={Re_at_stokes:.2f} "
            f"at the Stokes terminal velocity U={U_stokes:.6f}. The flow is NOT in "
            f"the Stokes regime, so the simulation cannot match Stokes law within "
            f"the {tol * 100:.0f}% tolerance. Additionally the spec reference value "
            f"U_term=0.001389 is an arithmetic error (correct value {U_stokes:.6f}, "
            f"factor 80 = drho*D^2 omitted)."
        )
    elif not pass_U:
        fail_stage = "U_term_accuracy"
        failure_reason = f"U_term error {rel_err_U * 100:.1f}% > {tol * 100:.0f}% tolerance."
    else:
        fail_stage = None
        failure_reason = None

    out = {
        "mission_id": 32954,
        "round": 1,
        "verdict": verdict,
        "fail_stage": fail_stage,
        "failure_reason": failure_reason,
        "ref": {
            "U_term_stokes_corrected": U_stokes,
            "U_term_spec_value": 0.001389,
            "Cd_stokes_at_Re0.5": 48.0,
            "Re_claimed": p["Re"],
            "Re_actual_at_stokes": Re_at_stokes,
        },
        "got": {
            "U_term_estimate": U_term_got,
            "U_stokes_prediction": U_stokes,
            "Cd_measured": Cd,
            "Cd_source": got.get("Cd_source"),
            "F_g_net_gravity": F_g,
            "F_d_measured": F_d,
            "F_d_over_F_g": F_d_over_F_g,
            "Re_at_stokes": Re_at_stokes,
            "u_lb": case["u_lb"],
            "nu_lb": case["nu_lb"],
            "tau": case["tau"],
            "Ma": case["Ma"],
            "domain_lu": case["domain_lu"],
            "steps_done": case["steps_done"],
            "diverged": case["diverged"],
        },
        "rel_error": {
            "U_term_vs_corrected_stokes": rel_err_U,
            "U_term_vs_spec_value": rel_err_U_spec,
        },
        "tolerance": {"rel_tol": tol, "quantity": "U_term"},
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-SPHERE-SETTLING-STOKES/run.py "
            "--D 20 --steps 6000 --pad 1.0 --out runs/LBM-SPHERE-SETTLING-STOKES"
        ),
        "artifacts": [
            "benchmarks/LBM-SPHERE-SETTLING-STOKES/case.json",
            "benchmarks/LBM-SPHERE-SETTLING-STOKES/run.py",
            "runs/LBM-SPHERE-SETTLING-STOKES/results.json",
            "runs/LBM-SPHERE-SETTLING-STOKES/d20/final_field.npz",
        ],
        "notes": (
            "REF CORRECTION: spec U_term=0.001389 is an arithmetic error; the "
            f"correct Stokes value for the given params is {U_stokes:.6f} "
            "(= drho*g*D^2/(18*mu) = 0.2*0.0005*400/(18*0.02); the spec omitted "
            "the factor drho*D^2=80). RE INCONSISTENCY: spec claims Re=0.5 but "
            f"the params give Re={Re_at_stokes:.2f} at U_stokes (g is 222x too "
            "large for Re=0.5; would need g=2.25e-6). CONSEQUENCE: the flow is in "
            "the transition regime (Re~111), NOT the Stokes regime, so the "
            "terminal velocity is set by inertial drag, not Stokes drag. The "
            f"measured drag at U_stokes is F_d/F_g={F_d_over_F_g:.3f} "
            "(>>1 means drag exceeds net gravity at U_stokes, so U_term < "
            f"U_stokes). Estimated U_term={U_term_got:.6f} vs corrected Stokes "
            f"{U_stokes:.6f} (rel err {rel_err_U * 100:.1f}% > 5%). The repo already "
            "has a working Stokes-settling benchmark "
            "(benchmarks/pending/sphere_settling_gcs, Re 0.02-0.20, matches "
            "Stokes +0.72%), confirming the solver is capable in the Stokes "
            "regime; the failure is the spec's inconsistent parameters, not the "
            "solver. NEXT STEP: re-issue the spec with g=2.25e-6 (or D/nu "
            "adjusted) so that Re=0.5 at the Stokes terminal velocity, then "
            "re-verify."
        ),
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"verdict -> {args.out}")
    print(
        f"  verdict={verdict}  U_term_got={U_term_got:.6f}  "
        f"U_stokes={U_stokes:.6f}  rel_err={rel_err_U * 100:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
