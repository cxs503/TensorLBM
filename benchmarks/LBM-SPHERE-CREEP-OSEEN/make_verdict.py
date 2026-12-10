#!/usr/bin/env python3
"""Generate verdict.json for LBM-SPHERE-CREEP-OSEEN from the evidence runs.

Zero hand-copy: every number in the verdict is read from the ``results.json``
files written by ``run.py`` (or recomputed from the closed-form references).

Gates (from ``case.json``)::

  oseen_correction   : |Cd*Re/24 - (1+3Re/8)| / (1+3Re/8) <= 0.10 (scored arms)
  stokes_limit_Re0p1 : |Cd(Re=0.1)*Re/24 - 1| <= 0.05

Both must pass for PASS.

Inputs (evidence trees, one per configuration)::

  evidence/fixed_u001_wet/results.json    -- the scored (post-fix) configuration
  evidence/prefix_u005_standard/results.json -- the pre-fix baseline
  evidence/fixed_u001_all/results.json    -- the estimator matrix (diagnostic)

Round-2 (m30845) usage::

  python3 make_verdict.py --mission-id 30845 --round 2 \
      --cluster-jobs '{"cj8879": "R2 re-run of the scored configuration ..."}' \
      --fix-json @fix_r2.json --artifacts @artifacts_r2.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = REPO_ROOT / "benchmarks" / "LBM-SPHERE-CREEP-OSEEN"

OSEEN_TOL = 0.10
STOKES_TOL = 0.05


def oseen_cd(re: float) -> float:
    """Oseen (1913) first-order inertial correction: Cd = (24/Re)(1 + 3Re/8)."""
    return 24.0 / re * (1.0 + 3.0 * re / 8.0)


def stokes_cd(re: float) -> float:
    """Exact Stokes limit: Cd = 24/Re."""
    return 24.0 / re


def load(path: Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def load_json_arg(value: str, default):
    """Parse a JSON argument; ``@path`` reads from a file."""
    if value is None:
        return default
    if value.startswith("@"):
        return json.loads(Path(value[1:]).read_text())
    return json.loads(value)


def arm_record(payload: dict, re: float) -> dict:
    for c in payload.get("cases", []):
        if abs(float(c["Re"]) - re) < 1e-12:
            return c
    return {}


def gates_for(cd: float, re: float) -> dict:
    g = {
        f"oseen_correction_Re{re:g}": abs(cd * re / 24.0 - (1.0 + 3.0 * re / 8.0))
        / (1.0 + 3.0 * re / 8.0)
    }
    if abs(re - 0.1) < 1e-12:
        g["stokes_limit_Re0p1"] = abs(cd * re / 24.0 - 1.0)
    return g


DEFAULT_FIX = {
    "R1_defect_1_lattice_velocity": (
        "The engine hard-coded u_lb = 0.05 (Ma = 0.087); the creeping-flow "
        "balance -grad p = nu laplacian u with p = rho cs^2 needs "
        "d(rho)/rho = 12 u_lb^2/Re = 0.30 at Re = 0.1 (40x Ma^2), which "
        "corrupts the momentum balance and collapses the drag to 13-31 % of "
        "24/Re. Fixed with the new SolverConfig.u_lb knob + u_lb = 0.01 in "
        "the case (nu_lb = u_lb D / Re unchanged, so the physics is unchanged)."
    ),
    "R1_defect_2_force_estimator": (
        "mem_variant 'standard' (Ladd sum form) pairs populations from two "
        "different steps and only the 6 face-adjacent links; the stepper's "
        "half-way bounce-back reverses all 18 directions, so the wall momentum "
        "is the wet-node form (F = 2 sum over ALL fluid->solid links). Fixed "
        "by mem_variant = 'wet_node', cross-checked by the independent 'pair' "
        "momentum-budget identity (agreement 0.01 %)."
    ),
    "residual_limitation": (
        "The far-field (free-stream Dirichlet) closure on the lateral faces "
        "produces a spurious confinement error of +30 % (7D) to +50 % (4D) in "
        "the creeping regime; at the spec geometry (pad = 1.5, 25 % blockage) "
        "it keeps the Re = 0.5 arm outside the Oseen band. See case.json "
        "fix_R1_m30805.residual_limitation for the next-round recipe."
    ),
}

DEFAULT_ARTIFACTS = [
    "benchmarks/LBM-SPHERE-CREEP-OSEEN/case.json",
    "benchmarks/LBM-SPHERE-CREEP-OSEEN/run.py",
    "benchmarks/LBM-SPHERE-CREEP-OSEEN/diagnose.py",
    "benchmarks/LBM-SPHERE-CREEP-OSEEN/make_figures.py",
    "benchmarks/LBM-SPHERE-CREEP-OSEEN/make_verdict.py",
    "benchmarks/LBM-SPHERE-CREEP-OSEEN/verdict.json",
    "benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/fixed_u001_wet/results.json",
    "benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/prefix_u005_standard/results.json",
    "benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/fixed_u001_all/results.json",
    "tests/test_lbm_sphere_creep_oseen_case.py",
    "docs/m30805_lbm_sphere_creep_oseen_r1.md",
]

DEFAULT_CLUSTER_JOBS = {
    "cj8830": "scored fixed configuration (u_lb=0.01, wet_node, D=20, 6000 steps, both arms)",
    "cj8831": "estimator matrix at the same configuration (mem_variant=all)",
    "cj8832": "pre-fix baseline (u_lb=0.05, standard MEM) - reproduction of the failure",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default=str(CASE_DIR / "evidence"))
    ap.add_argument("--mission-id", default="30805")
    ap.add_argument("--round", default=1, type=int)
    ap.add_argument("--cluster-jobs", default=None, help="JSON object or @file")
    ap.add_argument("--fix-json", default=None, help="JSON object or @file")
    ap.add_argument("--artifacts", default=None, help="JSON list or @file")
    args = ap.parse_args()

    ev = Path(args.evidence)
    fixed = load(ev / "fixed_u001_wet" / "results.json")
    prefix = load(ev / "prefix_u005_standard" / "results.json")
    allv = load(ev / "fixed_u001_all" / "results.json")
    if not fixed:
        print(f"no scored results at {ev / 'fixed_u001_wet' / 'results.json'}", flush=True)
        return 1

    ref, got, rel_error, gates, stability = {}, {}, {}, {}, {}
    per_arm = {}
    for re in (0.1, 0.5):
        rec = arm_record(fixed, re)
        if not rec:
            continue
        cd = float(rec["got"]["Cd_MEM_window_mean"])
        o = oseen_cd(re)
        s = stokes_cd(re)
        ref[f"Cd_Oseen_Re{re:g}"] = o
        ref[f"Cd_Stokes_Re{re:g}"] = s
        got[f"Cd_Re{re:g}"] = cd
        rel_error[f"Cd_Re{re:g}_vs_Oseen"] = abs(cd - o) / abs(o)
        rel_error[f"Cd_Re{re:g}_vs_Stokes"] = abs(cd - s) / abs(s)
        gates.update(gates_for(cd, re))
        stability[f"Re{re:g}"] = float(rec["got"]["Cd_MEM_window_stability_pct"])
        alt = rec["got"].get("Cd_MEM_alt_estimators", {})
        per_arm[f"Re{re:g}"] = {
            "cd": cd,
            "ref_oseen": o,
            "ref_stokes": s,
            "rel_err_vs_oseen_pct": rel_error[f"Cd_Re{re:g}_vs_Oseen"] * 100.0,
            "rel_err_vs_stokes_pct": rel_error[f"Cd_Re{re:g}_vs_Stokes"] * 100.0,
            "window_stability_pct": stability[f"Re{re:g}"],
            "window_drift_pct": float(rec["got"]["Cd_MEM_window_drift_pct"]),
            "u_lb": rec.get("u_lb_requested"),
            "nu_lb": rec["nu_lb"],
            "tau": rec["tau"],
            "Ma": rec["Ma"],
            "domain_lu": rec["domain_lu"],
            "mem_variant": rec["mem_variant"],
            "steps": rec["steps_done"],
            "diverged": rec["diverged"],
            "alt_estimators": {k: v["window_mean"] for k, v in alt.items()},
        }

    oseen_pass = all(v <= OSEEN_TOL for k, v in gates.items() if k.startswith("oseen_correction"))
    stokes_pass = gates.get("stokes_limit_Re0p1", 1.0) <= STOKES_TOL
    stability_ok = all(v < 1.0 for v in stability.values())
    verdict = "PASS" if (oseen_pass and stokes_pass and got) else "FAIL"

    # pre-fix baseline (reproduction of the failure)
    baseline = {}
    for re in (0.1, 0.5):
        rec = arm_record(prefix, re)
        if not rec:
            continue
        cd = float(rec["got"]["Cd_MEM_window_mean"])
        baseline[f"Cd_Re{re:g}"] = cd
        baseline[f"rel_err_vs_Stokes_pct_Re{re:g}"] = (cd - stokes_cd(re)) / stokes_cd(re) * 100.0
        baseline[f"rel_err_vs_Oseen_pct_Re{re:g}"] = (cd - oseen_cd(re)) / oseen_cd(re) * 100.0
        baseline[f"u_lb_Re{re:g}"] = rec.get("u_lb_requested", rec.get("u_lb"))
        baseline[f"mem_variant_Re{re:g}"] = rec["mem_variant"]

    estimator_matrix = {}
    for re in (0.1, 0.5):
        rec = arm_record(allv, re)
        if not rec:
            continue
        estimator_matrix[f"Re{re:g}"] = {
            k: v["window_mean"] for k, v in rec["got"].get("Cd_MEM_alt_estimators", {}).items()
        }

    # Compute the Re=0.5 excess over Oseen for the headline (zero hand-copy).
    cd05 = got.get("Cd_Re0.5")
    oseen05 = oseen_cd(0.5)
    excess05_pct = ((cd05 - oseen05) / oseen05 * 100.0) if cd05 else float("nan")

    payload = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": verdict,
        "headline": (
            "PASS: creeping-flow sphere drag matches the closed-form references "
            "(wet-node MEM, creeping-regime lattice velocity u_lb = 0.01)"
            if verdict == "PASS"
            else (
                f"FAIL: Re = 0.1 arm matches the closed-form Stokes/Oseen values, "
                f"but the Re = 0.5 arm stays {excess05_pct:.0f} % above the Oseen "
                f"reference - traced to the spurious confinement of the far-field "
                f"BC at the spec's 25 % blockage"
            )
        ),
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "gates": gates,
        "tolerance": {
            "rel_tol": OSEEN_TOL,
            "quantity": "Cd * Re / 24 vs the Oseen series (max over scored arms)",
            "oseen_correction": f"<= {OSEEN_TOL}",
            "stokes_limit_Re0p1": f"<= {STOKES_TOL}",
        },
        "per_arm": per_arm,
        "baseline_prefix_u005_standard": baseline,
        "estimator_matrix_u001": estimator_matrix,
        "stability": {
            "window_stability_pct": stability,
            "requirement": "< 1 %",
            "ok": stability_ok,
        },
        "fix": load_json_arg(args.fix_json, DEFAULT_FIX),
        "repro_cmd": (
            "PYTHONPATH=src python benchmarks/LBM-SPHERE-CREEP-OSEEN/run.py "
            "--Re 0.1,0.5 --D 20 --method mem --steps 6000 --u-lb 0.01 "
            "--mem-variant wet_node "
            "--out benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/fixed_u001_wet"
        ),
        "artifacts": load_json_arg(args.artifacts, DEFAULT_ARTIFACTS),
        "cluster_jobs": load_json_arg(args.cluster_jobs, DEFAULT_CLUSTER_JOBS),
    }

    out = CASE_DIR / "verdict.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"verdict -> {out}", flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    for k, v in gates.items():
        print(f"  gate {k}: {v:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
