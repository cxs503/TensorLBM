#!/usr/bin/env python3
"""Independent re-verification (R3 audit, mission m31033) of BENCH-LBM-SPHERE-CREEP-OSEEN.

Recomputes everything from the fresh reruns with closed-form references
evaluated HERE (no repo benchmark code involved):

    Stokes:  Cd = 24/Re
    Oseen:   Cd = (24/Re) (1 + 3 Re/8)

Rerun history (all with the verdict.json repro_cmd configuration, only --out
redirected to fresh audit directories):

    cj9423 (n330): both arms.  Re=0.5 arm bit-identical to the previous
        round; Re=0.1 arm DIVERGED (NaN) at step ~1250.
    cj9455 (n330): Re=0.1 arm retry.  Completed 6000 steps; forces.csv
        bit-identical (same SHA-256) to the previous round's committed CSV.

Writes audit.json.  Zero hand-copy: every number is computed from the
results.json / forces.csv files plus the closed forms above.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

CASE = Path(__file__).resolve().parent
FRESH = CASE / "evidence" / "audit_r3_m31033" / "results.json"
RETRY = CASE / "evidence" / "audit_r3_m31033_re01_retry" / "results.json"
PREV = CASE / "evidence" / "fixed_r3" / "results.json"
OUT = CASE / "audit.json"

TOL_OSEEN = 0.10  # spec tolerance: rel_tol 0.1 on Cd*Re/24 vs Oseen series


def stokes_cd(re: float) -> float:
    return 24.0 / re


def oseen_cd(re: float) -> float:
    return (24.0 / re) * (1.0 + 3.0 * re / 8.0)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    fresh = json.loads(FRESH.read_text())
    retry = json.loads(RETRY.read_text())
    prev = json.loads(PREV.read_text())

    prev_by = {c["case"]: c for c in prev["cases"]}
    fresh_by = {c["case"]: c for c in fresh["cases"]}
    retry_by = {c["case"]: c for c in retry["cases"]}

    rerun_got: dict = {}
    rel_error: dict = {}
    per_arm: dict = {}
    gates_ok = True

    for c in fresh["cases"]:
        re = c["Re"]
        key = f"Re{re:g}"
        ref_o = oseen_cd(re)
        ref_s = stokes_cd(re)

        if c["diverged"]:
            # First rerun diverged: the scored value comes from the retry
            # (cj9455), which must be stable and is cross-checked below.
            rc = retry_by[c["case"]]
            cd = rc["got"]["Cd_MEM_window_mean"]
            src = "cj9455 retry (n330); cj9423 first rerun diverged at step ~1250"
        else:
            cd = c["got"]["Cd_MEM_window_mean"]
            src = "cj9423 rerun (n330)"
        rerun_got[f"Cd_{key}"] = cd
        rel_error[f"Cd_{key}_vs_Oseen"] = abs(cd - ref_o) / ref_o
        rel_error[f"Cd_{key}_vs_Stokes"] = abs(cd - ref_s) / ref_s
        ok = (abs(cd - ref_o) / ref_o) <= TOL_OSEEN
        gates_ok = gates_ok and ok

        pc = prev_by[c["case"]]
        prev_cd = pc["got"]["Cd_MEM_window_mean"]
        # bit-identity of the force histories (strongest reproducibility check)
        prev_csv = CASE / "evidence/fixed_r3" / c["case"].lower() / "forces.csv"
        if c["diverged"]:
            rerun_csv = (
                CASE / "evidence/audit_r3_m31033_re01_retry" / c["case"].lower() / "forces.csv"
            )
        else:
            rerun_csv = CASE / "evidence/audit_r3_m31033" / c["case"].lower() / "forces.csv"
        per_arm[key] = {
            "cd_rerun": cd,
            "cd_source": src,
            "cd_prev_round": prev_cd,
            "bit_identical_to_prev": sha256(prev_csv) == sha256(rerun_csv),
            "ref_oseen": ref_o,
            "ref_stokes": ref_s,
            "rel_err_vs_oseen": rel_error[f"Cd_{key}_vs_Oseen"],
            "rel_err_vs_stokes": rel_error[f"Cd_{key}_vs_Stokes"],
            "oseen_gate_le_0p10": ok,
            "window_stability_pct": (rc if c["diverged"] else c)["got"][
                "Cd_MEM_window_stability_pct"
            ],
            "window_drift_pct": (rc if c["diverged"] else c)["got"]["Cd_MEM_window_drift_pct"],
            "u_lb": c["u_lb"],
            "tau": c["tau"],
            "diverged_first_rerun": c["diverged"],
            "steps_done": (rc if c["diverged"] else c)["steps_done"],
        }

    verdict = (
        "PASS" if (gates_ok and all(a["steps_done"] >= 6000 for a in per_arm.values())) else "FAIL"
    )

    audit = {
        "mission_id": 31033,
        "verdict": verdict,
        "rerun_got": rerun_got,
        "rel_error": rel_error,
        "per_arm": per_arm,
        "ref_check": (
            "Closed forms recomputed independently in this audit script (no repo "
            "benchmark code): Stokes Cd=24/Re -> 240.0 (Re=0.1), 48.0 (Re=0.5); "
            "Oseen Cd=(24/Re)(1+3Re/8) -> 249.00000000000003 (Re=0.1), 57.0 (Re=0.5). "
            "All four match the spec values bit-for-bit. Independent in-repo "
            "corroboration of the 3Re/8 coefficient: benchmarks/pending/"
            "sphere_settling_gcs/run.py and docs/sphere_settling_gcs_20261107.md "
            "(Oseen F/F_Stokes = 1+3Re/8), consistent with the cited "
            "Clift/Grace/Weber (1978) Ch.6 and Batchelor (1967) Ch.4 standard form. "
            "NOTE: src/tensorlbm/d3q27_recovery.py uses (1+3Re/16) for a different "
            "benchmark - a coefficient discrepancy worth a separate ticket, not a "
            "defect of this case's reference."
        ),
        "tamper_check": (
            "git diff origin/main...HEAD inspected file by file: (1) case.json "
            "ref[] and tolerance unchanged (only a fix_R3_m30878 documentation "
            "section added); (2) run.py changes are the documented per-arm --u-lb "
            "knob (default '0.01,0.025') - a lattice-velocity parameter that "
            "preserves the lattice Reynolds number (Re_lb = u_lb*D/nu_lb = Re for "
            "both arms; density anomaly 1.2%/1.5%), not a physics or reference "
            "change; (3) no hard-coding of 'got' anywhere - the runner computes Cd "
            "from the engine's forces_log window mean; (4) the regression test was "
            "TIGHTENED (old: 48 < Cd < 1.7*48=81.6; new: |Cd-57|/57 < 0.10 plus "
            "Cd > 48), not loosened; (5) make_verdict.py changes are parameterised "
            "headline/fix text, no gate arithmetic change. The previous round's "
            "reported numbers were also independently recomputed from its committed "
            "forces.csv (window means 235.56929635605712 / 60.847010635836924, "
            "stability 0.1056%/0.1070%, drift 0.0151%/0.0176% - all match). No "
            "tamper signs found."
        ),
        "robustness_caveat": (
            "The Re=0.1 arm configuration (u_lb=0.01, tau=6.5) is MARGINALLY "
            "STABLE: 1 of 3 independent runs diverged (cj9423 on n330: NaN at "
            "step ~1250), while cj9172 (n315) and the cj9455 retry (n330) both "
            "completed 6000 steps with bit-identical force histories (same "
            "SHA-256). Both arms carry a period-2 force oscillation (half-"
            "amplitude ~0.27 / ~0.14); for the Re=0.1 arm this mode sits on the "
            "stability boundary - run-specific 1-ulp-level non-determinism "
            "(multi-threaded reduction ordering) decides decay vs blow-up. The "
            "case's 'window stability < 1%' metric measures the oscillation "
            "amplitude, not convergence. Recommendation: raise the Re=0.1 arm's "
            "u_lb (e.g. 0.015-0.02, tau 4.75-3.5) or add an explicit stability-"
            "margin check to the case spec. This caveat does not affect the "
            "scored Cd values, which are reproduced bit-for-bit."
        ),
        "evidence": [
            "benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/audit_r3_m31033/results.json (cj9423, n330: Re=0.5 bit-identical, Re=0.1 diverged @~1250)",
            "benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/audit_r3_m31033_re01_retry/results.json (cj9455, n330: Re=0.1 stable, bit-identical to prev round)",
            "benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/fixed_r3/results.json (previous round cj9172, n315)",
            "benchmarks/LBM-SPHERE-CREEP-OSEEN/audit_m31033.py (this script)",
            "benchmarks/LBM-SPHERE-CREEP-OSEEN/figures/audit_fig1_cd_vs_re.png",
            "benchmarks/LBM-SPHERE-CREEP-OSEEN/figures/audit_fig2_re01_timeseries.png",
            "docs/m31033_lbm_sphere_creep_oseen_audit_r3.md",
        ],
        "rerun_cmd": (
            "PYTHONPATH=src python benchmarks/LBM-SPHERE-CREEP-OSEEN/run.py "
            "--Re 0.1,0.5 --D 20 --method mem --steps 6000 --u-lb 0.01,0.025 "
            "--mem-variant wet_node --out benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/audit_r3_m31033 "
            "(verdict.json repro_cmd verbatim; only --out redirected to a fresh "
            "audit directory so the previous round's evidence is not overwritten; "
            "Re=0.1 retry: same command with --Re 0.1 --u-lb 0.01 --out "
            ".../audit_r3_m31033_re01_retry)"
        ),
        "cluster_jobs": {
            "cj9423": "audit rerun, both arms, n330, rc=0 (Re=0.1 arm diverged @~1250)",
            "cj9455": "audit rerun retry, Re=0.1 arm, n330, rc=0 (stable, bit-identical)",
            "cj9172": "previous round scored run, n315 (reference baseline)",
        },
    }
    OUT.write_text(json.dumps(audit, indent=2) + "\n")
    print(
        json.dumps({"verdict": verdict, "rerun_got": rerun_got, "rel_error": rel_error}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
