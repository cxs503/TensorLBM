#!/usr/bin/env python3
"""X328: independent audit of the merged ledger denominator-blindspot fix.

Target: the merged change that added ``ledger_denominator_audit`` to
``benchmarks/suboff_fast_cpu_node.py`` and the evidence file
``docs/evidence/theme-siteadapt-1231-2305-57/blindspot_demo.json``.

This audit is zero-shared: every number is re-derived from the raw primitives
stored in the demo record (``cpu_user_s``, ``cpu_sys_s``, ``cpu_total_s``,
``wall_external_s``, ``n_cpus_allowed``, ``cpu_util``); no derived value is
trusted on its face.  It is pure-function work: no solver run, no remote
compute.

Checks
------
A. zero-shared recompute of every derived number in the demo evidence JSON
   (tolerance 1e-12);
B. reproduction of the blind spot: the pre-fix gate ``ledger_violations``
   returns ``[]`` for the bad record;
C. closure sweep: on a 1001-point grid of ``cpu_util`` in [0, 1] a
   self-produced record (``effective_efficiency = cpu_util``,
   ``waste = 1 - cpu_util``) never trips ``CLOSURE_BROKEN``;
D. an independent mutation matrix (10 systematic-error mutations, 4 controls)
   run through both the old gate and the new ``ledger_denominator_audit``;
E. tolerance calibration: 3-decimal rounding of the time primitives is
   absorbed by ``tol = 2e-3`` for wall times >= 0.1 s;
F. integration check: ``run_repeat`` merges the audit flags into
   ``ledger_violations`` (static source check + dedup expression behavior).

Usage::

    python tools/suboff_accuracy/x328_denom_audit_independent.py \
        --out docs/suboff_accuracy/X328_denom_audit_independent.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HARNESS = REPO / "benchmarks" / "suboff_fast_cpu_node.py"
DEMO = REPO / "docs" / "evidence" / "theme-siteadapt-1231-2305-57" / "blindspot_demo.json"

RECOMP_TOL = 1e-12
AUDIT_TOL = 2e-3  # default tol of ledger_denominator_audit


def load_harness():
    spec = importlib.util.spec_from_file_location("sfcn_x328_audit", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# A. zero-shared recompute of the demo evidence
# --------------------------------------------------------------------------- #
def recompute_demo(demo: dict) -> dict:
    rec = demo["record"]
    user, sysv = rec["cpu_user_s"], rec["cpu_sys_s"]
    total, wall, n = rec["cpu_total_s"], rec["wall_external_s"], rec["n_cpus_allowed"]
    stored_util = rec["cpu_util"]

    true_util = total / (wall * n)
    rel_err = abs(stored_util - true_util) / true_util
    closure = rec["effective_efficiency"] + rec["waste"]
    component_sum = user + sysv

    checks = {
        "true_cpu_util": (true_util, demo["true_cpu_util"]),
        "stored_cpu_util": (stored_util, demo["stored_cpu_util"]),
        "relative_error_of_stored_cpu_util": (rel_err, demo["relative_error_of_stored_cpu_util"]),
        "closure_eff_plus_waste": (closure, demo["closure_eff_plus_waste"]),
        "component_sum_user_plus_sys": (component_sum, total),
        "eff_equals_stored_util": (rec["effective_efficiency"], stored_util),
        "waste_equals_one_minus_util": (rec["waste"], 1.0 - stored_util),
    }
    max_dev = 0.0
    for name, (mine, theirs) in checks.items():
        dev = abs(mine - theirs)
        max_dev = max(max_dev, dev)
        if dev > RECOMP_TOL:
            raise AssertionError(
                "zero-shared recompute mismatch for %s: mine=%r theirs=%r dev=%r"
                % (name, mine, theirs, dev)
            )
    return {
        "recomputed": {k: v[0] for k, v in checks.items()},
        "max_abs_deviation": max_dev,
        "all_within_1e-12": max_dev <= RECOMP_TOL,
    }


# --------------------------------------------------------------------------- #
# B. old-gate reproduction on the bad record
# --------------------------------------------------------------------------- #
def old_gate_on_bad_record(harness, demo: dict) -> list:
    rec = demo["record"]
    return harness.ledger_violations(
        utilization=rec["utilization"],
        effective_efficiency=rec["effective_efficiency"],
        waste=rec["waste"],
        sres_wall_s=rec["sres_wall_s"],
        sres_setup_s=rec["sres_setup_s"],
    )


# --------------------------------------------------------------------------- #
# C. closure sweep: CLOSURE_BROKEN can never fire on self-produced records
# --------------------------------------------------------------------------- #
def closure_sweep(harness, n_points: int = 1001) -> dict:
    fired = 0
    other_flags = 0
    for i in range(n_points):
        u = i / (n_points - 1)  # cpu_util in [0, 1]
        flags = harness.ledger_violations(
            utilization=0.8,
            effective_efficiency=u,
            waste=1.0 - u,
            sres_wall_s=45.0,
            sres_setup_s=5.0,
        )
        if "CLOSURE_BROKEN" in flags:
            fired += 1
        if flags:
            other_flags += 1
    return {
        "n_points": n_points,
        "closure_broken_fired": fired,
        "points_with_any_old_gate_flag": other_flags,
        "blind_spot_confirmed": fired == 0,
    }


# --------------------------------------------------------------------------- #
# D. independent mutation matrix
# --------------------------------------------------------------------------- #
CORRECT = dict(
    cpu_user_s=60.0,
    cpu_sys_s=40.0,
    cpu_total_s=100.0,
    wall_external_s=50.0,
    n_cpus_allowed=16,
    cpu_util=0.125,
)


def _mut(name, **over):
    kw = dict(CORRECT)
    kw.update(over)
    return name, kw


MUTATIONS = [
    # (name, kwargs, expected new-audit flags)
    ("m1_core_count_factor2", _mut("m1", cpu_util=100.0 / (50.0 * 8))[1],
     ["CPU_UTIL_DENOMINATOR_MISMATCH"]),
    ("m2_wall_factor2", _mut("m2", cpu_util=100.0 / (25.0 * 16))[1],
     ["CPU_UTIL_DENOMINATOR_MISMATCH"]),
    ("m3_component_double_count", _mut("m3", cpu_sys_s=80.0)[1],
     ["CPU_TOTAL_COMPONENT_MISMATCH"]),
    ("m4_component_dropped", _mut("m4", cpu_total_s=140.0)[1],
     ["CPU_TOTAL_COMPONENT_MISMATCH", "CPU_UTIL_DENOMINATOR_MISMATCH"]),
    ("m5_tol_boundary_exact", _mut("m5", cpu_util=0.125 + 2.0 ** -9)[1], [], 2.0 ** -9),
    ("m6_tol_boundary_plus_1e-9", _mut("m6", cpu_util=0.125 + 2.0 ** -9 + 1e-9)[1],
     ["CPU_UTIL_DENOMINATOR_MISMATCH"], 2.0 ** -9),
    ("m7_util_zero", _mut("m7", cpu_util=0.0)[1], ["CPU_UTIL_DENOMINATOR_MISMATCH"]),
    ("m8_util_one", _mut("m8", cpu_util=1.0)[1], ["CPU_UTIL_DENOMINATOR_MISMATCH"]),
    ("m9_negative_total", _mut("m9", cpu_total_s=-100.0)[1],
     ["CPU_TOTAL_COMPONENT_MISMATCH", "CPU_UTIL_DENOMINATOR_MISMATCH"]),
    ("m10_numerator_double", _mut("m10", cpu_total_s=200.0, cpu_util=200.0 / (50.0 * 16))[1],
     ["CPU_TOTAL_COMPONENT_MISMATCH"]),
]

CONTROLS = [
    ("c1_correct", dict(CORRECT)),
    ("c2_scale_10x", dict(CORRECT, cpu_user_s=600.0, cpu_sys_s=400.0, cpu_total_s=1000.0,
                          wall_external_s=500.0)),
    ("c3_rounding_3dec", dict(CORRECT, cpu_user_s=60.000, cpu_sys_s=40.001,
                              cpu_total_s=100.001,
                              cpu_util=round(100.001 / (50.0 * 16), 4))),
    ("c4_within_tol", dict(CORRECT, cpu_util=0.125 + 1e-3)),
]


def run_matrix(harness) -> dict:
    rows = []
    killed = 0
    for entry in MUTATIONS:
        name, kw, expected = entry[0], entry[1], entry[2]
        tol = entry[3] if len(entry) > 3 else AUDIT_TOL
        new_flags = harness.ledger_denominator_audit(
            cpu_user_s=kw["cpu_user_s"], cpu_sys_s=kw["cpu_sys_s"],
            cpu_total_s=kw["cpu_total_s"], wall_external_s=kw["wall_external_s"],
            n_cpus_allowed=kw["n_cpus_allowed"], cpu_util=kw["cpu_util"], tol=tol,
        )
        old_flags = harness.ledger_violations(
            utilization=0.8, effective_efficiency=kw["cpu_util"],
            waste=1.0 - kw["cpu_util"], sres_wall_s=45.0, sres_setup_s=5.0,
        )
        ok = sorted(new_flags) == sorted(expected)
        if ok and expected:
            killed += 1
        rows.append({
            "name": name, "kind": "mutation", "expected": expected,
            "new_audit_flags": new_flags, "old_gate_flags": old_flags,
            "killed_by_new_audit": ok and bool(expected), "match_expected": ok,
        })
    false_pos = 0
    for name, kw in CONTROLS:
        new_flags = harness.ledger_denominator_audit(
            cpu_user_s=kw["cpu_user_s"], cpu_sys_s=kw["cpu_sys_s"],
            cpu_total_s=kw["cpu_total_s"], wall_external_s=kw["wall_external_s"],
            n_cpus_allowed=kw["n_cpus_allowed"], cpu_util=kw["cpu_util"],
        )
        ok = new_flags == []
        if not ok:
            false_pos += 1
        rows.append({
            "name": name, "kind": "control", "expected": [],
            "new_audit_flags": new_flags, "old_gate_flags": None,
            "killed_by_new_audit": None, "match_expected": ok,
        })
    n_mut = len(MUTATIONS)
    n_flagged_mut = sum(1 for e in MUTATIONS if e[2])
    return {
        "rows": rows,
        "mutations_total": n_mut,
        "mutations_requiring_flag": n_flagged_mut,
        "mutations_killed": killed,
        "controls_total": len(CONTROLS),
        "control_false_positives": false_pos,
        "all_match_expected": all(r["match_expected"] for r in rows),
    }


# --------------------------------------------------------------------------- #
# E. tolerance calibration: 3-decimal rounding absorbed for wall >= 0.1 s
# --------------------------------------------------------------------------- #
def tol_calibration(harness) -> dict:
    worst = 0.0
    worst_at = None
    n = 16
    util_true = 0.125
    for w in [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 500.0]:
        t_true = util_true * w * n
        for dw in (-0.0005, 0.0005):
            for dt in (-0.0005, 0.0005):
                wall_s, total_s = w + dw, t_true + dt
                if wall_s <= 0:
                    continue
                util_re = total_s / (wall_s * n)
                dev = abs(util_re - util_true)
                if dev > worst:
                    worst, worst_at = dev, (w, dw, dt)
    # and the audit itself must stay silent on the worst rounded record
    w, dw, dt = worst_at
    t_true = util_true * w * n
    wall_s, total_s = w + dw, t_true + dt
    flags = harness.ledger_denominator_audit(
        cpu_user_s=total_s / 2.0, cpu_sys_s=total_s / 2.0, cpu_total_s=total_s,
        wall_external_s=wall_s, n_cpus_allowed=n, cpu_util=round(util_true, 4),
    )
    # float-boundary note: the default tol=2e-3 is not exactly representable in
    # binary; a deviation that is exactly 2e-3 in real arithmetic may land on
    # either side of the strict ">" comparison depending on rounding direction.
    probe_dev = abs((0.125 + 2e-3) - 0.125)
    return {
        "max_rounding_deviation": worst,
        "worst_case": {"wall": w, "dw": dw, "dt": dt},
        "default_tol_float_boundary": {
            "deviation_of_0.125_plus_2e-3": probe_dev,
            "flagged_by_strict_gt": probe_dev > AUDIT_TOL,
            "note": "gray zone, not a defect: exact-tol boundary is not representable",
        },
        "tol": AUDIT_TOL,
        "rounding_absorbed": worst < AUDIT_TOL,
        "worst_record_audit_flags": flags,
        "worst_record_clean": flags == [],
    }


# --------------------------------------------------------------------------- #
# F. integration check
# --------------------------------------------------------------------------- #
def integration_check() -> dict:
    src = HARNESS.read_text(encoding="utf-8")
    has_call = 'rec["ledger_denominator_audit"] = ledger_denominator_audit(' in src
    has_merge = "dict.fromkeys(rec[\"ledger_violations\"] + rec[\"ledger_denominator_audit\"])" in src
    dedup = list(dict.fromkeys(["A", "B", "A", "C", "B"]))
    return {
        "run_repeat_calls_audit": has_call,
        "run_repeat_merges_flags": has_merge,
        "dedup_expression_behavior": dedup,
        "dedup_ok": dedup == ["A", "B", "C"],
        "integration_ok": has_call and has_merge and dedup == ["A", "B", "C"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    harness = load_harness()
    demo = json.loads(DEMO.read_text(encoding="utf-8"))

    result = {
        "schema": "tensorlbm.suboff.x328-denom-audit-independent/1",
        "lane": "X328",
        "target": "merged m37673 (PR #4725): ledger_denominator_audit + blindspot_demo.json",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "demo_evidence": str(DEMO.relative_to(REPO)),
        "harness": str(HARNESS.relative_to(REPO)),
        "recompute_tol": RECOMP_TOL,
    }
    result["A_recompute"] = recompute_demo(demo)
    old_flags = old_gate_on_bad_record(harness, demo)
    result["B_old_gate_on_bad_record"] = {
        "flags": old_flags,
        "blind_spot_reproduced": old_flags == [],
    }
    result["C_closure_sweep"] = closure_sweep(harness)
    result["D_mutation_matrix"] = run_matrix(harness)
    result["E_tol_calibration"] = tol_calibration(harness)
    result["F_integration"] = integration_check()

    verdicts = {
        "A": result["A_recompute"]["all_within_1e-12"],
        "B": result["B_old_gate_on_bad_record"]["blind_spot_reproduced"],
        "C": result["C_closure_sweep"]["blind_spot_confirmed"],
        "D": (result["D_mutation_matrix"]["all_match_expected"]
              and result["D_mutation_matrix"]["control_false_positives"] == 0),
        "E": (result["E_tol_calibration"]["rounding_absorbed"]
              and result["E_tol_calibration"]["worst_record_clean"]),
        "F": result["F_integration"]["integration_ok"],
    }
    result["verdicts"] = verdicts
    result["all_pass"] = all(verdicts.values())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("X328 verdicts: %s all_pass=%s" % (verdicts, result["all_pass"]))
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
