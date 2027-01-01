"""Unit test + mutation audit for the three-column ledger denominator audit.

Covers ``ledger_denominator_audit`` in ``benchmarks/suboff_fast_cpu_node.py``:
the independent re-derivation that closes the blind spot where a
systematically-wrong ``cpu_util`` (a formula / accounting bug that keeps the
value inside [0, 1]) still satisfies the internal contract checked by
``ledger_violations`` and is passed silently.

The test is organised as a fixed case set (input -> expected flags).  The
mutation audit re-implements the function with one semantic change at a time
and asserts that the case set distinguishes every mutation from the correct
behaviour (i.e. each mutation is killed), so the test cannot be a tautology.

No solver is run and no remote compute is used: the audit function is pure.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HARNESS = REPO / "benchmarks" / "suboff_fast_cpu_node.py"


def _load_harness():
    spec = importlib.util.spec_from_file_location("sfcn_denom_audit", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


harness = _load_harness()
audit = harness.ledger_denominator_audit


# --------------------------------------------------------------------------- #
# fixed case set: (name, kwargs, expected_flags)
# --------------------------------------------------------------------------- #
def _case(name, **kw):
    return (name, kw)


# A correct record: cpu_util = 100 / (50 * 16) = 0.125, components sum to 100.
CORRECT = dict(
    cpu_user_s=60.0,
    cpu_sys_s=40.0,
    cpu_total_s=100.0,
    wall_external_s=50.0,
    n_cpus_allowed=16,
    cpu_util=0.125,
)
# A record whose cpu_util is systematically wrong (stored 0.25, true 0.125):
# still inside [0, 1] and closed, so ledger_violations passes it (the blind spot).
BAD_CPU_UTIL = dict(CORRECT, cpu_util=0.25)
# A record whose cpu_total disagrees with the separately-stored components.
BAD_COMPONENT = dict(CORRECT, cpu_user_s=80.0, cpu_sys_s=40.0)  # 120 != 100
# Both errors at once.
BAD_BOTH = dict(CORRECT, cpu_user_s=80.0, cpu_sys_s=40.0, cpu_util=0.25)
# Degenerate inputs: non-positive wall / core count are left to ledger_violations.
DEGENERATE_WALL = dict(CORRECT, wall_external_s=0.0)
DEGENERATE_CORES = dict(CORRECT, n_cpus_allowed=0)
# A value just inside the default tolerance (2e-3): rounding-scale noise, no flag.
WITHIN_TOL = dict(CORRECT, cpu_util=0.125 + 1e-3)
# A value just outside the default tolerance: a real error, flagged.
OUTSIDE_TOL = dict(CORRECT, cpu_util=0.125 + 5e-3)

CASES = [
    _case("correct", **CORRECT),
    _case("bad_cpu_util", **BAD_CPU_UTIL),
    _case("bad_component", **BAD_COMPONENT),
    _case("bad_both", **BAD_BOTH),
    _case("degenerate_wall", **DEGENERATE_WALL),
    _case("degenerate_cores", **DEGENERATE_CORES),
    _case("within_tol", **WITHIN_TOL),
    _case("outside_tol", **OUTSIDE_TOL),
]

EXPECTED = {
    "correct": [],
    "bad_cpu_util": ["CPU_UTIL_DENOMINATOR_MISMATCH"],
    "bad_component": ["CPU_TOTAL_COMPONENT_MISMATCH"],
    "bad_both": ["CPU_TOTAL_COMPONENT_MISMATCH", "CPU_UTIL_DENOMINATOR_MISMATCH"],
    "degenerate_wall": [],
    "degenerate_cores": [],
    "within_tol": [],
    "outside_tol": ["CPU_UTIL_DENOMINATOR_MISMATCH"],
}


def _run(fn, kw):
    return fn(
        cpu_user_s=kw["cpu_user_s"],
        cpu_sys_s=kw["cpu_sys_s"],
        cpu_total_s=kw["cpu_total_s"],
        wall_external_s=kw["wall_external_s"],
        n_cpus_allowed=kw["n_cpus_allowed"],
        cpu_util=kw["cpu_util"],
    )


@pytest.mark.parametrize("name,kw", CASES, ids=[c[0] for c in CASES])
def test_case_set(name, kw):
    assert _run(audit, kw) == EXPECTED[name], (name, _run(audit, kw))


def test_blindspot_record_is_now_flagged():
    """The exact record from the blind-spot demo (stored 0.25 vs true 0.125) is caught."""
    flags = _run(audit, BAD_CPU_UTIL)
    assert "CPU_UTIL_DENOMINATOR_MISMATCH" in flags
    # and the old gate alone would have passed it (the blind spot):
    old_gate = harness.ledger_violations(
        utilization=0.8,
        effective_efficiency=0.25,
        waste=round(1.0 - 0.25, 4),
        sres_wall_s=45.0,
        sres_setup_s=5.0,
    )
    assert old_gate == []


# --------------------------------------------------------------------------- #
# mutation audit: each semantic mutation must be killed by the case set
# --------------------------------------------------------------------------- #
def _mut_tol_zero(**kw):
    # M1: tolerance collapsed to 0 -> rounding-scale noise becomes a false positive.
    return _audit_body(kw, tol=0.0)


def _mut_flipped_comparison(**kw):
    # M2: comparison direction flipped (flag when |diff| < tol).
    return _audit_body(kw, tol=2e-3, flipped=True)


def _mut_missing_core_factor(**kw):
    # M3: re-derivation drops the * n_cpus_allowed factor.
    return _audit_body(kw, tol=2e-3, drop_core_factor=True)


def _mut_no_component_check(**kw):
    # M4: the component-sum check is removed.
    return _audit_body(kw, tol=2e-3, skip_component=True)


def _mut_no_denominator_check(**kw):
    # M5: the denominator re-derivation check is removed.
    return _audit_body(kw, tol=2e-3, skip_denominator=True)


def _audit_body(kw, tol=2e-3, flipped=False, drop_core_factor=False, skip_component=False, skip_denominator=False):
    wall = kw["wall_external_s"]
    cores = kw["n_cpus_allowed"]
    if not (wall > 0.0) or not (cores > 0):
        return []
    out = []
    if not skip_component and abs((kw["cpu_user_s"] + kw["cpu_sys_s"]) - kw["cpu_total_s"]) > tol:
        out.append("CPU_TOTAL_COMPONENT_MISMATCH")
    if not skip_denominator:
        denom = wall * (1 if drop_core_factor else cores)
        cpu_util_re = kw["cpu_total_s"] / denom
        bad = (abs(cpu_util_re - kw["cpu_util"]) < tol) if flipped else (abs(cpu_util_re - kw["cpu_util"]) > tol)
        if bad:
            out.append("CPU_UTIL_DENOMINATOR_MISMATCH")
    return out


MUTATIONS = {
    "M1_tol_zero": _mut_tol_zero,
    "M2_flipped_comparison": _mut_flipped_comparison,
    "M3_missing_core_factor": _mut_missing_core_factor,
    "M4_no_component_check": _mut_no_component_check,
    "M5_no_denominator_check": _mut_no_denominator_check,
}


def test_mutation_audit_kills_every_mutation():
    """Every semantic mutation must be distinguishable from the correct function
    by at least one case in the fixed case set (i.e. killed)."""
    survivors = []
    for name, mut in MUTATIONS.items():
        killed = False
        for case_name, kw in CASES:
            if _run(mut, kw) != EXPECTED[case_name]:
                killed = True
                break
        if not killed:
            survivors.append(name)
    assert not survivors, "mutations not killed by the case set: %s" % survivors


def test_mutation_audit_count():
    assert len(MUTATIONS) >= 3
