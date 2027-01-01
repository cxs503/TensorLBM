"""X328: pytest for the independent audit of the merged ledger denominator fix.

Asserts the same six check groups as ``x328_denom_audit_independent.py``:
A zero-shared recompute of the demo evidence (1e-12), B old-gate blind-spot
reproduction, C closure sweep, D mutation matrix (10 mutations / 4 controls),
E tolerance calibration, F integration.  Pure functions only: no solver, no
remote compute.
"""

from __future__ import annotations

import json
from pathlib import Path

import sys
from pathlib import Path as _P

import pytest

sys.path.insert(0, str(_P(__file__).resolve().parent))
import x328_denom_audit_independent as x328

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def harness():
    return x328.load_harness()


@pytest.fixture(scope="module")
def demo():
    return json.loads(x328.DEMO.read_text(encoding="utf-8"))


def test_A_recompute_demo_within_1e_12(demo):
    out = x328.recompute_demo(demo)
    assert out["all_within_1e-12"]
    assert out["max_abs_deviation"] <= 1e-12
    # the blind-spot record itself: stored util is exactly 2x the true value
    assert out["recomputed"]["true_cpu_util"] == pytest.approx(0.125, abs=1e-12)
    assert out["recomputed"]["stored_cpu_util"] == pytest.approx(0.25, abs=1e-12)
    assert out["recomputed"]["relative_error_of_stored_cpu_util"] == pytest.approx(1.0, abs=1e-12)


def test_B_old_gate_passes_bad_record(harness, demo):
    flags = x328.old_gate_on_bad_record(harness, demo)
    assert flags == []


def test_C_closure_sweep_never_fires(harness):
    out = x328.closure_sweep(harness)
    assert out["n_points"] == 1001
    assert out["closure_broken_fired"] == 0
    assert out["blind_spot_confirmed"]


def test_D_mutation_matrix(harness):
    out = x328.run_matrix(harness)
    assert out["mutations_total"] == 10
    assert out["controls_total"] == 4
    assert out["all_match_expected"]
    assert out["control_false_positives"] == 0
    # every mutation that requires a flag is killed by the new audit
    assert out["mutations_killed"] == out["mutations_requiring_flag"]
    # and the old gate is blind to all of them (the point of the fix)
    for row in out["rows"]:
        if row["kind"] == "mutation":
            assert row["old_gate_flags"] == []


def test_E_tol_calibration(harness):
    out = x328.tol_calibration(harness)
    assert out["rounding_absorbed"]
    assert out["worst_record_clean"]
    assert out["max_rounding_deviation"] < 2e-3


def test_F_integration():
    out = x328.integration_check()
    assert out["integration_ok"]
    assert out["dedup_expression_behavior"] == ["A", "B", "C"]


def test_evidence_json_on_disk():
    ev = REPO / "docs" / "suboff_accuracy" / "X328_denom_audit_independent.json"
    assert ev.exists()
    d = json.loads(ev.read_text(encoding="utf-8"))
    assert d["all_pass"] is True
    assert d["verdicts"] == {k: True for k in "ABCDEF"}
