"""Regression guard: LBM-OSC-CYL-CM-STOKES-BETA100 benchmark reference contract."""

from __future__ import annotations

import json
import math
from pathlib import Path

from tensorlbm.oscillatory_cylinder_inertia import stokes_cylinder_coefficients

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "LBM-OSC-CYL-CM-STOKES-BETA100"


def _case() -> dict:
    return json.loads((BENCH / "case.json").read_text())


def test_reference_is_exact_unsteady_stokes_beta100():
    ref = _case()["ref"][0]
    stokes = stokes_cylinder_coefficients(100.0)
    assert ref["value"] == 1.1596
    assert abs(ref["value"] - stokes["C_I_viscous"]) < 1e-4
    assert abs(ref["exact_value"] - stokes["C_I_viscous"]) < 1e-12
    # the inviscid limit C_a=1 is NOT the beta=100 reference (+16% low)
    assert stokes["C_I_viscous"] > 1.15


def test_pass_rule_and_tolerance_and_repro_artifacts():
    case = _case()
    assert case["tolerance"]["rel_tol"] == 0.1
    assert case["params"]["D"] == 24
    assert case["params"]["beta"] == 100.0
    assert case["params"]["KC"] == 1.0
    assert case["params"]["steps"] == 2700
    assert case["params"]["box"].startswith("12D")

    verdict = json.loads((BENCH / "verdict.json").read_text())
    assert verdict["mission_id"] == 33584
    assert verdict["round"] == 1
    assert verdict["verdict"] in ("PASS", "FAIL")
    # verdict arithmetic must be consistent with the stored got value
    got = verdict["got"]["C_I_E1_halfway"]
    ref = verdict["ref"]["C_I"]
    rel = abs(got - ref) / ref
    assert math.isclose(rel, verdict["rel_error"]["C_I_E1_halfway_vs_ref"], rel_tol=1e-9)
    assert math.isclose(
        verdict["got"]["C_I_E1_legacy_halfway"], got, rel_tol=1e-12, abs_tol=1e-12
    )
    expected = "PASS" if rel <= case["tolerance"]["rel_tol"] else "FAIL"
    assert verdict["verdict"] == expected
    assert (BENCH / "run.py").exists()
