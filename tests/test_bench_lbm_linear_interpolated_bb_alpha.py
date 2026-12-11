"""Regression pins for the LBM-LINEAR-INTERPOLATED-BB-ALPHA benchmark case.

Anchor ``LBM-LINEAR-INTERPOLATED-BB-ALPHA`` (mission 31407).

These pins are cheap (no time march): they guard the *contract* of the case —
the machine-readable ``case.json`` must stay in sync with the driver
``run.py`` (grid, refs, tolerance, gate), the analytic reference must stay
self-consistent under the four independent recomputation routes, and the
published verdict must keep the schema the platform expects.

The heavy measurement (168 arms) lives in
``benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/artifacts/sweep/`` and is
reproduced with ``run.py`` (cluster, 24 shards).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CASE_DIR = REPO / "benchmarks" / "LBM-LINEAR-INTERPOLATED-BB-ALPHA"
sys.path.insert(0, str(CASE_DIR))
sys.path.insert(0, str(REPO / "xval" / "XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME"))

import run as bench  # noqa: E402


def test_case_json_matches_driver():
    """case.json is the machine-readable copy of the driver's constants."""
    case = json.loads((CASE_DIR / "case.json").read_text())
    assert case["code"] == "LBM-LINEAR-INTERPOLATED-BB-ALPHA"
    assert case["mission_id"] == bench.MISSION_ID
    assert case["round"] == bench.ROUND

    params = case["params"]
    assert params["N"] == [8, 16]
    assert params["delta"] == [
        0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875
    ]
    assert params["steps"] == bench.STEPS
    assert params["Gx"] == bench.GX
    assert [c.lower() for c in params["carrier"]] == list(bench.CARRIERS)
    assert params["closure"] == list(bench.CLOSURES)

    refs = {r["quantity"]: r["value"] for r in case["ref"]}
    assert refs["l2_rel (BFL exactness)"] == bench.REF_EXACTNESS
    assert refs["l2_rel (BGK carrier)"] == bench.REF_OWNER
    assert case["tolerance"]["rel_tol"] == bench.TOL_REL
    assert case["tolerance"]["quantity"] == "l2_rel (max over delta sweep)"


def test_reference_routes_are_self_consistent():
    """R1..R4 + geometry gate + carrier contract all pass on one configuration."""
    out = bench.verify_refs([8], [0.25])
    assert out["all_reference_routes_consistent"] is True
    r = out["reference_routes"][0]
    assert r["R2_symbolic"]["residual_zero"] is True
    assert r["R2_symbolic"]["ode_residual_u2_plus_g_over_nu"] == 0.0
    assert r["R3_flux"]["simpson_rel_dev"] < 1e-12
    assert r["R4_identity"]["rel_dev_closed_form"] < 1e-12
    assert out["geometry"][0]["gate_ok"] is True
    for c in out["carrier_contract"]:
        assert c["product_ok"] is True
        assert c["nu_ok"] is True


def test_verdict_artifact_schema():
    """The published verdict keeps the schema the platform gate expects."""
    p = CASE_DIR / "verdict.json"
    if not p.exists():
        pytest.skip("verdict not produced yet (run the benchmark first)")
    # strict JSON: bare NaN / Infinity constants are rejected by the parser
    def _reject(const):  # pragma: no cover
        raise AssertionError(f"non-strict JSON constant in verdict.json: {const}")

    v = json.loads(p.read_text(), parse_constant=_reject)
    assert v["verdict"] in ("PASS", "FAIL")
    assert v["mission_id"] == bench.MISSION_ID
    assert v["round"] == bench.ROUND
    for key in ("ref", "got", "rel_error", "tolerance", "repro_cmd", "artifacts", "notes"):
        assert key in v, key
    assert v["tolerance"]["rel_tol"] == bench.TOL_REL
    # the two gates must be evaluated against the two declared references
    assert "Q1_l2_rel_max_over_delta(bfl_par,trt_d2)" in v["got"]
    assert "Q2_l2_rel_max_over_delta(bfl_par,bgk)" in v["got"]
    assert "Q1_l2_rel_max_over_delta(bfl_par,trt_d2)" in v["rel_error"]
    assert "Q2_l2_rel_max_over_delta(bfl_par,bgk)" in v["rel_error"]
    # a diverged arm makes the sweep maximum infinite: it is reported as null
    # in strict JSON together with the diverged-arm list (never as Infinity)
    assert v["got"]["Q1_l2_rel_max_over_delta(bfl_par,trt_d2)"] is None
    assert v["got"]["Q1_nonfinite_arm_count"] >= 0
