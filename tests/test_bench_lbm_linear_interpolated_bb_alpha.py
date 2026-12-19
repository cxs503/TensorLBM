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

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CASE_DIR = REPO / "benchmarks" / "LBM-LINEAR-INTERPOLATED-BB-ALPHA"
sys.path.insert(0, str(CASE_DIR))
sys.path.insert(
    0,
    str(
        REPO
        / "benchmarks"
        / "cross_validation"
        / "linear_interpolated_bounce_back"
        / "xval_history"
        / "XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME"
    ),
)

import run as bench  # noqa: E402


def test_case_json_matches_driver():
    """case.json is the machine-readable copy of the driver's constants."""
    case = json.loads((CASE_DIR / "case.json").read_text())
    assert case["code"] == "LBM-LINEAR-INTERPOLATED-BB-ALPHA"
    assert case["mission_id"] == bench.MISSION_ID
    assert case["round"] == bench.ROUND

    params = case["params"]
    assert params["N"] == [8, 16]
    assert params["delta"] == [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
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
    if "PYLBM_CACHE" in os.environ:
        source = Path(os.environ["PYLBM_CACHE"]) / "tests/test_linear_bounce_back.py"
        record = out["sources"]["oss_test"]
        assert Path(record["path"]) == source
        assert record["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert record["verified"] is True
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


def strict_json(path: Path) -> dict:
    def reject(const):
        raise AssertionError(f"non-strict JSON constant in {path}: {const}")

    return json.loads(path.read_text(), parse_constant=reject)


def test_round_one_retained_arms_reproduce_the_sensitivity_comparison():
    """Reassemble the 14 tracked arms for mission 31407 using the declared gates."""
    evidence = CASE_DIR / "artifacts" / "sweep_s1"
    results = strict_json(evidence / "results.json")
    assert results["mission_id"] == bench.MISSION_ID
    assert len(results["cases"]) == 14
    v = strict_json(evidence / "comparison.json")
    assert v == bench._json_safe(bench.build_comparison(results["cases"]))
    assert v["verdict"] == "FAIL"
    assert v["tolerance"]["rel_tol"] == bench.TOL_REL
    # the two gates must be evaluated against the two declared references
    assert "Q1_l2_rel_max_over_delta(bfl_par,trt_d2)" in v["got"]
    assert "Q2_l2_rel_max_over_delta(bfl_par,bgk)" in v["got"]
    assert "Q1_l2_rel_max_over_delta(bfl_par,trt_d2)" in v["rel_error"]
    assert "Q2_l2_rel_max_over_delta(bfl_par,bgk)" in v["rel_error"]
    # a diverged arm makes the sweep maximum infinite: it is reported as null
    # in strict JSON together with the diverged-arm list (never as Infinity)
    assert v["got"]["Q1_l2_rel_max_over_delta(bfl_par,trt_d2)"] is None
    assert v["got"]["Q1_nonfinite_arm_count"] == 1


def test_published_round_three_spot_check_keeps_its_separate_scope():
    v = strict_json(CASE_DIR / "verdict.json")
    assert (v["mission_id"], v["round"], v["verdict"]) == (31492, 3, "FAIL")
    for key in ("ref", "got", "rel_error", "tolerance", "repro_cmd", "artifacts", "notes"):
        assert key in v, key
    assert v["tolerance"]["rel_tol"] == bench.TOL_REL
    q1 = "Q1_l2_rel(bfl_par,trt_d2,N=8,d=0.375)"
    q2 = "Q2_l2_rel(bfl_par,bgk,N=8,d=0.375)"
    assert v["got"][q1] > bench.REF_EXACTNESS
    assert v["got"][q2] <= bench.REF_OWNER
    assert v["rel_error"][q1] == pytest.approx(
        abs(v["got"][q1] - bench.REF_EXACTNESS) / bench.REF_EXACTNESS
    )
    # R3 recorded Q2 as a ratio to the limit under the historical rel_error key.
    assert v["rel_error"][q2] == pytest.approx(v["got"][q2] / bench.REF_OWNER)
