#!/usr/bin/env python3
"""Tests for the X213 residual audit of the X210 stationarity input gate."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tools.suboff_accuracy.x06_stationarity import check_stationarity as x06_check
from tools.suboff_accuracy.x201_x06_stationarity_fix import (
    check_stationarity_fixed as x201_check,
    synthetic_cases,
)
from tools.suboff_accuracy.x210_stationarity_input_audit import (
    _base_case as x210_base_case,
    check_stationarity_strict as x210_check,
)
from tools.suboff_accuracy.x213_x210_residual_audit import (
    DEPENDENCY_SHA256,
    LEGAL_STRICTER_CONTROLS,
    OUT_JSON,
    X213_PATH,
    _base_case,
    _mutations,
    _render_markdown,
    _temp_repo_with_tools,
    _verify_dependency_identity,
    check_stationarity_strict_x213,
    main,
    run_audit,
)
from tools.suboff_accuracy.x53_stationarity_audit import assess_stationarity as x53_check


def _kwargs_for(mutation):
    _, kwargs = _base_case()
    kwargs.update(mutation["overrides"])
    return kwargs


@pytest.fixture(scope="module")
def audit_result():
    return run_audit()


@pytest.mark.parametrize("mutation", _mutations(), ids=lambda item: item["name"])
def test_x210_false_accepts_predeclared_residual_mutation(mutation):
    result = x210_check(mutation["values"], **_kwargs_for(mutation))
    assert result["stationary"] is True


@pytest.mark.parametrize("mutation", _mutations(), ids=lambda item: item["name"])
def test_x213_rejects_predeclared_residual_mutation(mutation):
    with pytest.raises(ValueError):
        check_stationarity_strict_x213(mutation["values"], **_kwargs_for(mutation))


@pytest.mark.parametrize("case", synthetic_cases(), ids=lambda item: item["name"])
def test_x213_preserves_canonical_regression_decision(case):
    values = np.asarray(case["values"], dtype=np.float64)
    kwargs = {
        "total_steps": case["total_steps"],
        "warmup_steps": case["warmup_steps"],
        "flow_through_time": case["flow_through_time"],
        "dt": case["dt"],
    }
    x210 = x210_check(values, **kwargs)
    x213 = check_stationarity_strict_x213(values, **kwargs)
    reference = x53_check(
        values,
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_time"] / case["dt"],
    )
    assert x213["stationary"] == x210["stationary"] == reference["stationary"]
    assert x213["stationary"] == case["expected_stationary"]


@pytest.mark.parametrize("overrides", LEGAL_STRICTER_CONTROLS)
def test_x213_accepts_legal_stricter_controls(overrides):
    values, kwargs = x210_base_case()
    kwargs.update(overrides)
    assert check_stationarity_strict_x213(values, **kwargs)["stationary"] is True


@pytest.mark.parametrize(
    "name,transform,overrides",
    [
        ("two_dimensional", lambda v: v.reshape(-1, 1), {}),
        ("integer_series", lambda v: np.ones(len(v), dtype=np.int64), {}),
        ("timedelta_series", lambda v: np.full(len(v), np.timedelta64(1, "D")), {}),
        ("masked_without_mask", lambda v: np.ma.array(v, mask=False), {}),
        ("nan_value", lambda v: np.where(np.arange(len(v)) == 10, np.nan, v), {}),
        ("infinite_value", lambda v: np.where(np.arange(len(v)) == 10, np.inf, v), {}),
        ("negative_warmup", lambda v: v, {"warmup_steps": -1}),
        ("zero_dt", lambda v: v, {"dt": 0.0}),
        ("zero_ftt", lambda v: v, {"flow_through_time": 0.0}),
        ("seven_blocks", lambda v: v, {"min_blocks": 7}),
        ("window_below_protocol", lambda v: v, {"min_window_fraction": 0.1}),
        ("relaxed_ci", lambda v: v, {"ci_threshold_pct": 2.0}),
        ("relaxed_half_window", lambda v: v, {"half_window_diff_threshold_pct": 3.0}),
        ("relaxed_trend", lambda v: v, {"trend_threshold_pct": 2.0}),
        ("bool_dt", lambda v: v, {"dt": True}),
        ("bool_ftt", lambda v: v, {"flow_through_time": True}),
    ],
)
def test_x213_rejects_supplemental_invalid_inputs(name, transform, overrides):
    values, kwargs = _base_case()
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        check_stationarity_strict_x213(transform(values), **kwargs)


def test_x213_accepts_positive_float32_control():
    values, kwargs = _base_case()
    assert check_stationarity_strict_x213(values.astype(np.float32), **kwargs)["stationary"] is True


def test_audit_summary_matches_preregistered_acceptance(audit_result):
    assert audit_result["summary"] == {
        "n_mutations": 12,
        "x210_false_accepts": 12,
        "x213_strict_rejections": 12,
        "n_canonical_cases": 6,
        "canonical_mismatches": 0,
        "n_legal_stricter_controls": 5,
        "legal_controls_accepted": 5,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_audit_binds_target_and_own_sources(audit_result):
    assert audit_result["target_commit"] == "cef72cc386bc1776591226d97ddaa81d1729ceb2"
    assert X213_PATH in audit_result["source_sha256"]
    assert "tools/suboff_accuracy/x210_stationarity_input_audit.py" in audit_result["source_sha256"]
    assert set(audit_result["dependency_sha256"]) == set(DEPENDENCY_SHA256)
    assert all(len(value) == 64 for value in audit_result["source_sha256"].values())
    assert audit_result["disposition"] == "REQUEST_CHANGES_TO_X210_BEFORE_GENERAL_REUSE"
    assert audit_result["checks_not_run"]


def test_x210_self_hash_gap_is_reproduced(audit_result):
    integrity = audit_result["source_integrity"]
    assert integrity["x210_report_binds_own_tool"] is False
    assert integrity["x210_check_rc_after_self_drift"] == 0
    assert integrity["x210_check_accepts_self_drift"] is True
    assert integrity["new_2d_input_stationary_after_drift"] is True


def test_x213_self_hash_binding_rejects_drift(audit_result):
    integrity = audit_result["source_integrity"]
    assert integrity["x213_report_binds_own_tool"] is True
    assert integrity["x213_self_hash_changed"] is True
    assert integrity["x213_check_rejects_self_drift"] is True


def test_dependency_drift_is_rejected():
    temporary, root = _temp_repo_with_tools()
    try:
        path = root / "tools/suboff_accuracy/x210_stationarity_input_audit.py"
        path.write_text(path.read_text(encoding="utf-8") + "\n# dependency drift\n", encoding="utf-8")
        with pytest.raises(ValueError, match="dependency identity mismatch"):
            _verify_dependency_identity(root)
    finally:
        temporary.cleanup()


def test_cli_check_reproduces_committed_evidence(capsys):
    assert main(["--check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["x213_strict_rejections"] == 12
    assert json.loads(OUT_JSON.read_text(encoding="utf-8"))["summary"] == payload["summary"]


def test_evidence_json_is_strict_and_has_no_nonfinite_tokens():
    text = OUT_JSON.read_text(encoding="utf-8")

    def reject_constant(value):
        raise AssertionError(f"non-standard JSON constant: {value}")

    data = json.loads(text, parse_constant=reject_constant)
    assert data["summary"]["x210_false_accepts"] == 12
    overflow = next(row for row in data["mutations"] if row["name"] == "overflow_ftt")
    assert overflow["x210"]["flow_through"] == "Infinity"


def test_markdown_contains_key_numbers_and_disposition(audit_result):
    text = _render_markdown(audit_result)
    assert "12/12" in text
    assert "0/6" not in text
    assert "**0** mismatches" in text
    assert "**5/5** legal stricter controls" in text
    assert "REQUEST_CHANGES_TO_X210_BEFORE_GENERAL_REUSE" in text


def test_canonical_rows_cover_both_negative_and_positive_controls(audit_result):
    rows = audit_result["canonical_regression"]
    assert any(row["x213_stationary"] for row in rows)
    assert any(not row["x213_stationary"] for row in rows)
    assert all(row["x213_stationary"] == row["x53_stationary"] for row in rows)


def test_no_solver_or_remote_work_is_claimed(audit_result):
    summary = audit_result["summary"]
    assert summary["solver_steps"] == 0
    assert summary["remote_jobs"] == 0
    assert summary["gpu_jobs"] == 0
    assert summary["node_hours"] == 0.0
