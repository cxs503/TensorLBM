#!/usr/bin/env python3
"""Tests for the X210 adversarial audit of the X201 stationarity gate."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tools.suboff_accuracy.x201_x06_stationarity_fix import (
    check_stationarity_fixed as x201_check,
    synthetic_cases,
)
from tools.suboff_accuracy.x210_stationarity_input_audit import (
    OUT_JSON,
    _base_case,
    _mutations,
    check_stationarity_strict,
    main,
    run_audit,
)


def _kwargs_for(mutation):
    _, kwargs = _base_case()
    kwargs.update(mutation["overrides"])
    return kwargs


@pytest.mark.parametrize("mutation", _mutations(), ids=lambda item: item["name"])
def test_x201_false_accepts_predeclared_mutation(mutation):
    result = x201_check(mutation["values"], **_kwargs_for(mutation))
    assert result["stationary"] is True


@pytest.mark.parametrize("mutation", _mutations(), ids=lambda item: item["name"])
def test_strict_gate_rejects_predeclared_mutation(mutation):
    with pytest.raises(ValueError):
        check_stationarity_strict(mutation["values"], **_kwargs_for(mutation))


@pytest.mark.parametrize("case", synthetic_cases(), ids=lambda item: item["name"])
def test_strict_gate_preserves_x201_regression_decision(case):
    values = np.asarray(case["values"], dtype=np.float64)
    kwargs = {
        "total_steps": case["total_steps"],
        "warmup_steps": case["warmup_steps"],
        "flow_through_time": case["flow_through_time"],
        "dt": case["dt"],
    }
    assert check_stationarity_strict(values, **kwargs)["stationary"] == x201_check(values, **kwargs)[
        "stationary"
    ]


@pytest.mark.parametrize(
    "name,transform,overrides",
    [
        ("two_dimensional", lambda v: v.reshape(-1, 1), {}),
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
def test_strict_gate_rejects_supplemental_invalid_inputs(name, transform, overrides):
    values, kwargs = _base_case()
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        check_stationarity_strict(transform(values), **kwargs)


@pytest.mark.parametrize(
    "overrides",
    [
        {"min_blocks": 9},
        {"min_window_fraction": 0.30},
        {"ci_threshold_pct": 0.5},
        {"half_window_diff_threshold_pct": 1.0},
        {"trend_threshold_pct": 0.5},
    ],
)
def test_strict_gate_accepts_legal_stricter_controls(overrides):
    values, kwargs = _base_case()
    kwargs.update(overrides)
    assert check_stationarity_strict(values, **kwargs)["stationary"] is True


def test_audit_summary_matches_preregistered_acceptance():
    result = run_audit()
    assert result["summary"] == {
        "n_mutations": 12,
        "x201_false_accepts": 12,
        "x210_strict_rejections": 12,
        "n_canonical_cases": 6,
        "canonical_mismatches": 0,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_audit_binds_target_sources_and_disposition():
    result = run_audit()
    assert result["target_commit"] == "4f6dbe182a7e351b08e6fb0df8f4636be3942a0c"
    assert set(result["source_sha256"]) == {
        "tools/suboff_accuracy/x201_x06_stationarity_fix.py",
        "tools/suboff_accuracy/x201_test_x06_stationarity_fix.py",
        "docs/suboff_accuracy/X201_x06_stationarity_fix.json",
    }
    assert all(len(value) == 64 for value in result["source_sha256"].values())
    assert result["disposition"] == "REQUEST_CHANGES_TO_X201_BEFORE_GENERAL_REUSE"
    assert result["checks_not_run"]


def test_cli_check_reproduces_committed_evidence(capsys):
    assert main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x210_strict_rejections"] == 12
    assert json.loads(OUT_JSON.read_text(encoding="utf-8"))["summary"] == summary
