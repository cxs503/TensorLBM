"""Tests for the X54 independent stationarity audit."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x54_stationarity_adversarial as x54


@pytest.mark.parametrize(
    ("dof", "expected"),
    [
        (1, 12.706204736432095),
        (2, 4.302652729749464),
        (10, 2.2281388519649385),
        (30, 2.0422724563012373),
        (31, 2.0395134463964077),
        (100, 1.9839715184496334),
    ],
)
def test_student_t_quantile_matches_reference(dof: int, expected: float):
    assert x54.student_t_ppf975(dof) == pytest.approx(expected, rel=0.0, abs=1.0e-9)


def test_student_t_quantile_is_above_normal_for_large_dof():
    assert x54.student_t_ppf975(31) > 1.96
    assert x54.student_t_ppf975(100) > 1.96


def test_student_t_quantile_rejects_invalid_dof():
    with pytest.raises(ValueError):
        x54.student_t_ppf975(0)
    with pytest.raises(ValueError):
        x54.student_t_ppf975(True)


def test_exact_complete_block_count_does_not_truncate_fractional_ftt():
    assert x54._complete_ftt_block_count(80, 10.5) == 7
    assert x54._complete_ftt_block_count(80, 10.0) == 8
    assert x54._complete_ftt_block_count(84, 10.5) == 8


def test_fractional_ftt_bounds_cover_discrete_samples_without_overlap():
    bounds = [x54._ftt_block_bounds(index, 10.5) for index in range(8)]
    assert bounds[0] == (0, 11)
    assert bounds[1] == (11, 21)
    assert all(bounds[index][1] == bounds[index + 1][0] for index in range(7))
    assert bounds[-1][1] == 84


def test_fractional_false_positive_case_is_rejected_by_strict_reference():
    case = next(case for case in x54.build_cases() if case["name"] == "fractional_ftt_false_positive")
    result = x54.assess_strict(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert result["n_complete_ftt_blocks"] == 7
    assert result["ci95_pct_ftt_blocks"] is None
    assert result["stationary"] is False
    assert "fewer_than_required_complete_ftt_blocks" in result["reasons"]


def test_large_dof_case_isolates_normal_approximation_defect():
    case = next(
        case for case in x54.build_cases() if case["name"] == "large_dof_normal_approx_false_positive"
    )
    result = x54.assess_strict(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert result["n_complete_ftt_blocks"] == 32
    assert result["half_mean_drift_pct"] <= 2.0
    assert result["trend_pct"] <= 1.0
    assert result["ci95_pct_normal_approx"] < 1.0
    assert result["ci95_pct_ftt_blocks"] > 1.0
    assert result["t_critical_975"] > 1.96
    assert result["stationary"] is False
    assert result["reasons"] == ["ci95_exceeds_threshold"]


@pytest.mark.parametrize("case", x54.build_cases(), ids=lambda case: case["name"])
def test_strict_reference_matches_every_predeclared_case(case):
    result = x54.assess_strict(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert result["stationary"] is case["expected_stationary"]


def test_seven_and_eight_block_boundary():
    cases = {case["name"]: case for case in x54.build_cases()}
    seven = x54.assess_strict(
        cases["seven_blocks_boundary"]["values"],
        total_steps=90,
        warmup_steps=20,
        flow_through_steps=10.0,
    )
    eight = x54.assess_strict(
        cases["eight_blocks_boundary"]["values"],
        total_steps=100,
        warmup_steps=20,
        flow_through_steps=10.0,
    )
    assert seven["n_complete_ftt_blocks"] == 7
    assert seven["stationary"] is False
    assert eight["n_complete_ftt_blocks"] == 8
    assert eight["stationary"] is True


def test_warmup_boundary():
    cases = {case["name"]: case for case in x54.build_cases()}
    case = cases["warmup_below_2ftt"]
    result = x54.assess_strict(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert result["warmup_ftt"] < 2.0
    assert result["stationary"] is False
    assert "warmup_lt_2_ftt" in result["reasons"]


def test_window_boundary():
    cases = {case["name"]: case for case in x54.build_cases()}
    below = x54.assess_strict(
        cases["window_below_20pct"]["values"],
        total_steps=500,
        warmup_steps=401,
        flow_through_steps=10.0,
    )
    exact = x54.assess_strict(
        cases["window_exact_20pct"]["values"],
        total_steps=500,
        warmup_steps=400,
        flow_through_steps=10.0,
    )
    assert below["window_fraction"] < 0.20
    assert below["stationary"] is False
    assert exact["window_fraction"] == 0.20
    assert exact["stationary"] is True


def test_half_window_drift_is_rejected():
    case = next(case for case in x54.build_cases() if case["name"] == "half_window_drift")
    result = x54.assess_strict(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert result["half_mean_drift_pct"] > 2.0
    assert result["stationary"] is False


def test_second_half_trend_is_rejected():
    case = next(case for case in x54.build_cases() if case["name"] == "second_half_trend")
    result = x54.assess_strict(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert result["trend_pct"] > 1.0
    assert result["stationary"] is False


def test_integer_ftt_ci_failure_is_rejected():
    case = next(case for case in x54.build_cases() if case["name"] == "integer_ftt_ci_failure")
    result = x54.assess_strict(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert result["ci95_pct_ftt_blocks"] > 1.0
    assert result["stationary"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_steps": 0, "warmup_steps": 0, "flow_through_steps": 10.0},
        {"total_steps": True, "warmup_steps": 0, "flow_through_steps": 10.0},
        {"total_steps": 10, "warmup_steps": -1, "flow_through_steps": 10.0},
        {"total_steps": 10, "warmup_steps": 10, "flow_through_steps": 10.0},
        {"total_steps": 10, "warmup_steps": 0, "flow_through_steps": 0.0},
        {"total_steps": 10, "warmup_steps": 0, "flow_through_steps": math.nan},
        {"total_steps": 10, "warmup_steps": 0, "flow_through_steps": 0.5},
        {"total_steps": 10, "warmup_steps": 0, "flow_through_steps": 10.0, "min_blocks": 1},
        {
            "total_steps": 10,
            "warmup_steps": 0,
            "flow_through_steps": 10.0,
            "min_window_fraction": 0.0,
        },
    ],
)
def test_invalid_scalar_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        x54.assess_strict([0.003142] * 10, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ci_threshold_pct": -1.0},
        {"ci_threshold_pct": math.nan},
        {"half_window_diff_threshold_pct": math.inf},
        {"trend_threshold_pct": -0.1},
    ],
)
def test_invalid_thresholds_are_rejected(kwargs):
    base = {
        "total_steps": 10,
        "warmup_steps": 0,
        "flow_through_steps": 10.0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        x54.assess_strict([0.003142] * 10, **base)


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="len\\(values\\)"):
        x54.assess_strict([0.003142] * 9, total_steps=10, warmup_steps=0, flow_through_steps=10.0)


def test_nonfinite_values_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        x54.assess_strict(
            [0.003142, math.nan], total_steps=2, warmup_steps=0, flow_through_steps=1.0
        )


def test_non_1d_values_are_rejected():
    with pytest.raises(ValueError, match="one-dimensional"):
        x54.assess_strict(
            np.ones((2, 2)), total_steps=4, warmup_steps=0, flow_through_steps=1.0
        )


def _target_or_skip():
    source = os.environ.get("X54_X53_SOURCE")
    if source:
        return x54.load_target(source)
    try:
        return x54.load_target()
    except ImportError:
        pytest.skip("X53 source is not present in this checkout")


def test_payload_reproduces_two_high_severity_findings():
    target, source_sha256, source_name = _target_or_skip()
    payload = x54.build_payload(target, source_sha256, source_name)
    assert payload["summary"]["n_cases"] == 13
    assert payload["summary"]["n_strict_matches_expected"] == 13
    assert payload["summary"]["n_x53_false_positives"] == 2
    assert payload["summary"]["n_high_severity_findings"] == 2
    assert payload["disposition"] == "request_changes"
    assert len(payload["scope"]["target_source_sha256"]) == 64


def test_payload_is_deterministic():
    target, source_sha256, source_name = _target_or_skip()
    left = x54.build_payload(target, source_sha256, source_name)
    right = x54.build_payload(target, source_sha256, source_name)
    assert x54._canonical(left) == x54._canonical(right)


def test_evidence_round_trip_and_check(tmp_path: Path):
    target, source_sha256, source_name = _target_or_skip()
    payload = x54.build_payload(target, source_sha256, source_name)
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x54.write_evidence(payload, out, md_out)
    assert x54.check_evidence(target, source_sha256, source_name, out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"].endswith("/v1")


def test_check_rejects_tampered_json(tmp_path: Path):
    target, source_sha256, source_name = _target_or_skip()
    payload = x54.build_payload(target, source_sha256, source_name)
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x54.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_x53_false_positives"] = 0
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x54.check_evidence(target, source_sha256, source_name, out, md_out)


def test_markdown_contains_key_numbers():
    target, source_sha256, source_name = _target_or_skip()
    payload = x54.build_payload(target, source_sha256, source_name)
    text = x54.render_markdown(payload)
    assert "Strict-reference matches: **13/13**" in text
    assert "X53 false positives: **2**" in text
    assert "X54-F1" in text
    assert "X54-F2" in text
