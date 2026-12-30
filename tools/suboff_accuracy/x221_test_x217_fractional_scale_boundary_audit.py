"""Tests for the X221 residual audit of the X217 fractional-FTT gate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x221_x217_fractional_scale_boundary_audit as x221


@pytest.fixture(scope="module")
def mutations():
    return x221.build_mutations()


@pytest.fixture(scope="module")
def legal_controls():
    return x221.build_legal_controls()


@pytest.mark.parametrize("case", x221.build_mutations(), ids=lambda case: case["name"])
def test_predeclared_mutation_is_false_accept_in_x217_and_rejected_by_x221(case):
    values = case["values"]
    kwargs = case["kwargs"]
    old = x221.x217.check_stationarity_fractional_strict(values, **kwargs)
    reference = x221._reference_outcome(case)
    strict = x221.check_stationarity_fractional_strict_x221(values, **kwargs)
    assert old["stationary"] is True
    assert reference["stationary"] is False
    assert strict["stationary"] is False


@pytest.mark.parametrize("case", x221.build_legal_controls(), ids=lambda case: case["name"])
def test_legal_control_remains_accepted(case):
    result = x221.check_stationarity_fractional_strict_x221(case["values"], **case["kwargs"])
    assert result["stationary"] is True
    assert result["exact_ftt_validation"]["target_blocks_match"] is True
    assert result["exact_ftt_validation"]["normalized_blocks_match"] is True


@pytest.mark.parametrize("case", x221.build_normal_scale_negatives(), ids=lambda case: case["name"])
def test_normal_scale_negative_control_is_rejected(case):
    result = x221.check_stationarity_fractional_strict_x221(case["values"], **case["kwargs"])
    assert result["stationary"] is False


@pytest.mark.parametrize("delta", x221.BOUNDARY_DELTAS)
def test_exact_rational_reference_finds_only_seven_complete_blocks(delta):
    case = x221._boundary_case(delta)
    n_blocks, bounds = x221.exact_ftt_blocks_fraction(80, case["kwargs"]["flow_through_time"])
    assert n_blocks == 7
    assert len(bounds) == 7
    assert bounds[-1][1] == 71
    old = x221.x217.check_stationarity_fractional_strict(case["values"], **case["kwargs"])
    assert old["n_blocks"] == 8
    assert old["block_bounds"][-1] == [70, 80]


def test_boundary_strict_result_fails_closed_with_no_ci():
    case = x221._boundary_case(x221.BOUNDARY_DELTAS[0])
    result = x221.check_stationarity_fractional_strict_x221(case["values"], **case["kwargs"])
    assert result["stationary"] is False
    assert result["n_blocks"] == 7
    assert result["ci95_pct"] is None
    assert result["exact_ftt_validation"]["target_blocks_match"] is False


def test_scale_strict_result_records_normalization():
    case = x221._scale_case("symmetric_12", 1.0e-25)
    result = x221.check_stationarity_fractional_strict_x221(case["values"], **case["kwargs"])
    assert result["scale_normalization"]["input_max"] == 1.2e-25
    assert result["scale_normalization"]["normalized_max"] == 1.0
    assert result["exact_ftt_validation"]["target_blocks_match"] is True


def test_audit_summary_matches_preregistered_acceptance():
    result = x221.run_audit()
    assert result["summary"] == {
        "n_mutations": 16,
        "n_scale_mutations": 12,
        "x217_scale_false_accepts": 12,
        "reference_scale_rejections": 12,
        "n_boundary_mutations": 4,
        "x217_boundary_false_accepts": 4,
        "exact_boundary_seven_block_counts": 4,
        "reference_rejections": 16,
        "x221_rejections": 16,
        "n_legal_controls": 6,
        "x221_legal_control_accepts": 6,
        "n_normal_scale_negatives": 3,
        "x221_normal_scale_negative_rejections": 3,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    assert all(result["target_hashes_ok"].values())
    assert result["disposition"] == "REQUEST_CHANGES_TO_X217_SCALE_AND_BOUNDARY_GUARDS_BEFORE_REUSE"


def test_target_source_hash_mismatch_fails_closed(monkeypatch):
    monkeypatch.setattr(x221, "_sha256_file", lambda _path: "0" * 64)
    with pytest.raises(ValueError, match="target source hash mismatch"):
        x221.verify_target_sources()


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1, "a": 1}',
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": -Infinity}',
        '{"a": 1e999}',
        '{"a": 1e-9999}',
        '{"a": -0.0}',
    ],
)
def test_strict_json_loader_rejects_ambiguous_or_lossy_input(text):
    with pytest.raises(ValueError):
        x221.load_json_strict(text)


def test_strict_json_loader_accepts_canonical_zero_and_finite_float():
    assert x221.load_json_strict('{"a": 0.0, "b": 1.25e-3}') == {"a": 0.0, "b": 1.25e-3}


def test_type_strict_comparator_does_not_coerce_bool_int_or_float():
    assert not x221._strict_equal(True, 1)
    assert not x221._strict_equal(False, 0)
    assert not x221._strict_equal(1, 1.0)
    assert x221._strict_equal(1, 1)
    assert x221._strict_equal(1.0, 1.0)


def test_zero_series_is_rejected_before_normalization():
    values = np.zeros(100, dtype=np.float64)
    with pytest.raises(ValueError, match="positive"):
        x221.check_stationarity_fractional_strict_x221(
            values, total_steps=100, warmup_steps=20, flow_through_time=10.0, dt=1.0
        )


def test_bool_total_steps_is_rejected():
    values = np.full(100, x221.BASE_CT, dtype=np.float64)
    with pytest.raises(ValueError, match="total_steps"):
        x221.check_stationarity_fractional_strict_x221(
            values, total_steps=True, warmup_steps=20, flow_through_time=10.0, dt=1.0
        )


def test_cli_check_reproduces_committed_evidence(capsys):
    assert x221.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x217_scale_false_accepts"] == 12
    assert summary["x217_boundary_false_accepts"] == 4
    assert summary["x221_rejections"] == 16
    assert json.loads(x221.OUT_JSON.read_text(encoding="utf-8"))["summary"] == summary


def test_markdown_tampering_is_rejected(tmp_path: Path):
    result = x221.run_audit()
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(x221._render_markdown(result) + "\nUnverified claim appended.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Markdown"):
        x221.validate_files(json_path, markdown_path)


def test_semantically_equivalent_json_formatting_is_accepted(tmp_path: Path):
    result = x221.run_audit()
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(x221._render_markdown(result), encoding="utf-8")
    assert x221.validate_files(json_path, markdown_path) == result


def test_nonfinite_float_cannot_enter_evidence():
    with pytest.raises(ValueError, match="non-finite"):
        x221._jsonable(float("nan"))
