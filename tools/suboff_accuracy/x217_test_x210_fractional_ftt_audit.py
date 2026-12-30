#!/usr/bin/env python3
"""Tests for the X217 fractional-FTT stationarity audit."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from tools.suboff_accuracy import x217_x210_fractional_ftt_audit as x217


@pytest.fixture(scope="module")
def audit_result():
    return x217.run_audit()


@pytest.fixture(scope="module")
def cases():
    return x217.build_cases()


@pytest.mark.parametrize("case", x217.build_cases(), ids=lambda item: item["name"])
def test_predeclared_x210_and_x59_predictions_are_reproduced(case):
    old = x217._outcome(
        x217.x210.check_stationarity_strict, case["values"], case, x59_api=False
    )
    reference = x217._outcome(x217.x59.assess_stationarity, case["values"], case, x59_api=True)
    assert old["stationary"] is case["predicted_x210"]
    assert reference["stationary"] is case["predicted_x59"]


@pytest.mark.parametrize("case", x217.build_cases(), ids=lambda item: item["name"])
def test_x210_disagrees_with_x59_on_every_predeclared_case(case):
    old = x217._outcome(
        x217.x210.check_stationarity_strict, case["values"], case, x59_api=False
    )
    reference = x217._outcome(x217.x59.assess_stationarity, case["values"], case, x59_api=True)
    assert old["stationary"] != reference["stationary"]


@pytest.mark.parametrize("case", x217.build_cases(), ids=lambda item: item["name"])
def test_x217_matches_x59_verdict_and_exact_block_count(case):
    repaired = x217._outcome(
        x217.check_stationarity_fractional_strict, case["values"], case, x59_api=False
    )
    reference = x217._outcome(x217.x59.assess_stationarity, case["values"], case, x59_api=True)
    assert repaired["stationary"] is reference["stationary"]
    assert repaired["n_blocks"] == reference["n_blocks"]
    if reference["block_bounds"]:
        assert repaired["block_bounds"] == reference["block_bounds"]
    else:
        expected_count, expected_bounds = x217.exact_ftt_blocks(
            len(case["values"]) - case["warmup_steps"], case["flow_through_time"]
        )
        assert repaired["n_blocks"] == expected_count
        assert repaired["block_bounds"] == expected_bounds


def test_round_down_counterexample_is_false_accept_in_x210(cases):
    case = cases[0]
    old = x217._outcome(
        x217.x210.check_stationarity_strict, case["values"], case, x59_api=False
    )
    reference = x217._outcome(x217.x59.assess_stationarity, case["values"], case, x59_api=True)
    repaired = x217._outcome(
        x217.check_stationarity_fractional_strict, case["values"], case, x59_api=False
    )
    assert old["stationary"] is True
    assert old["n_blocks"] == 8
    assert reference["stationary"] is False
    assert reference["n_blocks"] == 7
    assert repaired["stationary"] is False
    assert repaired["n_blocks"] == 7


def test_round_up_counterexample_is_false_reject_in_x210(cases):
    case = cases[7]
    old = x217._outcome(
        x217.x210.check_stationarity_strict, case["values"], case, x59_api=False
    )
    reference = x217._outcome(x217.x59.assess_stationarity, case["values"], case, x59_api=True)
    repaired = x217._outcome(
        x217.check_stationarity_fractional_strict, case["values"], case, x59_api=False
    )
    assert old["stationary"] is False
    assert old["n_blocks"] == 7
    assert reference["stationary"] is True
    assert reference["n_blocks"] == 10
    assert repaired["stationary"] is True
    assert repaired["n_blocks"] == 10


def test_exact_ftt_block_boundaries_are_not_rounded():
    count, bounds = x217.exact_ftt_blocks(80, 10.5)
    assert count == 7
    assert bounds[0] == [0, 11]
    assert bounds[1] == [11, 21]
    assert bounds[-1] == [63, 74]
    assert x217.exact_ftt_blocks(84, 10.5)[0] == 8


@pytest.mark.parametrize("ftt", [1.0, 2.0, 10.0, 25.0])
def test_integer_ftt_boundaries_reduce_to_contiguous_equal_blocks(ftt):
    count, bounds = x217.exact_ftt_blocks(100, ftt)
    assert count == int(100 // ftt)
    assert bounds == [[int(index * ftt), int((index + 1) * ftt)] for index in range(count)]


@pytest.mark.parametrize(
    "case", x217.build_legal_controls(), ids=lambda item: item["name"]
)
def test_integer_ftt_legal_controls_are_unchanged(case):
    old = x217._outcome(
        x217.x210.check_stationarity_strict, case["values"], case, x59_api=False
    )
    repaired = x217._outcome(
        x217.check_stationarity_fractional_strict, case["values"], case, x59_api=False
    )
    assert old["stationary"] is case["expected_stationary"]
    assert repaired["stationary"] is case["expected_stationary"]
    assert repaired["n_blocks"] == old["n_blocks"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"total_steps": True},
        {"total_steps": 0},
        {"warmup_steps": -1},
        {"dt": 0.0},
        {"flow_through_time": 0.5},
        {"ci_threshold_pct": 1.1},
        {"half_window_diff_threshold_pct": 2.1},
        {"trend_threshold_pct": 1.1},
        {"min_blocks": 7},
        {"min_window_fraction": 0.19},
    ],
)
def test_strict_gate_rejects_invalid_scalar_contracts(overrides):
    values = np.full(100, x217.BASE_CT, dtype=np.float64)
    kwargs = {
        "total_steps": 100,
        "warmup_steps": 20,
        "flow_through_time": 10.0,
        "dt": 1.0,
    }
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        x217.check_stationarity_fractional_strict(values, **kwargs)


@pytest.mark.parametrize(
    "values",
    [
        np.ones(100, dtype=np.int64),
        np.ones(100, dtype=bool),
        np.ones(100, dtype=np.complex128),
        np.ma.array(np.ones(100), mask=np.arange(100) % 7 == 0),
        np.full(100, np.nan, dtype=np.float64),
        np.zeros(100, dtype=np.float64),
        np.full(100, -0.0, dtype=np.float64),
    ],
)
def test_strict_gate_rejects_invalid_series(values):
    with pytest.raises(ValueError):
        x217.check_stationarity_fractional_strict(
            values, total_steps=100, warmup_steps=20, flow_through_time=10.0, dt=1.0
        )


def test_audit_summary_matches_preregistered_acceptance(audit_result):
    assert audit_result["summary"] == {
        "n_cases": 12,
        "x210_x59_verdict_disagreements": 12,
        "x210_false_accepts": 7,
        "x210_false_rejects": 5,
        "x217_x59_verdict_and_block_matches": 12,
        "x217_false_accepts": 0,
        "n_legal_controls": 6,
        "legal_control_mismatches": 0,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_audit_binds_target_sources_and_disposition(audit_result):
    assert audit_result["target_commit"] == "cef72cc386bc1776591226d97ddaa81d1729ceb2"
    assert set(audit_result["source_sha256"]) == {
        "tools/suboff_accuracy/x210_stationarity_input_audit.py",
        "tools/suboff_accuracy/x201_x06_stationarity_fix.py",
        "tools/suboff_accuracy/x59_stationarity_gate.py",
        "tools/suboff_accuracy/x210_test_stationarity_input_audit.py",
        "tools/suboff_accuracy/x59_test_stationarity_gate.py",
    }
    assert all(len(value) == 64 for value in audit_result["source_sha256"].values())
    assert audit_result["target_source_sha256"] == audit_result["source_sha256"]
    x217.verify_target_sources()
    assert audit_result["disposition"] == "REQUEST_CHANGES_TO_X210_FRACTIONAL_FTT_PARTITIONING_BEFORE_REUSE"
    assert audit_result["checks_not_run"]


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1, "a": 1}',
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": -Infinity}',
        '{"a": 1e999}',
    ],
)
def test_strict_json_loader_rejects_ambiguous_or_nonfinite_input(text):
    with pytest.raises(ValueError):
        x217.load_json_strict(text)


def test_type_strict_comparator_does_not_coerce_bool_int_or_float():
    assert not x217._strict_equal(True, 1)
    assert not x217._strict_equal(False, 0)
    assert not x217._strict_equal(1, 1.0)
    assert x217._strict_equal(1, 1)
    assert x217._strict_equal(1.0, 1.0)


def test_target_source_hash_mismatch_fails_closed(monkeypatch):
    monkeypatch.setattr(x217, "_sha256_file", lambda _path: "0" * 64)
    with pytest.raises(ValueError, match="target source hash mismatch"):
        x217.verify_target_sources()


def test_cli_check_reproduces_committed_evidence(capsys):
    assert x217.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x210_false_accepts"] == 7
    assert summary["x217_x59_verdict_and_block_matches"] == 12
    assert json.loads(x217.OUT_JSON.read_text(encoding="utf-8"))["summary"] == summary


def test_markdown_tampering_is_rejected(audit_result):
    markdown = x217._render_markdown(audit_result)
    with pytest.raises(ValueError, match="Markdown"):
        x217.validate_evidence(
            json.dumps(audit_result, ensure_ascii=False, indent=2) + "\n",
            markdown + "\nUnverified claim appended.\n",
            audit_result,
            markdown,
        )


def test_semantically_equivalent_json_formatting_is_accepted(audit_result):
    markdown = x217._render_markdown(audit_result)
    compact = json.dumps(audit_result, ensure_ascii=False, separators=(",", ":"))
    parsed = x217.validate_evidence(compact, markdown, audit_result, markdown)
    assert parsed == audit_result


def test_nonfinite_metric_is_not_silently_accepted():
    values = np.full(100, x217.BASE_CT, dtype=np.float64)
    result = x217.check_stationarity_fractional_strict(
        values, total_steps=100, warmup_steps=20, flow_through_time=10.0, dt=1.0
    )
    assert math.isfinite(result["flow_through"])
    assert result["stationary"] is True


def test_json_summary_tampering_is_rejected(audit_result):
    tampered = json.loads(json.dumps(audit_result))
    tampered["summary"]["x210_false_accepts"] = 6
    with pytest.raises(ValueError, match="JSON evidence"):
        x217.validate_evidence(
            json.dumps(tampered, ensure_ascii=False, indent=2) + "\n",
            x217._render_markdown(audit_result),
            audit_result,
            x217._render_markdown(audit_result),
        )


def test_target_source_tampering_is_rejected(audit_result):
    tampered = json.loads(json.dumps(audit_result))
    first_path = next(iter(tampered["target_source_sha256"]))
    tampered["target_source_sha256"][first_path] = "0" * 64
    with pytest.raises(ValueError, match="JSON evidence"):
        x217.validate_evidence(
            json.dumps(tampered, ensure_ascii=False, indent=2) + "\n",
            x217._render_markdown(audit_result),
            audit_result,
            x217._render_markdown(audit_result),
        )


def test_duplicate_key_in_evidence_is_rejected(audit_result):
    text = json.dumps(audit_result, ensure_ascii=False, indent=2) + "\n"
    text = text.replace('{\n  "schema_version": 1,', '{\n  "schema_version": 1,\n  "schema_version": 1,', 1)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x217.load_json_strict(text)


def test_nonfinite_metric_in_evidence_is_rejected(audit_result):
    text = json.dumps(audit_result, ensure_ascii=False, indent=2) + "\n"
    text = text.replace('"node_hours": 0.0', '"node_hours": NaN', 1)
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        x217.load_json_strict(text)


def test_cli_check_fails_closed_on_tampered_files(tmp_path, monkeypatch, capsys):
    result = x217.run_audit()
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    tampered = json.loads(json.dumps(result))
    tampered["summary"]["x210_false_accepts"] = 0
    json_path.write_text(json.dumps(tampered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(x217._render_markdown(result), encoding="utf-8")
    monkeypatch.setattr(x217, "OUT_JSON", json_path)
    monkeypatch.setattr(x217, "OUT_MD", md_path)
    assert x217.main(["--check"]) == 1
    assert "evidence mismatch" in capsys.readouterr().err
