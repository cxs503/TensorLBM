from __future__ import annotations

import copy
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x221_x217_fractional_scale_boundary_audit as x221
from tools.suboff_accuracy import x226_x221_input_ratio_audit as x226


@pytest.mark.parametrize("case", x226.build_mutations(), ids=lambda case: case["name"])
def test_predeclared_mutation_is_seven_blocks_exactly(case):
    kwargs = case["kwargs"]
    n_sample = kwargs["total_steps"] - kwargs["warmup_steps"]
    n_blocks, bounds, exact_ratio = x226.exact_input_ratio_ftt_blocks(
        n_sample, kwargs["flow_through_time"], kwargs["dt"]
    )
    assert n_blocks == 7
    assert len(bounds) == 7
    assert bounds[-1][1] == math.ceil(7 * exact_ratio)
    assert bounds[-1][1] <= 80
    assert exact_ratio > 10
    assert 8 * exact_ratio > 80
    assert kwargs["flow_through_time"] / kwargs["dt"] == 10.0


@pytest.mark.parametrize("case", x226.build_mutations(), ids=lambda case: case["name"])
def test_x221_false_accepts_predeclared_mutation(case):
    result = x221.check_stationarity_fractional_strict_x221(
        case["values"], **case["kwargs"]
    )
    assert result["stationary"] is True
    assert result["n_blocks"] == 8
    assert result["block_bounds"][-1] == [70, 80]


@pytest.mark.parametrize("case", x226.build_mutations(), ids=lambda case: case["name"])
def test_x226_rejects_predeclared_mutation(case):
    result = x226.check_stationarity_input_ratio_strict_x226(
        case["values"], **case["kwargs"]
    )
    assert result["stationary"] is False
    assert result["n_blocks"] == 7
    assert result["block_bounds"][-1][1] <= 80
    assert result["ci95_pct"] is None
    assert result["input_ratio_validation"]["target_blocks_match"] is False


@pytest.mark.parametrize("case", x226.build_legal_controls(), ids=lambda case: case["name"])
def test_legal_control_remains_stationary(case):
    old = x221.check_stationarity_fractional_strict_x221(
        case["values"], **case["kwargs"]
    )
    new = x226.check_stationarity_input_ratio_strict_x226(
        case["values"], **case["kwargs"]
    )
    assert old["stationary"] is True
    assert new["stationary"] is True
    assert new["input_ratio_validation"]["target_blocks_match"] is True


def test_exact_integer_ratio_has_eight_untruncated_blocks():
    n_blocks, bounds, exact_ratio = x226.exact_input_ratio_ftt_blocks(80, 10.0, 1.0)
    assert n_blocks == 8
    assert exact_ratio == Fraction(10, 1)
    assert bounds == [[10 * index, 10 * (index + 1)] for index in range(8)]


def test_exact_fractional_ratio_has_eight_untruncated_blocks():
    n_blocks, bounds, exact_ratio = x226.exact_input_ratio_ftt_blocks(60, 7.5, 1.0)
    assert n_blocks == 8
    assert exact_ratio == Fraction(15, 2)
    assert bounds[-1] == [53, 60]


@pytest.mark.parametrize(
    "n_samples,flow_through_time,dt",
    [
        (True, 10.0, 1.0),
        (-1, 10.0, 1.0),
        (80, 0.0, 1.0),
        (80, 10.0, 0.0),
        (80, float("nan"), 1.0),
        (80, 10.0, float("inf")),
        (80, 0.5, 1.0),
    ],
)
def test_exact_ratio_rejects_invalid_inputs(n_samples, flow_through_time, dt):
    with pytest.raises(ValueError):
        x226.exact_input_ratio_ftt_blocks(n_samples, flow_through_time, dt)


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
        '{"a": 1.00}',
        '{"a": 0.10000000000000001}',
    ],
)
def test_strict_json_loader_rejects_ambiguous_or_lossy_input(text):
    with pytest.raises(ValueError):
        x226.load_json_strict(text)


def test_strict_json_loader_accepts_canonical_values():
    assert x226.load_json_strict('{"a": 0.0, "b": 0.00125, "c": 2}') == {
        "a": 0.0,
        "b": 1.25e-3,
        "c": 2,
    }


def test_type_strict_comparator_does_not_coerce_bool_int_or_float():
    assert not x226._strict_equal(True, 1)
    assert not x226._strict_equal(False, 0)
    assert not x226._strict_equal(1, 1.0)
    assert x226._strict_equal(1, 1)
    assert x226._strict_equal(1.0, 1.0)


def test_float_comparator_distinguishes_signed_zero():
    assert not x226._strict_equal(-0.0, 0.0)


def test_target_source_hash_mismatch_fails_closed(monkeypatch):
    monkeypatch.setattr(x226, "_sha256_file", lambda _path: "0" * 64)
    with pytest.raises(ValueError, match="target source hash mismatch"):
        x226.verify_target_sources()


def test_zero_series_is_rejected_before_ratio_validation():
    values = np.zeros(100, dtype=np.float64)
    with pytest.raises(ValueError, match="positive"):
        x226.check_stationarity_input_ratio_strict_x226(
            values, total_steps=100, warmup_steps=20, flow_through_time=10.0, dt=1.0
        )


def test_bool_total_steps_is_rejected():
    values = np.full(100, x226.BASE_CT, dtype=np.float64)
    with pytest.raises(ValueError, match="total_steps"):
        x226.check_stationarity_input_ratio_strict_x226(
            values, total_steps=True, warmup_steps=20, flow_through_time=10.0, dt=1.0
        )


def test_audit_summary_matches_preregistered_acceptance():
    result = x226.run_audit()
    assert result["summary"] == {
        "n_mutations": 4,
        "x221_false_accepts": 4,
        "exact_input_ratio_seven_block_counts": 4,
        "x226_rejections": 4,
        "n_legal_controls": 6,
        "x226_legal_control_accepts": 6,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    assert all(result["target_hashes_ok"].values())
    assert result["disposition"] == "REQUEST_CHANGES_TO_X221_INPUT_RATIO_VALIDATION_BEFORE_REUSE"


def test_every_mutation_records_exact_ratio_and_source_hash():
    result = x226.run_audit()
    for row in result["mutations"]:
        assert len(row["series_sha256_le_f64"]) == 64
        assert row["reference"]["float_quotient"] == 10.0
        assert Fraction(row["reference"]["exact_ratio"]) > 10
        assert row["x226"]["input_ratio_validation"]["method"] == (
            "Fraction.from_float(flow_through_time)/Fraction.from_float(dt)"
        )


def test_low_scale_and_float32_controls_are_preserved():
    result = x226.run_audit()
    names = {row["name"]: row for row in result["legal_controls"]}
    assert names["low_scale_integer_10"]["x226"]["stationary"] is True
    assert names["float32_fractional_7p5"]["x226"]["stationary"] is True


def test_cli_check_reproduces_committed_evidence(capsys):
    assert x226.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x221_false_accepts"] == 4
    assert summary["x226_rejections"] == 4
    assert json.loads(x226.OUT_JSON.read_text(encoding="utf-8"))["summary"] == summary


def test_markdown_tampering_is_rejected(tmp_path: Path):
    result = x226.run_audit()
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(x226._render_markdown(result) + "\nUnverified claim appended.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Markdown"):
        x226.validate_files(json_path, markdown_path)


def test_semantically_equivalent_json_formatting_is_accepted(tmp_path: Path):
    result = x226.run_audit()
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(x226._render_markdown(result), encoding="utf-8")
    assert x226.validate_files(json_path, markdown_path) == result


def test_nonfinite_float_cannot_enter_evidence():
    with pytest.raises(ValueError, match="non-finite"):
        x226._jsonable(float("nan"))


def test_write_mode_creates_a_valid_pair(tmp_path: Path, monkeypatch, capsys):
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    monkeypatch.setattr(x226, "OUT_JSON", json_path)
    monkeypatch.setattr(x226, "OUT_MD", markdown_path)
    assert x226.main(["--write"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x226_rejections"] == 4
    assert x226.validate_files(json_path, markdown_path)["summary"] == summary


def test_copy_of_evidence_with_changed_ratio_is_rejected(tmp_path: Path):
    result = copy.deepcopy(x226.run_audit())
    result["mutations"][0]["kwargs"]["dt"] = 1.0
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(x226._render_markdown(result), encoding="utf-8")
    with pytest.raises(ValueError, match="fresh X226 audit"):
        x226.validate_files(json_path, markdown_path)
