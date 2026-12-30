from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x226_x221_input_ratio_audit as x226
from tools.suboff_accuracy import x233_x226_full_window_trend_audit as x233


@pytest.fixture(scope="module")
def audit_result():
    return x233.run_audit()


@pytest.mark.parametrize("case", x233.build_mutations(), ids=lambda case: case["name"])
def test_mutation_has_eight_blocks_and_symmetric_halves(case):
    kwargs = case["kwargs"]
    result = x226.check_stationarity_input_ratio_strict_x226(
        case["values"], **kwargs
    )
    assert result["n_blocks"] == 8
    assert result["half_window_diff_pct"] == 0.0
    assert result["ci95_pct"] <= 1.0


@pytest.mark.parametrize("case", x233.build_mutations(), ids=lambda case: case["name"])
def test_x226_false_accepts_predeclared_full_window_trend_mutation(case):
    result = x226.check_stationarity_input_ratio_strict_x226(
        case["values"], **case["kwargs"]
    )
    reference = x233.full_window_trend_metrics(
        case["values"], case["kwargs"]["warmup_steps"]
    )
    assert result["stationary"] is True
    assert reference["trend_pct_half_window_reference"] <= 1.0
    assert reference["trend_pct_full_window"] > 1.0


@pytest.mark.parametrize("case", x233.build_mutations(), ids=lambda case: case["name"])
def test_x233_rejects_predeclared_full_window_trend_mutation(case):
    result = x233.check_stationarity_full_window_strict_x233(
        case["values"], **case["kwargs"]
    )
    assert result["x226_stationary"] is True
    assert result["stationary"] is False
    assert result["trend_validation"]["trend_ok"] is False
    assert result["trend_pct"] > 1.0
    assert "Full-window trend" in result["note"]


@pytest.mark.parametrize("case", x233.build_legal_controls(), ids=lambda case: case["name"])
def test_legal_control_remains_stationary(case):
    old = x226.check_stationarity_input_ratio_strict_x226(
        case["values"], **case["kwargs"]
    )
    new = x233.check_stationarity_full_window_strict_x233(
        case["values"], **case["kwargs"]
    )
    assert old["stationary"] is True
    assert new["stationary"] is True
    assert new["trend_validation"]["trend_ok"] is True


@pytest.mark.parametrize("case", x226.build_mutations(), ids=lambda case: case["name"])
def test_prior_x226_block_count_mutation_remains_rejected(case):
    result = x233.check_stationarity_full_window_strict_x233(
        case["values"], **case["kwargs"]
    )
    assert result["stationary"] is False
    assert result["n_blocks"] == 7


@pytest.mark.parametrize("case", x226.build_legal_controls(), ids=lambda case: case["name"])
def test_prior_x226_legal_control_remains_accepted(case):
    result = x233.check_stationarity_full_window_strict_x233(
        case["values"], **case["kwargs"]
    )
    assert result["stationary"] is True


def test_full_trend_exact_boundary_is_accepted():
    case = next(row for row in x233.build_legal_controls() if row["name"] == "full_trend_near_boundary_16")
    result = x233.check_stationarity_full_window_strict_x233(
        case["values"], **case["kwargs"]
    )
    assert result["stationary"] is True
    assert 0.999 < result["trend_pct"] < 1.0


def test_independent_trend_formula_matches_predeclared_ratio():
    case = x233.build_mutations()[0]
    metrics = x233.full_window_trend_metrics(
        case["values"], case["kwargs"]["warmup_steps"]
    )
    assert metrics["trend_window_steps"] == 16
    assert metrics["trend_fit_steps"] == 8
    assert metrics["trend_pct_half_window_reference"] == pytest.approx(0.84)
    assert metrics["trend_pct_full_window"] == pytest.approx(1.68)
    assert metrics["trend_pct_full_window"] == pytest.approx(
        2.0 * metrics["trend_pct_half_window_reference"]
    )


@pytest.mark.parametrize(
    "values,warmup",
    [
        (np.array([0.003142] * 8, dtype=np.float64), 8),
        (np.array([0.003142] * 8, dtype=np.float64), -1),
        (np.array([0.003142] * 8, dtype=np.int64), 4),
        (np.array([0.003142, np.nan, 0.003142, 0.003142], dtype=np.float64), 0),
        (np.array([0.003142, 0.0, 0.003142, 0.003142], dtype=np.float64), 0),
    ],
)
def test_full_window_trend_rejects_invalid_series(values, warmup):
    with pytest.raises(ValueError):
        x233.full_window_trend_metrics(values, warmup)


def test_short_window_fails_closed_without_trend():
    values = np.array([0.003142, 0.003142, 0.003142], dtype=np.float64)
    result = x233.full_window_trend_metrics(values, 0)
    assert result["trend_pct_full_window"] is None
    assert result["trend_ok"] is False


def test_target_source_hash_mismatch_fails_closed(monkeypatch):
    monkeypatch.setattr(x233, "_sha256_file", lambda _path: "0" * 64)
    with pytest.raises(ValueError, match="target source hash mismatch"):
        x233.verify_target_sources()


def test_zero_series_is_rejected_before_trend_validation():
    values = np.zeros(100, dtype=np.float64)
    with pytest.raises(ValueError, match="positive"):
        x233.check_stationarity_full_window_strict_x233(
            values, total_steps=100, warmup_steps=20, flow_through_time=10.0
        )


def test_bool_total_steps_is_rejected():
    values = np.full(100, x233.BASE_CT, dtype=np.float64)
    with pytest.raises(ValueError, match="total_steps"):
        x233.check_stationarity_full_window_strict_x233(
            values, total_steps=True, warmup_steps=20, flow_through_time=10.0
        )


def test_audit_summary_matches_preregistered_acceptance(audit_result):
    assert audit_result["summary"] == {
        "n_mutations": 12,
        "x226_false_accepts": 12,
        "full_window_trend_above_limit": 12,
        "x233_rejections": 12,
        "n_legal_controls": 10,
        "x233_legal_control_accepts": 10,
        "prior_x226_mutations": 4,
        "prior_x226_mutations_rejected": 4,
        "prior_x226_legal_controls": 6,
        "prior_x226_legal_control_accepts": 6,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    assert all(audit_result["target_hashes_ok"].values())
    assert audit_result["disposition"] == "REQUEST_CHANGES_TO_X226_TREND_WINDOW_BEFORE_REUSE"


def test_every_mutation_records_hash_and_full_window_metrics(audit_result):
    for row in audit_result["mutations"]:
        assert len(row["series_sha256_le_f64"]) == 64
        assert row["reference"]["trend_window_steps"] in {16, 24, 32}
        assert row["reference"]["trend_fit_steps"] * 2 == row["reference"]["trend_window_steps"]
        assert row["reference"]["trend_pct_half_window_reference"] <= 1.0
        assert row["reference"]["trend_pct_full_window"] > 1.0
        assert row["x226_false_accept"] is True
        assert row["x233_rejected"] is True


def test_low_scale_float32_and_boundary_controls_are_preserved(audit_result):
    names = {row["name"]: row for row in audit_result["legal_controls"]}
    assert names["low_scale_constant_16"]["x233"]["stationary"] is True
    assert names["low_scale_ramp_16"]["x233"]["stationary"] is True
    assert names["float32_ramp_16"]["x233"]["stationary"] is True
    assert names["full_trend_near_boundary_16"]["x233"]["stationary"] is True


def test_cli_check_reproduces_committed_evidence(capsys):
    assert x233.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x226_false_accepts"] == 12
    assert summary["x233_rejections"] == 12
    assert json.loads(x233.OUT_JSON.read_text(encoding="utf-8"))["summary"] == summary


def test_markdown_tampering_is_rejected(tmp_path: Path):
    result = x233.run_audit()
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(x233._render_markdown(result) + "\nUnverified claim appended.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Markdown"):
        x233.validate_files(json_path, markdown_path)


def test_semantically_equivalent_json_formatting_is_accepted(tmp_path: Path):
    result = x233.run_audit()
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(x233._render_markdown(result), encoding="utf-8")
    assert x233.validate_files(json_path, markdown_path) == result


def test_copy_of_evidence_with_changed_trend_is_rejected(tmp_path: Path):
    result = copy.deepcopy(x233.run_audit())
    result["mutations"][0]["reference"]["trend_pct_full_window"] = 0.5
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(x233._render_markdown(result), encoding="utf-8")
    with pytest.raises(ValueError, match="fresh X233 audit"):
        x233.validate_files(json_path, markdown_path)


def test_nonfinite_float_cannot_enter_evidence():
    with pytest.raises(ValueError, match="non-finite"):
        x233._jsonable(float("nan"))


def test_write_mode_creates_a_valid_pair(tmp_path: Path, monkeypatch, capsys):
    json_path = tmp_path / "evidence.json"
    markdown_path = tmp_path / "evidence.md"
    monkeypatch.setattr(x233, "OUT_JSON", json_path)
    monkeypatch.setattr(x233, "OUT_MD", markdown_path)
    assert x233.main(["--write"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x233_rejections"] == 12
    assert x233.validate_files(json_path, markdown_path)["summary"] == summary
