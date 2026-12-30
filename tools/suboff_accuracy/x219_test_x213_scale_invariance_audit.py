"""Tests for the X219 scale-invariance audit and repair proposal."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tools.suboff_accuracy import x219_x213_scale_invariance_audit as audit


@pytest.fixture(scope="module")
def audit_result():
    return audit.run_audit()


def test_audit_summary_matches_preregistered_acceptance(audit_result):
    assert audit_result["summary"] == {
        "n_mutations": 12,
        "x213_false_accepts": 12,
        "x59_rejections": 12,
        "x219_strict_rejections": 12,
        "n_legal_controls": 6,
        "legal_controls_accepted": 6,
        "n_normal_scale_negative_controls": 3,
        "normal_scale_negative_rejections": 3,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_target_commit_and_dependency_binding(audit_result):
    assert audit_result["target_commit"] == audit.TARGET_COMMIT
    assert audit_result["dependency_sha256"] == audit.DEPENDENCY_SHA256
    assert audit.PREREG.name in " ".join(audit_result["source_sha256"])
    assert all(len(value) == 64 for value in audit_result["source_sha256"].values())


@pytest.mark.parametrize("row", audit._mutation_cases(), ids=lambda row: row["name"])
def test_each_predeclared_mutation_is_a_false_accept_and_strict_rejection(row):
    old = audit._outcome(audit.x213.check_stationarity_strict_x213, row["values"], row["kwargs"])
    reference = audit._x59_outcome(row["values"], row["kwargs"])
    strict = audit._outcome(audit.check_stationarity_strict_x219, row["values"], row["kwargs"])
    assert old["status"] == reference["status"] == strict["status"] == "returned"
    assert old["stationary"] is True
    assert reference["stationary"] is False
    assert strict["stationary"] is False


@pytest.mark.parametrize("row", audit._legal_controls(), ids=lambda row: row["name"])
def test_legal_controls_keep_the_canonical_stationary_verdict(row):
    old = audit._outcome(audit.x213.check_stationarity_strict_x213, row["values"], row["kwargs"])
    strict = audit._outcome(audit.check_stationarity_strict_x219, row["values"], row["kwargs"])
    assert old["status"] == strict["status"] == "returned"
    assert old["stationary"] is True
    assert strict["stationary"] is True


@pytest.mark.parametrize("row", audit._normal_scale_negative_controls(), ids=lambda row: row["name"])
def test_normal_scale_nonstationary_controls_remain_rejected(row):
    old = audit._outcome(audit.x213.check_stationarity_strict_x213, row["values"], row["kwargs"])
    reference = audit._x59_outcome(row["values"], row["kwargs"])
    strict = audit._outcome(audit.check_stationarity_strict_x219, row["values"], row["kwargs"])
    assert old["stationary"] is False
    assert reference["stationary"] is False
    assert strict["stationary"] is False


@pytest.mark.parametrize("pattern_name", audit.PATTERNS)
def test_strict_metrics_are_invariant_across_four_scales(pattern_name):
    rows = [row for row in audit._mutation_cases() if row["pattern"] == pattern_name]
    metrics = []
    for row in rows:
        result = audit.check_stationarity_strict_x219(row["values"], **row["kwargs"])
        assert result["scale_normalization"]["normalized_max"] == 1.0
        metrics.append(result["ci95_pct"])
    assert max(metrics) - min(metrics) <= 1.0e-12


@pytest.mark.parametrize(
    "name,transform,overrides",
    [
        ("masked", lambda v: np.ma.array(v, mask=np.arange(len(v)) % 7 == 0), {}),
        ("nan", lambda v: np.where(np.arange(len(v)) == 10, np.nan, v), {}),
        ("infinity", lambda v: np.where(np.arange(len(v)) == 10, np.inf, v), {}),
        ("negative", lambda v: -v, {}),
        ("zero", lambda v: np.zeros_like(v), {}),
        ("integer", lambda v: np.ones(len(v), dtype=np.int64), {}),
        ("two_dimensional", lambda v: v.reshape(-1, 1), {}),
        ("short_series", lambda v: v[:-1], {}),
        ("bool_dt", lambda v: v, {"dt": True}),
        ("substep_ftt", lambda v: v, {"flow_through_time": 0.1}),
        ("relaxed_ci", lambda v: v, {"ci_threshold_pct": 2.0}),
        ("small_window", lambda v: v, {"min_window_fraction": 0.1}),
    ],
)
def test_x219_preserves_x213_invalid_input_rejection(name, transform, overrides):
    values, kwargs = audit._low_noise_case(), audit._kwargs(audit._low_noise_case())
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        audit.check_stationarity_strict_x219(transform(values), **kwargs)


def test_dependency_identity_drift_is_rejected(monkeypatch):
    monkeypatch.setitem(audit.DEPENDENCY_SHA256, next(iter(audit.DEPENDENCY_SHA256)), "0" * 64)
    with pytest.raises(ValueError, match="dependency identity mismatch"):
        audit._verify_dependency_identity()


def test_strict_json_loader_rejects_ambiguous_or_nonfinite_values():
    for text in ('{"a": 1, "a": 1}', '{"a": NaN}', '{"a": Infinity}', '{"a": 1e999}'):
        with pytest.raises(audit.StrictJSONError):
            audit.load_json_strict(text)


def test_strict_equality_distinguishes_bool_int_and_float():
    assert not audit._strict_equal(True, 1)
    assert not audit._strict_equal(1, 1.0)
    assert audit._strict_equal({"a": [1, 2.0]}, {"a": [1, 2.0]})


def test_markdown_contains_key_numbers_and_disposition(audit_result):
    text = audit._render_markdown(audit_result)
    assert "12/12" in text
    assert "6/6" in text
    assert "REQUEST_CHANGES_TO_X213_SCALE_GUARDS_BEFORE_REUSE" in text
    assert "No solver step" in " ".join(audit_result["checks_not_run"])


def test_evidence_json_is_strict_and_has_no_nonfinite_tokens():
    text = audit.OUT_JSON.read_text(encoding="utf-8")
    data = audit.load_json_strict(text)
    assert data["summary"]["x213_false_accepts"] == 12
    assert data["summary"]["x219_strict_rejections"] == 12


def test_cli_check_reproduces_committed_evidence(capsys):
    assert audit.main(["--check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["x213_false_accepts"] == 12
    assert payload["x219_strict_rejections"] == 12


def test_cli_selftest_does_not_write(capsys):
    assert audit.main(["--selftest"]) == 0
    assert json.loads(capsys.readouterr().out)["legal_controls_accepted"] == 6


def test_cli_check_rejects_json_summary_tampering():
    data = audit.load_json_strict(audit.OUT_JSON.read_text(encoding="utf-8"))
    data["summary"]["x213_false_accepts"] = 11
    with tempfile.TemporaryDirectory() as directory:
        json_path = Path(directory) / "evidence.json"
        markdown_path = Path(directory) / "evidence.md"
        json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        markdown_path.write_text(audit.OUT_MD.read_text(encoding="utf-8"), encoding="utf-8")
        with patch.object(audit, "OUT_JSON", json_path), patch.object(audit, "OUT_MD", markdown_path):
            assert audit.main(["--check"]) == 1


def test_cli_check_rejects_markdown_tampering():
    with tempfile.TemporaryDirectory() as directory:
        json_path = Path(directory) / "evidence.json"
        markdown_path = Path(directory) / "evidence.md"
        json_path.write_text(audit.OUT_JSON.read_text(encoding="utf-8"), encoding="utf-8")
        markdown_path.write_text(audit.OUT_MD.read_text(encoding="utf-8") + "\ntampered\n", encoding="utf-8")
        with patch.object(audit, "OUT_JSON", json_path), patch.object(audit, "OUT_MD", markdown_path):
            assert audit.main(["--check"]) == 1


def test_no_solver_or_remote_work_is_claimed(audit_result):
    summary = audit_result["summary"]
    assert summary["solver_steps"] == 0
    assert summary["remote_jobs"] == 0
    assert summary["gpu_jobs"] == 0
    assert summary["node_hours"] == 0.0


def test_audit_artifacts_are_within_size_limit():
    for path in (audit.OUT_JSON, audit.OUT_MD, audit.PREREG):
        assert path.stat().st_size <= 5 * 1024 * 1024
        assert isinstance(path, Path)
