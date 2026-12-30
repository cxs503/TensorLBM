"""Regression tests for the X154 adversarial audit of X127."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x154_x127_adversarial_audit.py"
SPEC = importlib.util.spec_from_file_location("x154_under_test", TOOL)
x154 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(x154)


@pytest.fixture(scope="module")
def payload():
    return x154.run_audit(ROOT)


def _case(payload, case_id):
    return next(item for item in payload["results"] if item["id"] == case_id)


def test_schema_and_pinned_commit(payload):
    assert payload["schema"] == "suboff-accuracy-x154-x127-adversarial-audit/v1"
    assert payload["reviewed_commit"] == x154.PINNED_X127_COMMIT
    assert len(payload["reviewed_commit"]) == 40


def test_x127_baseline_is_reproduced(payload):
    assert payload["x127_baseline"]["reproduced"] is True
    summary = payload["x127_baseline"]["summary"]
    assert summary["n_invalid_cases"] == 9
    assert summary["n_honest_controls"] == 3
    assert summary["n_x113_false_accept"] == 6
    assert summary["n_x127_invalid_reject"] == 9
    assert summary["n_x127_honest_accept"] == 3


def test_case_counts(payload):
    assert payload["summary"]["n_invalid_cases"] == 10
    assert payload["summary"]["n_honest_controls"] == 4
    assert len(payload["results"]) == 14


def test_x127_false_accepts_all_invalid_cases(payload):
    assert payload["summary"]["n_x127_false_accept"] == 10


def test_strict_gate_rejects_all_invalid_cases(payload):
    assert payload["summary"]["n_x154_invalid_reject"] == 10


def test_strict_gate_accepts_all_honest_controls(payload):
    assert payload["summary"]["n_x154_honest_accept"] == 4


def test_no_crashes(payload):
    assert payload["summary"]["n_crashes"] == 0


def test_audit_thresholds_pass(payload):
    assert payload["summary"]["thresholds_passed"] is True


def test_target_gate_is_not_strict(payload):
    assert payload["summary"]["target_gate_pass"] is False


@pytest.mark.parametrize("case", x154.INVALID_CASES, ids=lambda case: case["id"])
def test_each_invalid_case_is_false_accepted_by_x127(payload, case):
    result = _case(payload, case["id"])
    assert result["expected_valid"] is False
    assert result["x127"]["ok"] is True
    assert result["x127_false_accept"] is True


@pytest.mark.parametrize("case", x154.INVALID_CASES, ids=lambda case: case["id"])
def test_each_invalid_case_is_rejected_by_x154(payload, case):
    result = _case(payload, case["id"])
    assert result["x154"]["ok"] is False
    assert result["x154"]["errors"]


@pytest.mark.parametrize("case", x154.HONEST_CASES, ids=lambda case: case["id"])
def test_each_honest_case_is_accepted_by_x154(payload, case):
    result = _case(payload, case["id"])
    assert result["expected_valid"] is True
    assert result["x154"]["ok"] is True
    assert result["x154_false_reject"] is False


def test_missing_source_commit_has_specific_evidence(payload):
    result = _case(payload, "no_git_missing_source_commit")
    assert result["metadata"]["source_commit_key_present"] is False
    assert any("report.source_commit is required" in error for error in result["x154"]["errors"])


@pytest.mark.parametrize(
    "case_id,expected_fragment",
    [
        ("timestamp_naive", "timezone-aware UTC"),
        ("timestamp_non_utc_offset", "timezone-aware UTC"),
        ("timestamp_date_only", "timezone-aware UTC"),
        ("timestamp_surrounding_whitespace", "surrounding whitespace"),
    ],
)
def test_timestamp_cases_have_specific_evidence(payload, case_id, expected_fragment):
    result = _case(payload, case_id)
    assert any(expected_fragment in error for error in result["x154"]["errors"])


def test_positive_overflow_is_bound_to_nonfinite_json(payload):
    result = _case(payload, "manifest_generated_utc_positive_overflow")
    assert result["metadata"]["python_json_value_is_infinite"] is True
    assert any("strict manifest load" in error for error in result["x154"]["errors"])
    assert any("overflowed to non-finite" in error for error in result["x154"]["errors"])


def test_negative_overflow_is_bound_to_nonfinite_json(payload):
    result = _case(payload, "manifest_source_commit_negative_overflow")
    assert result["metadata"]["python_json_value_is_infinite"] is True
    assert any("strict manifest load" in error for error in result["x154"]["errors"])


@pytest.mark.parametrize(
    "case_id",
    [
        "manifest_input_symlink_escape",
        "report_symlink_escape",
        "markdown_symlink_escape",
    ],
)
def test_symlink_cases_have_boundary_evidence(payload, case_id):
    result = _case(payload, case_id)
    assert result["metadata"]["is_symlink"] is True
    assert result["metadata"]["target_is_outside_archive"] is True
    assert any("symbolic link" in error.lower() or "escapes archive" in error.lower() for error in result["x154"]["errors"])


def test_canonical_z_timestamp_is_accepted(payload):
    result = _case(payload, "canonical_utc_z_timestamp")
    assert result["metadata"]["generated_utc"].endswith("Z")
    assert result["x154"]["ok"] is True


def test_strict_float_parser_rejects_overflow():
    with pytest.raises(x154.NonFiniteJSONError):
        x154._parse_finite_float("1e999")
    with pytest.raises(x154.NonFiniteJSONError):
        x154._parse_finite_float("-1e999")
    assert x154._parse_finite_float("1.25") == 1.25


def test_strict_float_parser_rejects_nonfinite_tokens():
    with pytest.raises(x154.NonFiniteJSONError):
        x154._reject_nonfinite_token("NaN")
    with pytest.raises(x154.NonFiniteJSONError):
        x154._reject_nonfinite_token("Infinity")


@pytest.mark.parametrize(
    "value",
    ["2026-12-29T16:26:29.906949+00:00", "2026-12-29T16:26:29.906949Z"],
)
def test_utc_validator_accepts_canonical_forms(value):
    assert x154._utc_error(value) is None


@pytest.mark.parametrize(
    "value",
    [
        "2026-12-29T16:26:29.906949",
        "2026-12-29T16:26:29.906949+14:00",
        "2026-12-29",
        " 2026-12-29T16:26:29.906949+00:00 ",
        "",
        None,
    ],
)
def test_utc_validator_rejects_invalid_forms(value):
    assert x154._utc_error(value) is not None


def test_safe_relative_rejects_traversal_and_absolute_paths():
    assert x154._safe_relative("docs/suboff_accuracy/X07_throughput_table.json") is True
    assert x154._safe_relative("../outside.json") is False
    assert x154._safe_relative("/outside.json") is False
    assert x154._safe_relative("") is False


def test_pinned_bundle_is_self_contained_and_hash_bound():
    bundle = x154._load_json(ROOT / x154.PINNED_BUNDLE)
    assert bundle["schema"] == "suboff-accuracy-x154-pinned-artifacts/v1"
    assert bundle["pinned_commit"] == x154.PINNED_X127_COMMIT
    assert len(bundle["files"]) == 17
    for relative, entry in bundle["files"].items():
        data = x154._pinned_bytes(ROOT, x154.PINNED_X127_COMMIT, relative)
        assert len(data) == entry["bytes"]
        assert x154._bytes_sha256(data) == entry["sha256"]


def test_reviewed_artifacts_are_hash_bound(payload):
    artifacts = payload["fixture"]["reviewed_artifacts"]
    assert set(artifacts) == {
        x154.X127_TOOL,
        x154.X113_EVIDENCE,
        x154.X62_MANIFEST,
        x154.X07_REPORT,
        x154.X07_MARKDOWN,
    }
    for artifact in artifacts.values():
        assert len(artifact["pinned_sha256"]) == 64
        assert len(artifact["fixture_sha256"]) == 64


def test_scope_has_no_remote_or_solver_work(payload):
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["gpu_jobs"] == 0
    assert payload["resource"]["remote_node_hours"] == 0.0


def test_markdown_render_is_deterministic(payload):
    assert x154.render_markdown(payload) == x154.render_markdown(payload)
    assert "10/10" in x154.render_markdown(payload)
    assert "request changes" in x154.render_markdown(payload)


def test_cli_check_returns_one_for_real_target_defect():
    completed = subprocess.run(
        [sys.executable, str(TOOL), "check", "--source-repo", str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["n_x127_false_accept"] == 10
    assert summary["target_gate_pass"] is False
