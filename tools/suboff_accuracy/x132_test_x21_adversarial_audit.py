#!/usr/bin/env python3
"""Tests for the X132 independent audit of X21."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import x132_x21_adversarial_audit as x132  # noqa: E402


@pytest.fixture(scope="module")
def audit():
    return x132.build_audit()


@pytest.fixture()
def clean_repo(tmp_path):
    return x132.make_clean_repo(tmp_path / "repo")


def test_baseline_reproduces_all_rows_and_predictions(audit):
    summary = audit["summary"]
    assert summary["n_inputs"] == 89
    assert summary["n_baseline_rows"] == 94
    assert summary["n_baseline_row_matches"] == 94
    assert summary["max_baseline_relative_error"] <= 1.0e-12
    assert summary["committed_evidence_matches"] is True
    assert audit["baseline"]["predictions"] == {
        "sign_records": 59,
        "sign_violations": 0,
        "ladder_records": 68,
        "ladder_violations": 0,
    }


def test_target_commit_snapshot_reproduces_committed_rows(audit):
    snapshot = audit["target_snapshot"]
    assert snapshot["n_archived_files"] == 91
    assert snapshot["n_source_files"] == 89
    assert snapshot["n_row_matches"] == 94
    assert snapshot["fresh_rows_equal"] is True
    assert snapshot["fresh_counts_equal"] is True
    assert snapshot["fresh_verdict_counts_equal"] is True
    assert snapshot["fresh_predictions_equal"] is True


def test_source_hash_manifest_is_complete(audit):
    hashes = audit["baseline"]["source_hashes"]
    assert len(hashes) == 89
    assert all(len(value) == 64 and int(value, 16) >= 0 for value in hashes.values())
    assert audit["target_snapshot"]["current_identical_source_files"] == 88
    assert audit["target_snapshot"]["current_changed_source_files"] == [
        "benchmarks/LBM-SUBOFF-BENCH/results.json"
    ]


def test_clean_control_passes_strict_gate(clean_repo):
    assert x132.strict_validate_repo(clean_repo) == []
    report = x132.x21.build_report(clean_repo)
    assert len(report["rows"]) == 2


@pytest.mark.parametrize("name", x132.MUTATION_NAMES)
def test_each_predeclared_mutation_is_false_accept_and_strict_reject(audit, name):
    row = next(item for item in audit["mutations"] if item["name"] == name)
    assert row["target_accepted"] is True
    assert row["strict_rejected"] is True
    assert row["strict_error_count"] >= 1


@pytest.mark.parametrize("name", x132.NUMERIC_EDGE_NAMES)
def test_each_numeric_edge_is_real_and_reference_handled(audit, name):
    row = next(item for item in audit["numeric_edges"] if item["name"] == name)
    assert row["target_defect"] is True
    assert row["reference_handled"] is True


def test_strict_repo_validator_accepts_clean_control(clean_repo):
    assert x132.strict_validate_repo(clean_repo) == []


@pytest.mark.parametrize("name", x132.MUTATION_NAMES)
def test_strict_repo_validator_rejects_each_source_mutation(clean_repo, name):
    x132._mutate_source(clean_repo, name)
    assert x132.strict_validate_repo(clean_repo)


def test_strict_bundle_validator_accepts_clean_outputs(clean_repo, tmp_path):
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    report = x132.x21.build_report(clean_repo)
    json_path.write_text(json.dumps(report), encoding="utf-8")
    md_path.write_text(x132.x21.render_markdown(report), encoding="utf-8")
    assert x132.strict_validate_bundle(clean_repo, json_path, md_path) == []


def test_strict_bundle_validator_rejects_bool_int_alias(clean_repo, tmp_path):
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    report = x132.x21.build_report(clean_repo)
    report["solver_runs_performed"] = False
    json_path.write_text(json.dumps(report), encoding="utf-8")
    md_path.write_text(x132.x21.render_markdown(report), encoding="utf-8")
    errors = x132.strict_validate_bundle(clean_repo, json_path, md_path)
    assert any("type bool != int" in error for error in errors)


def test_strict_bundle_validator_rejects_duplicate_saved_key(clean_repo, tmp_path):
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    report = x132.x21.build_report(clean_repo)
    text = json.dumps(report)
    text = text.replace('"solver_runs_performed": 0', '"solver_runs_performed": 1, "solver_runs_performed": 0', 1)
    json_path.write_text(text, encoding="utf-8")
    md_path.write_text(x132.x21.render_markdown(report), encoding="utf-8")
    errors = x132.strict_validate_bundle(clean_repo, json_path, md_path)
    assert any("duplicate JSON key" in error for error in errors)


def test_strict_bundle_validator_rejects_markdown_tamper(clean_repo, tmp_path):
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    report = x132.x21.build_report(clean_repo)
    json_path.write_text(json.dumps(report), encoding="utf-8")
    md_path.write_text(x132.x21.render_markdown(report) + "tamper\n", encoding="utf-8")
    assert "Markdown does not match rendered evidence" in x132.strict_validate_bundle(
        clean_repo, json_path, md_path
    )


def test_strict_json_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a":1,"a":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x132.load_json_strict(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_loader_rejects_nonfinite_constants(tmp_path, token):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a":' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        x132.load_json_strict(path)


@pytest.mark.parametrize("token", ["1e400", "1e-400"])
def test_strict_json_loader_rejects_unrepresentable_floats(tmp_path, token):
    path = tmp_path / "range.json"
    path.write_text('{"a":' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="finite range"):
        x132.load_json_strict(path)


def test_reference_friction_line_matches_target_on_valid_values():
    for reynolds in (1.0e3, 1.0e5, 1.1647e7, 3.5e7):
        assert x132.reference_cf(reynolds) == pytest.approx(x132.x21.ittc1957_cf(reynolds), rel=1.0e-14)
        assert x132.reference_total_line(reynolds) == pytest.approx(
            x132.x21.total_line(reynolds), rel=1.0e-14
        )


def test_reference_series_allows_negative_samples():
    summary = x132.reference_series_summary([-0.01, 0.0, 0.02])
    assert summary["count"] == 3
    assert summary["mean"] == pytest.approx(math.fsum([-0.01, 0.0, 0.02]) / 3.0)
    assert summary["min"] == -0.01
    assert summary["max"] == 0.02


def test_reference_series_rejects_overflow():
    with pytest.raises(ValueError, match="overflows"):
        x132.reference_series_summary([1.0e308, 1.0e308])


def test_reference_positive_float_rejects_invalid_values():
    for value in (True, "1.0", float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises((TypeError, ValueError)):
            x132.reference_positive_float("value", value)


def test_reference_positive_float_rejects_huge_integer_with_value_error():
    with pytest.raises(ValueError, match="finite float range"):
        x132.reference_positive_float("value", 10**1000)


def test_tree_comparison_is_type_sensitive():
    assert x132._tree_errors(False, 0)
    assert x132._tree_errors(1, 1.0)
    assert x132._tree_errors({"a": [1.0]}, {"a": [1.0]}) == []


def test_row_value_comparison_allows_json_number_width_but_not_bool():
    errors: list[str] = []
    max_error = [0.0]
    x132._compare_value(1, 1.0, "value", errors, max_error)
    assert errors == []
    x132._compare_value(True, 1, "value", errors, max_error)
    assert errors and "type bool != int" in errors[0]


def test_audit_is_deterministic(audit):
    again = x132.build_audit()
    assert again == audit


def test_markdown_renders_without_placeholder(audit):
    text = x132.render_markdown(audit)
    assert "94/94" in text
    assert "16/16" in text
    assert "11/11" in text
    assert "TODO" not in text


def test_disposition_requests_changes(audit):
    assert audit["summary"]["target_gate_pass"] is False
    assert audit["summary"]["strict_reference_pass"] is True
    assert audit["disposition"] == "request_changes_to_X21_before_use_as_a_strict_evidence_gate"
