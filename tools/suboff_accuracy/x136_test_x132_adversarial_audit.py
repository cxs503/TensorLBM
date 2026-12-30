"""Regression tests for the X136 adversarial audit of the X132 evidence gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "x136_under_test", TOOLS_DIR / "x136_x132_adversarial_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
x136 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x136)


@pytest.fixture(scope="module")
def audit():
    return x136.build_audit()


@pytest.fixture
def clean_repo(tmp_path):
    return x136.make_clean_repo(tmp_path / "repo")


def test_baseline_hashes_and_rows_are_reproduced(audit):
    summary = audit["summary"]
    assert summary["n_baseline_source_files"] == 89
    assert summary["n_baseline_hash_matches"] == 89
    assert summary["n_baseline_rows"] == 94
    assert summary["n_baseline_row_matches"] == 94
    assert summary["n_baseline_independent_row_matches"] == 94
    assert summary["max_baseline_relative_error"] == 0.0
    assert summary["max_baseline_independent_relative_error"] <= 1.0e-12
    assert summary["baseline_pass"] is True


def test_baseline_predictions_are_reproduced(audit):
    predictions = audit["baseline"]["predictions"]
    assert predictions["sign_prediction"]["records"] == 59
    assert predictions["sign_prediction"]["violations"] == []
    assert predictions["ladder_prediction"]["records"] == 68
    assert predictions["ladder_prediction"]["violations"] == []
    assert audit["baseline"]["counts_equal"] is True
    assert audit["baseline"]["verdict_counts_equal"] is True
    assert audit["baseline"]["predictions_equal"] is True


@pytest.mark.parametrize("name", x136.BASELINE_MUTATION_NAMES)
def test_x132_baseline_mutation_conclusions_are_reproduced(audit, name):
    row = next(item for item in audit["baseline_mutations"] if item["name"] == name)
    assert row["x21_accepted"] is True
    assert row["x132_rejected"] is True
    assert row["x136_rejected"] is True


def test_clean_control_is_accepted_by_both_repo_gates(clean_repo):
    assert x136.x132.strict_validate_repo(clean_repo) == []
    assert x136.strict_validate_repo(clean_repo) == []


def test_clean_control_is_accepted_by_both_bundle_gates(clean_repo):
    json_path, markdown_path, _ = x136._make_bundle(clean_repo)
    assert x136.x132.strict_validate_bundle(clean_repo, json_path, markdown_path) == []
    assert x136.strict_validate_bundle(clean_repo, json_path, markdown_path) == []


@pytest.mark.parametrize("name", x136.NEW_MUTATION_NAMES)
def test_predeclared_mutation_results_match_independent_replay(audit, name):
    row = next(item for item in audit["mutations"] if item["name"] == name)
    assert row["x132_accepted"] is (name != "re_dict")
    assert row["x136_rejected"] is True
    assert row["x136_error_count"] >= 1


@pytest.mark.parametrize("name", x136.NEW_MUTATION_NAMES)
def test_strict_reference_rejects_each_new_mutation(clean_repo, name):
    x136._mutate_new(clean_repo, name)
    assert x136._reference_errors(clean_repo, name)


def test_summary_records_fifteen_false_accepts_and_sixteen_rejections(audit):
    summary = audit["summary"]
    assert summary["n_new_mutations"] == 16
    assert summary["n_x132_false_accepts"] == 15
    assert summary["n_x136_strict_rejections"] == 16
    assert summary["target_gate_pass"] is False
    assert summary["strict_reference_pass"] is True
    assert summary["clean_control_pass"] is True


def test_findings_are_blocking_and_evidence_bound(audit):
    assert len(audit["findings"]) == 4
    assert all(item["blocking"] is True for item in audit["findings"])
    names = {row["name"] for row in audit["mutations"]}
    for finding in audit["findings"]:
        assert set(finding["evidence"]) <= names


def test_target_identity_is_bound(audit):
    target = audit["target"]
    assert len(target["commit"]) == 40
    int(target["commit"], 16)
    assert len(target["tool_sha256"]) == 64
    assert len(target["evidence_json_sha256"]) == 64
    assert len(target["evidence_markdown_sha256"]) == 64


def test_scope_makes_no_physical_claim(audit):
    assert audit["scope"]["solver_steps"] == 0
    assert audit["scope"]["remote_jobs"] == 0
    assert audit["scope"]["physical_accuracy_claim"] is False


def test_strict_json_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a":1,"a":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x136.load_json_strict(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_loader_rejects_nonfinite_constants(tmp_path, token):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a":' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        x136.load_json_strict(path)


@pytest.mark.parametrize("token", ["1e400", "1e-400"])
def test_strict_json_loader_rejects_unrepresentable_floats(tmp_path, token):
    path = tmp_path / "range.json"
    path.write_text('{"a":' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON float|JSON float underflow"):
        x136.load_json_strict(path)


@pytest.mark.parametrize(
    "value",
    [None, True, 1, "not-a-time", "2026-01-01T00:00:00", "2999-01-01T00:00:00+00:00"],
)
def test_timestamp_validator_rejects_invalid_values(value):
    with pytest.raises((TypeError, ValueError)):
        x136._validate_timestamp(value)


@pytest.mark.parametrize(
    "value",
    ["2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00Z", "2026-01-01T08:00:00+08:00"],
)
def test_timestamp_validator_accepts_timezone_aware_values(value):
    x136._validate_timestamp(value)


def test_numeric_container_escape_is_rejected(clean_repo):
    path = clean_repo / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["configuration"]["reynolds"] = [1.0e7]
    document["result"]["Ct_cv"] = {"value": 0.08}
    x136._write_json(path, document)
    errors = x136.strict_validate_repo(clean_repo)
    assert any("re_declared must be a real JSON number" in error for error in errors)
    assert any("C_T must be a real JSON number" in error for error in errors)


def test_series_context_is_recursively_validated(clean_repo):
    path = clean_repo / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["ct_time_series"][0]["reynolds"] = "bad"
    document["ct_time_series"][0]["tau"] = True
    document["ct_time_series"][0]["y_plus_bounds"] = [5000.0, 30.0]
    x136._write_json(path, document)
    errors = x136.strict_validate_repo(clean_repo)
    assert any("re_declared must be a real JSON number" in error for error in errors)
    assert any("tau must be a real JSON number" in error for error in errors)
    assert any("ordered low to high" in error for error in errors)


def test_bundle_rejects_missing_timestamp(clean_repo):
    json_path, markdown_path, report = x136._make_bundle(clean_repo)
    report.pop("generated_utc")
    x136._write_json(json_path, report)
    markdown_path.write_text(x136.x21.render_markdown(report), encoding="utf-8")
    errors = x136.strict_validate_bundle(clean_repo, json_path, markdown_path)
    assert any("generated_utc" in error for error in errors)


def test_bundle_rejects_bool_int_alias(clean_repo):
    json_path, markdown_path, report = x136._make_bundle(clean_repo)
    report["solver_runs_performed"] = False
    x136._write_json(json_path, report)
    markdown_path.write_text(x136.x21.render_markdown(report), encoding="utf-8")
    errors = x136.strict_validate_bundle(clean_repo, json_path, markdown_path)
    assert any("type bool != int" in error for error in errors)


def test_bundle_rejects_markdown_tamper(clean_repo):
    json_path, markdown_path, _ = x136._make_bundle(clean_repo)
    markdown_path.write_text(markdown_path.read_text(encoding="utf-8") + "tamper\n", encoding="utf-8")
    errors = x136.strict_validate_bundle(clean_repo, json_path, markdown_path)
    assert "Markdown does not match rendered evidence" in errors


def test_check_outputs_returns_one_for_real_target_defect(tmp_path):
    json_path = tmp_path / "audit.json"
    markdown_path = tmp_path / "audit.md"
    x136.build_outputs(json_path=json_path, markdown_path=markdown_path)
    assert x136.check_outputs(json_path=json_path, markdown_path=markdown_path) == 1


def test_render_markdown_contains_key_counts(audit):
    markdown = x136.render_markdown(audit)
    assert "89/89" in markdown
    assert "94/94" in markdown
    assert "15/16" in markdown
    assert "16/16" in markdown
