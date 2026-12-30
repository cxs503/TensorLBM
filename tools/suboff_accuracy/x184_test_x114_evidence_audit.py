"""Tests for the X184 independent audit of the X114 evidence gate."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SPEC = importlib.util.spec_from_file_location(
    "x184_test_module", HERE / "x184_x114_evidence_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
TARGET_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X114_x10_normalization_audit.json"
REPORT_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X184_x114_evidence_audit.json"
MARKDOWN_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X184_x114_evidence_audit.md"


@pytest.fixture(scope="module")
def canonical() -> dict:
    return audit.load_json_strict(TARGET_PATH)


@pytest.fixture(scope="module")
def report() -> dict:
    return audit.load_json_strict(REPORT_PATH)


def test_target_identity_has_no_errors(report: dict) -> None:
    assert report["target"]["identity_errors"] == []
    assert report["target"]["target_commit"] == "9cc31341f678"
    assert report["target"]["target_evidence_sha256"] == audit.EXPECTED_EVIDENCE_SHA256
    assert report["target"]["target_tool_sha256"] == audit.EXPECTED_TOOL_SHA256


def test_target_snapshot_hashes_match_committed_evidence(canonical: dict) -> None:
    assert canonical["sources"] == audit.target_source_hashes()


def test_current_source_drift_is_isolated(report: dict) -> None:
    assert set(report["target"]["current_source_drift"]) == {"production"}


def test_unmodified_old_gate_accepts_canonical_at_target_snapshot(canonical: dict) -> None:
    assert audit.old_errors(canonical) == []


def test_strict_gate_accepts_canonical(canonical: dict) -> None:
    assert audit.validate_strict(canonical) == []


def test_canonical_raw_digest_is_frozen(canonical: dict) -> None:
    assert audit.raw_digest(canonical) == audit.EXPECTED_RAW_SHA256


def test_independent_recomputation_is_within_tolerance(report: dict) -> None:
    assert report["independent_recomputation"]["max_relative_or_scaled_error"] <= 1.0e-12


def test_all_six_stationarity_replays_are_exact(report: dict) -> None:
    runs = report["independent_recomputation"]["per_run"]
    assert len(runs) == 6
    assert all(item["stationarity_exact"] for item in runs.values())


def test_all_six_coefficient_arms_recompute_exactly(report: dict) -> None:
    runs = report["independent_recomputation"]["per_run"]
    assert all(item["ct_series_max_scaled_error"] == 0.0 for item in runs.values())
    assert all(item["normalization_max_scaled_error"] == 0.0 for item in runs.values())


def test_summary_has_expected_counts(report: dict) -> None:
    summary = report["summary"]
    assert summary["n_mutations"] == 16
    assert summary["old_false_accepts"] == 12
    assert summary["strict_rejects"] == 16
    assert summary["n_legal_controls"] == 4
    assert summary["legal_accepts"] == 4
    assert summary["verdict"] == "X114_GATE_FAIL_OPEN_CONFIRMED"


def test_old_false_accept_threshold_is_met(report: dict) -> None:
    assert report["summary"]["old_false_accepts"] >= 10


def test_old_expected_mutation_pattern_matches(report: dict) -> None:
    assert report["summary"]["old_expected_pattern_matched"] is True


def test_no_physical_or_valid_ct_claim(report: dict) -> None:
    assert report["scope"]["solver_runs"] == 0
    assert report["scope"]["remote_jobs"] == 0
    assert report["scope"]["gpu_jobs"] == 0
    assert report["scope"]["physical_accuracy_claim"] is False
    assert report["scope"]["valid_ct_claim"] is False


def test_findings_cover_all_severity_classes(report: dict) -> None:
    findings = report["findings"]
    assert {item["severity"] for item in findings} == {"high", "medium"}
    assert {item["id"] for item in findings} == {
        "X184-F1", "X184-F2", "X184-F3", "X184-F4", "X184-F5"
    }


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_predeclared_mutation_old_and_strict_disposition(canonical: dict, name: str) -> None:
    mutated = audit.apply_mutation(canonical, name)
    old_errors = audit.old_errors(mutated)
    strict_errors = audit.validate_strict(mutated)
    assert (not old_errors) == (name in audit.OLD_EXPECTED_FALSE_ACCEPT)
    assert strict_errors
    assert audit.raw_digest(mutated) != audit.raw_digest(canonical)


@pytest.mark.parametrize("name", ["canonical", "mapping_order_only", "integral_number_format_only", "harmless_extra_top_level_metadata"])
def test_legal_control_is_accepted(canonical: dict, name: str) -> None:
    candidate = audit.legal_controls(canonical)[name]
    assert audit.validate_strict(candidate) == []


def test_coherent_raw_force_rebinding_changes_digest(canonical: dict) -> None:
    mutated = audit.apply_mutation(canonical, "raw_fx_history_rebound")
    assert audit.old_errors(mutated) == []
    assert audit.raw_digest(mutated) != audit.EXPECTED_RAW_SHA256
    assert audit.validate_strict(mutated)


def test_summary_tail_rebinding_is_rejected(canonical: dict) -> None:
    mutated = audit.apply_mutation(canonical, "summary_tail_rebound")
    assert audit.old_errors(mutated) == []
    assert any("not bound to raw tail" in item for item in audit.validate_strict(mutated))


def test_strict_json_loader_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.strict_json_loads('{"a": 1, "a": 2}')


def test_strict_json_loader_rejects_nonfinite_constant() -> None:
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.strict_json_loads('{"a": NaN}')


def test_strict_gate_rejects_malformed_run_without_crashing(canonical: dict) -> None:
    mutated = copy.deepcopy(canonical)
    mutated["runs"][0]["config"]["shape"] = None
    errors = audit.validate_strict(mutated)
    assert errors
    assert any("config.shape" in item for item in errors)


def test_markdown_contains_key_numbers() -> None:
    text = MARKDOWN_PATH.read_text(encoding="utf-8")
    assert "12/16" in text
    assert "16/16" in text
    assert "4/4" in text
    assert "not evaluated" in text
    assert "pending independent review" in text


def test_report_is_strict_json_and_has_no_nonfinite_values(report: dict) -> None:
    assert report["schema"] == audit.SCHEMA
    encoded = json.dumps(report, allow_nan=False)
    assert "NaN" not in encoded
    assert "Infinity" not in encoded
