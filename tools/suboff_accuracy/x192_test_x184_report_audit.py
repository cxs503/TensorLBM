from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "x192_test_module", HERE / "x192_x184_report_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def canonical() -> dict:
    return audit.load_json_strict(audit.TARGET_REPORT)


@pytest.fixture(scope="module")
def fresh() -> dict:
    return audit._load_target_module().run_audit()


def test_target_hashes_match_frozen_identities(canonical: dict) -> None:
    assert audit._sha256_bytes(audit.TARGET_REPORT.read_bytes()) == audit.EXPECTED_REPORT_SHA256
    assert audit._sha256_bytes(audit.TARGET_TOOL.read_bytes()) == audit.EXPECTED_TOOL_SHA256
    assert audit.semantic_digest(canonical) == audit.EXPECTED_SEMANTIC_SHA256


def test_old_gate_accepts_canonical(canonical: dict, fresh: dict) -> None:
    assert audit.old_check_errors(canonical, fresh) == []


def test_strict_gate_accepts_canonical(canonical: dict) -> None:
    assert audit.validate_strict(canonical, canonical) == []


def test_independent_checks_pass(canonical: dict) -> None:
    result = audit.independent_checks(canonical)
    assert result["passed"] is True
    assert result["errors"] == []


def test_replay_matches_all_semantic_leaves(canonical: dict, fresh: dict) -> None:
    error = audit.max_absolute_difference(audit.semantic_payload(canonical), audit.semantic_payload(fresh))
    assert error <= 1.0e-12


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_predeclared_mutation_is_old_false_accept_and_strict_reject(
    canonical: dict, fresh: dict, name: str
) -> None:
    mutated = audit.apply_mutation(canonical, name)
    assert audit.old_check_errors(mutated, fresh) == []
    assert audit.validate_strict(mutated, canonical)


@pytest.mark.parametrize("name", ["canonical", "mapping_order_only", "integral_number_format_only", "generated_at_refresh"])
def test_legal_control_is_accepted(canonical: dict, name: str) -> None:
    candidate = audit.legal_controls(canonical)[name]
    assert audit.validate_strict(candidate, canonical) == []


def test_summary_arithmetic_is_independently_recomputed(canonical: dict) -> None:
    campaign = canonical["mutation_campaign"]
    controls = canonical["legal_controls"]
    summary = canonical["summary"]
    assert sum(bool(item["old_accepted"]) for item in campaign) == summary["old_false_accepts"] == 12
    assert sum(bool(item["strict_rejected"]) for item in campaign) == summary["strict_rejects"] == 16
    assert sum(bool(item["accepted"]) for item in controls.values()) == summary["legal_accepts"] == 4


def test_strict_json_loader_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.strict_json_loads('{"a": 1, "a": 2}')


def test_strict_json_loader_rejects_nonfinite_constant() -> None:
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.strict_json_loads('{"a": NaN}')


def test_strict_gate_rejects_non_utc_timestamp(canonical: dict) -> None:
    mutated = copy.deepcopy(canonical)
    mutated["generated_at"] = "2026-12-30T12:00:00+01:00"
    assert any("generated_at" in item for item in audit.validate_strict(mutated, canonical))


def test_strict_gate_rejects_missing_timestamp(canonical: dict) -> None:
    mutated = copy.deepcopy(canonical)
    mutated.pop("generated_at")
    assert any("generated_at" in item for item in audit.validate_strict(mutated, canonical))


def test_strict_gate_rejects_extra_top_level_claim(canonical: dict) -> None:
    mutated = copy.deepcopy(canonical)
    mutated["engineering_acceptance"] = "PASS"
    errors = audit.validate_strict(mutated, canonical)
    assert any("top-level key set" in item for item in errors)
    assert any("semantic digest" in item for item in errors)


def test_strict_gate_rejects_malformed_candidate_without_crashing(canonical: dict) -> None:
    assert audit.validate_strict(None, canonical)
    assert audit.validate_strict([], canonical)


def test_old_gate_ignores_target_and_findings(canonical: dict, fresh: dict) -> None:
    mutated = audit.apply_mutation(canonical, "target_commit_rebound")
    mutated = audit.apply_mutation(mutated, "finding_severity_downgraded")
    assert audit.old_check_errors(mutated, fresh) == []
    assert audit.validate_strict(mutated, canonical)


def test_report_is_strict_json_and_finite() -> None:
    report = audit.load_json_strict(audit.REPORT_PATH)
    encoded = json.dumps(report, allow_nan=False)
    assert "NaN" not in encoded
    assert "Infinity" not in encoded
    assert report["schema"] == audit.SCHEMA


def test_markdown_contains_key_numbers() -> None:
    text = audit.MARKDOWN_PATH.read_text(encoding="utf-8")
    assert "12/12" in text
    assert "4/4" in text
    assert "not evaluated" in text
    assert "pending independent review" in text


def test_stored_audit_report_validator_accepts_fresh_replay() -> None:
    stored = audit.load_json_strict(audit.REPORT_PATH)
    fresh = audit.run_audit()
    assert audit.validate_audit_report(stored, fresh) == []


def test_stored_audit_report_validator_rejects_status_tamper() -> None:
    stored = audit.load_json_strict(audit.REPORT_PATH)
    fresh = audit.run_audit()
    stored["status"] = "validated"
    assert audit.validate_audit_report(stored, fresh)


def test_stored_audit_report_validator_rejects_extra_key() -> None:
    stored = audit.load_json_strict(audit.REPORT_PATH)
    fresh = audit.run_audit()
    stored["extra"] = True
    assert audit.validate_audit_report(stored, fresh)


def test_actual_old_gate_cli_replay_accepted_all_mutations() -> None:
    replay = audit.load_json_strict(audit.CLI_REPLAY_PATH)
    assert replay["summary"] == {"n_mutations": 12, "accepted": 12, "rejected": 0}
    assert all(item["exit_code"] == 0 and item["accepted"] is True for item in replay["results"])
