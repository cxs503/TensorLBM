from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x214_x207_payload_audit as audit


@pytest.fixture(scope="module")
def canonical():
    return audit.strict_load(audit.CANONICAL_PATH)


@pytest.fixture(scope="module")
def payload():
    return audit.run_audit()


def test_old_and_strict_gates_accept_canonical(canonical):
    assert audit._old_validate(canonical) == []
    assert audit.strict_validate_payload(canonical) == []


@pytest.mark.parametrize("mutation_id,description", audit.MUTATIONS)
def test_predeclared_mutation_is_false_accept(mutation_id, description, canonical):
    mutated = audit._mutate_payload(canonical, mutation_id)
    old_errors = audit._old_validate(mutated)
    strict_errors = audit.strict_validate_payload(mutated)
    assert old_errors == [], f"old X207 gate did not falsely accept {mutation_id}: {old_errors}"
    assert strict_errors, f"strict X214 gate did not reject {mutation_id}"


@pytest.mark.parametrize("control_id,description", audit.LEGAL_CONTROLS)
def test_legal_control_is_accepted_by_both_gates(control_id, description, canonical):
    controlled = audit._legal_control(canonical, control_id)
    assert audit._old_validate(controlled) == []
    assert audit.strict_validate_payload(controlled) == []


def test_mutation_summary_meets_preregistered_threshold(payload):
    summary = payload["mutation_replay"]["summary"]
    assert summary["n_mutations"] == 16
    assert summary["old_false_accepts"] >= 14
    assert summary["strict_rejections"] == 16
    assert summary["n_legal_controls"] == 6
    assert summary["old_legal_accepts"] == 6
    assert summary["strict_legal_accepts"] == 6


def test_canonical_gate_errors_are_empty(payload):
    replay = payload["mutation_replay"]
    assert replay["old_canonical_errors"] == []
    assert replay["strict_canonical_errors"] == []


@pytest.mark.parametrize(
    "text,match",
    [
        ('{"a": 1, "a": 2}', "duplicate JSON key"),
        ('{"a": NaN}', "non-finite"),
        ('{"a": Infinity}', "non-finite"),
        ('{"a": -Infinity}', "non-finite"),
    ],
)
def test_strict_loader_rejects_ambiguous_json(text, match):
    with pytest.raises(audit.AuditError, match=match):
        audit.strict_load_text(text)


def test_strict_loader_accepts_normal_json():
    assert audit.strict_load_text('{"a": [1, true, null]}') == {"a": [1, True, None]}


def test_typed_equality_rejects_bool_int_alias():
    assert not audit._typed_equal(True, 1)


def test_typed_equality_rejects_int_float_alias():
    assert not audit._typed_equal(1, 1.0)


def test_semantic_hash_ignores_top_level_timestamp(canonical):
    controlled = audit._legal_control(canonical, "top_level_created_utc")
    assert audit._semantic_hash(controlled) == audit._semantic_hash(canonical)


@pytest.mark.parametrize("control_id", ["parity_L20_wall_s", "parity_L30_wall_s", "resources_parity_wall_s"])
def test_semantic_hash_ignores_positive_wall_times(control_id, canonical):
    controlled = audit._legal_control(canonical, control_id)
    assert audit._semantic_hash(controlled) == audit._semantic_hash(canonical)


def test_semantic_hash_detects_source_commit_change(canonical):
    mutated = audit._mutate_payload(canonical, "parity_source_commit")
    assert audit._semantic_hash(mutated) != audit._semantic_hash(canonical)


def test_strict_gate_rejects_nonfinite_metric(canonical):
    mutated = copy.deepcopy(canonical)
    mutated["parity"]["L20"]["parity"]["max_abs_force_difference"] = math.inf
    assert "parity:L20:metric:max_abs_force_difference" in audit.strict_validate_payload(mutated)


@pytest.mark.parametrize("bad", [None, [], {"schema": audit.x207.SCHEMA}])
def test_strict_gate_fails_closed_on_malformed_payload(bad):
    errors = audit.strict_validate_payload(bad)
    assert errors


def test_validate_audit_evidence_accepts_generated_payload(payload):
    assert audit.validate_audit_evidence(payload) == []


def test_validate_audit_evidence_rejects_tampered_summary(payload):
    tampered = copy.deepcopy(payload)
    tampered["mutation_replay"]["summary"]["old_false_accepts"] = 0
    assert "mutation_summary" in audit.validate_audit_evidence(tampered)


def test_validate_audit_evidence_rejects_tampered_source_hash(payload):
    tampered = copy.deepcopy(payload)
    tampered["source_sha256"]["x207_audit_tool"] = "0" * 64
    assert "source_sha256:x207" in audit.validate_audit_evidence(tampered)


def test_validate_audit_evidence_rejects_remote_resource_claim(payload):
    tampered = copy.deepcopy(payload)
    tampered["resources"]["remote_jobs"] = 1
    assert "resources" in audit.validate_audit_evidence(tampered)


def test_validate_audit_evidence_rejects_tampered_mutation_row(payload):
    tampered = copy.deepcopy(payload)
    tampered["mutation_replay"]["mutations"][0]["strict_accepted"] = True
    assert "mutation_rows" in audit.validate_audit_evidence(tampered)


def test_cli_check_returns_zero(payload, tmp_path: Path):
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    assert audit.main(["--check", "--out", str(path)]) == 0


def test_markdown_contains_measured_mutation_count(payload):
    text = audit._markdown(payload)
    assert "16/16" in text
    assert "6/6" in text
    assert "request changes" in text
    assert "未定常" in text


def test_target_source_hash_is_bound(payload):
    expected = audit._sha256_file(audit._REPO_ROOT / "tools/suboff_accuracy/x207_audit_x200.py")
    assert payload["source_sha256"]["x207_audit_tool"] == expected


def test_audit_makes_no_physical_claim(payload):
    assert payload["resources"]["solver_steps"] == 0
    assert payload["resources"]["remote_jobs"] == 0
    assert payload["resources"]["gpu_jobs"] == 0
    assert payload["resources"]["node_hours"] == 0.0
    assert "no solver steps or experimental accuracy claim" in payload["scope"]


def test_canonical_file_hash_is_bound(payload):
    assert payload["canonical_artifact"]["file_sha256"] == audit.CANONICAL_FILE_SHA256
    assert payload["canonical_artifact"]["semantic_sha256"] == audit.CANONICAL_SEMANTIC_SHA256


def test_all_mutation_rows_have_strict_rejection_evidence(payload):
    rows = payload["mutation_replay"]["mutations"]
    assert len(rows) == 16
    assert all(row["strict_errors"] for row in rows)
    assert all(row["old_errors"] == [] for row in rows)


def test_all_legal_control_rows_have_empty_errors(payload):
    rows = payload["mutation_replay"]["legal_controls"]
    assert len(rows) == 6
    assert all(row["old_errors"] == [] and row["strict_errors"] == [] for row in rows)
