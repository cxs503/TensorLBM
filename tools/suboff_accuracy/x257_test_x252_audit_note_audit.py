from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.suboff_accuracy import x257_x252_audit_note_audit as audit

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = ROOT / "docs/suboff_accuracy/X257_x252_audit_note_audit.json"
EVIDENCE = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
INPUTS = EVIDENCE["inputs"]
PREVIOUS = INPUTS["previous"]
RAW_CURRENT = INPUTS["raw_current"]
MUTATION_NAMES = list(audit.MUTATION_NAMES)
CONTROL_NAMES = list(audit.CONTROL_NAMES)


def _mutation(name: str) -> dict:
    return next(row for row in EVIDENCE["mutation_campaign"] if row["name"] == name)


def _control(name: str) -> dict:
    return next(row for row in EVIDENCE["legal_controls"] if row["name"] == name)


def _canonical() -> tuple[dict, dict, dict]:
    previous = copy.deepcopy(PREVIOUS)
    current = copy.deepcopy(RAW_CURRENT)
    merged = audit._safe_merge(previous, current)
    return previous, current, merged


def test_preregistration_hash_is_bound() -> None:
    assert EVIDENCE["prereg_sha256"] == audit._sha256(audit.PREREG)


def test_target_hashes_match_repository() -> None:
    assert EVIDENCE["target"]["source_sha256"] == audit.TARGET_SHA256
    for relative, expected in audit.TARGET_SHA256.items():
        assert audit._sha256(ROOT / relative) == expected


def test_mutation_names_are_exactly_preregistered() -> None:
    assert MUTATION_NAMES == [
        "merged_only_engineering_claim",
        "current_benign_merged_stationarity_claim",
        "current_claim_merged_benign",
        "coherent_accuracy_claim",
        "previous_only_claim",
        "audit_note_object_verdict",
        "audit_note_list_claims",
        "audit_note_unicode_claim",
    ]


def test_control_names_are_exactly_preregistered() -> None:
    assert CONTROL_NAMES == [
        "canonical_safe_merge",
        "json_roundtrip",
        "reordered_keys",
        "runner_carried_prefix",
        "one_then_three_chunks",
        "benign_audit_note",
        "registered_extra_metadata_note",
        "registered_non_physics_note",
        "empty_audit_note",
        "previous_benign_note_only",
        "previous_current_same_benign_note",
    ]


def test_summary_counts_match_raw_rows() -> None:
    summary = EVIDENCE["summary"]
    assert summary["mutation_total"] == 8
    assert summary["x252_false_accepts"] == 5
    assert summary["x252_correct_rejections"] == 3
    assert summary["persisted_output_mutations"] == 6
    assert summary["x257_strict_rejections"] == 8
    assert summary["x257_additional_rejections"] == 5
    assert summary["legal_control_total"] == 11
    assert summary["x252_legal_accepts"] == 11
    assert summary["x257_strict_legal_accepts"] == 11


def test_preregistered_8_of_8_prediction_is_falsified() -> None:
    assert EVIDENCE["prediction_match"] is False
    assert EVIDENCE["prediction"]["x252_false_accepts"] == {
        "match": False,
        "observed": 5,
        "predicted": 8,
    }
    assert EVIDENCE["prediction"]["persisted_output_mutations"]["match"] is True
    assert EVIDENCE["prediction"]["x257_strict_rejections"]["match"] is True
    assert EVIDENCE["prediction"]["x257_legal_accepts"]["match"] is True


def test_resource_counters_are_zero() -> None:
    summary = EVIDENCE["summary"]
    assert summary["solver_steps"] == 0
    assert summary["remote_jobs"] == 0
    assert summary["gpu_jobs"] == 0
    assert summary["node_hours"] == 0.0


def test_saved_evidence_revalidates() -> None:
    assert audit.validate_evidence(EVIDENCE) == []


def test_fresh_evidence_matches_saved_evidence() -> None:
    fresh = audit.build_evidence(copy.deepcopy(INPUTS))
    assert fresh == EVIDENCE


def test_one_click_check_returns_zero() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/suboff_accuracy/x257_x252_audit_note_audit.py"),
            "--check",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"ok": True, "problems": []}


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_each_mutation_is_rejected_by_strict_gate(name: str) -> None:
    row = _mutation(name)
    assert row["strict_rejected"] is True
    assert row["strict_errors"]


@pytest.mark.parametrize("name", CONTROL_NAMES)
def test_each_legal_control_is_accepted(name: str) -> None:
    row = _control(name)
    assert row["x252_accepted"] is True
    assert row["strict_accepted"] is True
    assert row["strict_errors"] == []


def test_x252_false_accept_set_is_exact() -> None:
    accepted = {row["name"] for row in EVIDENCE["mutation_campaign"] if row["x252_accepted"]}
    assert accepted == {
        "coherent_accuracy_claim",
        "previous_only_claim",
        "audit_note_object_verdict",
        "audit_note_list_claims",
        "audit_note_unicode_claim",
    }


def test_x252_correct_rejection_set_is_exact() -> None:
    rejected = {
        row["name"] for row in EVIDENCE["mutation_campaign"] if not row["x252_accepted"]
    }
    assert rejected == {
        "merged_only_engineering_claim",
        "current_benign_merged_stationarity_claim",
        "current_claim_merged_benign",
    }


def test_persisted_claim_set_is_exact() -> None:
    persisted = {
        row["name"]
        for row in EVIDENCE["mutation_campaign"]
        if row["claim_persisted_in_merged"]
    }
    assert persisted == {
        "merged_only_engineering_claim",
        "current_benign_merged_stationarity_claim",
        "coherent_accuracy_claim",
        "audit_note_object_verdict",
        "audit_note_list_claims",
        "audit_note_unicode_claim",
    }


def test_object_note_has_type_errors() -> None:
    errors = _mutation("audit_note_object_verdict")["strict_errors"]
    assert any("current.benchmark_meta.audit_note: must be a string" in item for item in errors)
    assert any("merged.benchmark_meta.audit_note: must be a string" in item for item in errors)


def test_list_note_has_type_errors() -> None:
    errors = _mutation("audit_note_list_claims")["strict_errors"]
    assert any("current.benchmark_meta.audit_note: must be a string" in item for item in errors)
    assert any("merged.benchmark_meta.audit_note: must be a string" in item for item in errors)


def test_previous_only_claim_is_detected() -> None:
    errors = _mutation("previous_only_claim")["strict_errors"]
    assert errors == ["previous.benchmark_meta.audit_note: unregistered value"]


def test_coherent_accuracy_claim_is_detected() -> None:
    errors = _mutation("coherent_accuracy_claim")["strict_errors"]
    assert any("current.benchmark_meta.audit_note: unregistered value" in item for item in errors)
    assert any("merged.benchmark_meta.audit_note: unregistered value" in item for item in errors)


@pytest.mark.parametrize(
    "name",
    [
        "merged_only_engineering_claim",
        "current_benign_merged_stationarity_claim",
        "current_claim_merged_benign",
    ],
)
def test_x235_full_output_binding_already_rejects_mismatches(name: str) -> None:
    row = _mutation(name)
    assert row["x252_accepted"] is False
    assert row["x252_errors"]


@pytest.mark.parametrize("note", sorted(audit.ALLOWED_AUDIT_NOTES))
def test_registered_note_values_are_accepted(note: str) -> None:
    previous, current, merged = _canonical()
    current["benchmark_meta"]["audit_note"] = note
    merged = audit._safe_merge(previous, current)
    assert audit.strict_validate_audit_note(previous, current, merged) == []


def test_unknown_string_note_is_rejected() -> None:
    previous, current, merged = _canonical()
    current["benchmark_meta"]["audit_note"] = "benign but unregistered note"
    merged = audit._safe_merge(previous, current)
    errors = audit.strict_validate_audit_note(previous, current, merged)
    assert errors == [
        "current.benchmark_meta.audit_note: unregistered value",
        "merged.benchmark_meta.audit_note: unregistered value",
    ]


def test_boolean_note_is_rejected() -> None:
    previous, current, merged = _canonical()
    current["benchmark_meta"]["audit_note"] = True
    merged = audit._safe_merge(previous, current)
    errors = audit.strict_validate_audit_note(previous, current, merged)
    assert any("current.benchmark_meta.audit_note: must be a string" in item for item in errors)
    assert any("merged.benchmark_meta.audit_note: must be a string" in item for item in errors)


def test_effective_current_meta_claim_is_rejected() -> None:
    previous, current, merged = _canonical()
    current_meta = copy.deepcopy(current["benchmark_meta"])
    current_meta["audit_note"] = "engineering acceptance: PASS"
    merged, _ = audit.x231.merge_resume_artifacts(previous, current, current_meta)
    errors = audit.strict_validate_audit_note(previous, current, merged, current_meta=current_meta)
    assert any("current_meta.benchmark_meta.audit_note: unregistered value" in item for item in errors)
    assert any("merged.benchmark_meta.audit_note: unregistered value" in item for item in errors)


def test_current_merged_presence_mismatch_is_rejected() -> None:
    previous, current, merged = _canonical()
    merged["benchmark_meta"]["audit_note"] = "legal non-physics metadata"
    errors = audit.strict_validate_audit_note(previous, current, merged)
    assert errors
    assert any("audit_note" in item for item in errors)
