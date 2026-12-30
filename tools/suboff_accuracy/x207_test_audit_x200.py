from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x207_audit_x200 as audit


@pytest.fixture(scope="module")
def canonical():
    return json.loads(audit.CANONICAL_EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def payload():
    return audit.run_audit()


def test_old_and_strict_gates_accept_canonical(payload):
    replay = payload["mutation_replay"]
    assert replay["old_canonical_errors"] == []
    assert replay["strict_canonical_errors"] == []
    assert replay["canonical_semantic_sha256"] == audit.CANONICAL_SEMANTIC_SHA256


@pytest.mark.parametrize("mutation_id,description", audit.MUTATIONS)
def test_predeclared_mutation_is_false_accept(mutation_id, description, canonical):
    mutated = audit._mutate_evidence(canonical, mutation_id)
    old_errors = audit.x200.validate_evidence(mutated)
    strict_errors = audit.strict_validate_evidence(mutated)
    assert old_errors == [], f"old X200 gate did not falsely accept {mutation_id}: {old_errors}"
    assert strict_errors, f"strict X207 gate did not reject {mutation_id}"


@pytest.mark.parametrize("control_id,description", audit.LEGAL_CONTROLS)
def test_legal_control_is_accepted_by_both_gates(control_id, description, canonical):
    controlled = audit._legal_control(canonical, control_id)
    assert audit.x200.validate_evidence(controlled) == []
    assert audit.strict_validate_evidence(controlled) == []


def test_mutation_summary_meets_preregistered_threshold(payload):
    summary = payload["mutation_replay"]["summary"]
    assert summary["n_mutations"] == 16
    assert summary["old_false_accepts"] >= 12
    assert summary["strict_rejections"] == 16
    assert summary["n_legal_controls"] == 6
    assert summary["old_legal_accepts"] == 6
    assert summary["strict_legal_accepts"] == 6


@pytest.mark.parametrize("key,expected_L", (("L20", 20.0), ("L30", 30.0)))
def test_production_link_set_matches_local_link_set(payload, key, expected_L):
    case = payload["parity"][key]
    assert case["L"] == expected_L
    assert case["link_comparison"]["local_link_count"] > 0
    assert case["link_comparison"]["production_link_count"] > 0
    assert case["link_comparison"]["symmetric_difference"] == 0
    assert case["link_comparison"]["q_mismatch_count"] == 0
    assert case["link_comparison"]["link_set_identical"] is True


@pytest.mark.parametrize("key", ("L20", "L30"))
def test_production_parity_is_within_preregistered_tolerance(payload, key):
    metrics = payload["parity"][key]["parity"]
    assert metrics["compared_population_entries"] > 0
    assert metrics["max_abs_population_difference"] <= 1.0e-5
    assert metrics["max_relative_population_difference_abs_floor_1e-6"] <= 1.0e-5
    assert math.isfinite(metrics["max_abs_force_difference"])
    assert math.isfinite(metrics["max_abs_C_T_difference"])


@pytest.mark.parametrize("key", ("L20", "L30"))
def test_parity_case_has_no_physical_or_stationarity_claim(payload, key):
    case = payload["parity"][key]
    assert case["physical_C_T_claim"] is False
    assert case["stationarity"]["stationary"] is False
    assert case["stationarity"]["label"] == "未定常"
    assert case["parameters"]["complete_flow_through_blocks"] == 0
    assert case["reference_note"]


def test_validate_audit_accepts_canonical_audit(payload):
    assert audit.validate_audit(payload) == []


def test_validate_audit_rejects_tampered_summary(payload):
    tampered = copy.deepcopy(payload)
    tampered["mutation_replay"]["summary"]["old_false_accepts"] = 0
    assert "mutation_summary:old_false_accepts_lt_12" in audit.validate_audit(tampered)


def test_validate_audit_rejects_tampered_parity(payload):
    tampered = copy.deepcopy(payload)
    tampered["parity"]["L20"]["parity"]["max_abs_population_difference"] = 1.0
    assert "L20:max_abs_population_difference" in audit.validate_audit(tampered)


def test_validate_audit_rejects_remote_resource_claim(payload):
    tampered = copy.deepcopy(payload)
    tampered["resources"]["remote_jobs"] = 1
    assert "resources" in audit.validate_audit(tampered)


def test_semantic_hash_ignores_only_declared_volatile_timestamps(canonical):
    controlled = audit._legal_control(canonical, "top_level_created_utc")
    assert audit._semantic_hash(controlled) == audit._semantic_hash(canonical)
    mutated = audit._mutate_evidence(canonical, "source_commit")
    assert audit._semantic_hash(mutated) != audit._semantic_hash(canonical)


def test_strict_gate_rejects_nonfinite_evidence(canonical):
    mutated = copy.deepcopy(canonical)
    mutated["cases"]["bfl"]["samples"][0]["postwall_Fx"] = math.inf
    errors = audit.strict_validate_evidence(mutated)
    assert errors


def test_cli_check_returns_zero(payload, tmp_path: Path):
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit._json_safe(payload), ensure_ascii=False), encoding="utf-8")
    assert audit.main(["--check", "--evidence", str(path)]) == 0


def test_markdown_contains_measured_mutation_count(payload):
    text = audit._markdown(payload)
    assert f"{payload['mutation_replay']['summary']['old_false_accepts']}/16" in text
    assert "Request changes" in text
    assert "未定常" in text


def test_parity_summary_is_machine_readable(payload):
    summary = payload["parity_summary"]
    assert summary["link_sets_identical"] is True
    assert summary["bitwise_identical"] is False
    assert summary["within_preregistered_tolerance"] is True
    assert summary["max_abs_population_difference"] <= 1.0e-5
    assert summary["max_relative_population_difference_abs_floor_1e-6"] <= 1.0e-5
