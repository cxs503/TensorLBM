from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x239_x88_type_contract_audit as x239


@pytest.fixture(scope="module")
def audit():
    return x239.build_audit()


@pytest.fixture(scope="module")
def canonical():
    return x239.load_json_strict(x239.EVIDENCE_PATH)


@pytest.fixture(scope="module")
def recomputed():
    return x239.x82.build_evidence(x239.SOURCE_PATH)


def test_schema_and_lane(audit):
    assert audit["schema"] == x239.SCHEMA
    assert audit["lane"] == "X239"
    assert audit["target"]["lane"] == "X88"


def test_baseline_real_and_typed_gates_accept(audit):
    assert audit["baseline"]["x88"]["ok"] is True
    assert audit["baseline"]["x239"]["ok"] is True


def test_summary_matches_predeclared_contract(audit):
    summary = audit["summary"]
    assert summary["mutation_classes"] == 12
    assert summary["x88_false_accepts"] == 12
    assert summary["x239_rejections"] == 12
    assert summary["crashes"] == 0
    assert summary["legal_controls"] == 6
    assert summary["legal_control_accepts"] == 6
    assert summary["pass"] is True


def test_independent_elasticity_reproduction(audit):
    independent = audit["independent_reconstruction"]
    assert independent["elasticity_rows"] == 126
    assert independent["elasticity_reproduction_pass"] is True
    assert independent["max_elasticity_relative_difference"] == 0.0
    assert independent["raw_history_pass"] is True
    assert independent["max_raw_history_relative_difference"] <= 1.0e-12


def test_independent_group_identity(audit):
    independent = audit["independent_reconstruction"]
    assert independent["group_count"] == 36
    assert independent["unique_group_count"] == 36
    assert independent["group_key_set_match"] is True


def test_findings_are_severity_ranked(audit):
    findings = audit["findings"]
    assert [item["id"] for item in findings] == ["X239-F1", "X239-F2", "X239-F3"]
    assert [item["severity"] for item in findings] == ["HIGH", "HIGH", "MEDIUM"]
    assert all(item["evidence"] and item["remediation"] for item in findings)


def test_scope_makes_no_physical_claim(audit):
    scope = audit["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["gpu_jobs"] == 0
    assert scope["valid_C_T_claim"] is False
    assert scope["C_T"] is None
    assert scope["C_T_ref"] is None


def test_disposition_requests_changes(audit):
    assert "REQUEST_CHANGES_TO_X88_TYPE_CONTRACT" in audit["disposition"]
    assert "Pending independent review" in audit["disposition"]


def test_missing_checks_and_independence_are_explicit(audit):
    assert any("No flow-solver step" in item for item in audit["checks_not_run"])
    assert any("No different-model" in item for item in audit["checks_not_run"])
    assert any("Same executor" in item for item in audit["independence_limitations"])


def test_render_markdown_contains_key_numbers(audit):
    text = x239.render_markdown(audit)
    assert "12/12" in text
    assert "6/6" in text
    assert "126/126" in text
    assert "36/36" in text
    assert "not evaluated" in text
    assert "Pending independent review" in text


def test_check_audit_reproduces_committed_evidence():
    result = x239.check_audit()
    assert result["pass"] is True
    assert result["problems"] == []
    assert result["target_gate_pass"] is False


def test_stable_payload_excludes_only_nondeterministic_metadata(audit):
    stable = x239._stable_payload(audit)
    assert "generated_at" not in stable
    assert "wall_s" not in stable
    assert stable["schema"] == x239.SCHEMA
    assert stable["summary"] == audit["summary"]


def test_typed_comparator_distinguishes_bool_and_int():
    assert x239.typed_differences(False, 0)[0]["reason"] == "json_type"
    assert x239.typed_differences(True, 1)[0]["reason"] == "json_type"


def test_typed_comparator_distinguishes_int_and_float():
    assert x239.typed_differences(2000, 2000.0)[0]["reason"] == "json_type"


def test_typed_comparator_distinguishes_signed_zero_bits():
    differences = x239.typed_differences(-0.0, 0.0)
    assert differences[0]["reason"] == "float_bits"
    assert differences[0]["observed_bits"] != differences[0]["expected_bits"]


def test_typed_comparator_accepts_dictionary_key_order():
    assert x239.typed_differences({"a": 1, "b": 2}, {"b": 2, "a": 1}) == []


def test_typed_comparator_rejects_list_order():
    assert x239.typed_differences([1, 2], [2, 1])[0]["reason"] == "value"


def test_strict_loader_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x239.loads_json_strict('{"a": 1, "a": 2}')


def test_strict_loader_rejects_nonfinite_constants():
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        x239.loads_json_strict('{"a": NaN}')


@pytest.mark.parametrize("mutation_id,title,path,value", x239.MUTATIONS)
def test_predeclared_type_mutation_is_single_defect_and_rejected(
    audit, canonical, recomputed, mutation_id, title, path, value
):
    mutated = x239.apply_mutation(canonical, path, value)
    differences = x239.typed_differences(mutated, canonical)
    assert len(differences) == 1
    assert differences[0]["reason"] == "json_type"
    row = next(item for item in audit["mutations"] if item["id"] == mutation_id)
    assert row["x88_ok"] is True
    assert row["x239_ok"] is False
    assert row["x88_crash"] is None
    assert row["x239_crash"] is None
    result = x239.validate_typed_evidence(mutated, recomputed)
    assert result["ok"] is False
    assert any("json_type" in problem for problem in result["problems"])


@pytest.mark.parametrize("control_id,text", x239.serialization_controls(
    x239.load_json_strict(x239.EVIDENCE_PATH)
))
def test_legal_serialization_control_is_accepted(audit, canonical, recomputed, control_id, text):
    parsed = x239.loads_json_strict(text)
    assert x239.typed_differences(parsed, canonical) == []
    result = x239.validate_typed_evidence(parsed, recomputed)
    assert result["ok"] is True
    row = next(item for item in audit["legal_controls"] if item["id"] == control_id)
    assert row["x239_ok"] is True


def test_target_file_hash_is_bound(audit):
    assert len(audit["target"]["tool_sha256"]) == 64
    assert len(audit["target"]["source_sha256"]) == 64
    assert len(audit["target"]["x82_generator_sha256"]) == 64


def test_no_unexpected_crash_fields(audit):
    assert all(row["x88_crash"] is None and row["x239_crash"] is None for row in audit["mutations"])
    assert all(row["parse_crash"] is None and row["validation_crash"] is None for row in audit["legal_controls"])


def test_check_audit_detects_saved_type_mutation(tmp_path, audit):
    saved = copy.deepcopy(audit)
    saved["summary"]["x88_false_accepts"] = 12.0
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    md_path = tmp_path / "audit.md"
    md_path.write_text(x239.render_markdown(audit), encoding="utf-8")
    result = x239.check_audit(path, md_path)
    assert result["pass"] is False
    assert any("json_type" in problem for problem in result["problems"])


def test_validate_typed_evidence_rejects_non_object(recomputed):
    result = x239.validate_typed_evidence([], recomputed)
    assert result["ok"] is False
    assert "evidence is not an object" in result["problems"]


def test_wall_s_type_is_checked(canonical, recomputed):
    mutated = copy.deepcopy(canonical)
    mutated["wall_s"] = 0
    result = x239.validate_typed_evidence(mutated, recomputed)
    assert result["ok"] is False
    assert any("wall_s type differs" in problem for problem in result["problems"])


def test_generated_at_type_is_checked(canonical, recomputed):
    mutated = copy.deepcopy(canonical)
    mutated["generated_at"] = 0
    result = x239.validate_typed_evidence(mutated, recomputed)
    assert result["ok"] is False
    assert any("generated_at type differs" in problem for problem in result["problems"])


def test_float_nonfinite_is_not_accepted():
    differences = x239.typed_differences(float("nan"), 0.0)
    assert differences[0]["reason"] == "float_bits"
    assert differences[0]["observed_bits"] is None


def test_markdown_file_matches_renderer(audit):
    assert x239.DEFAULT_MD.read_text(encoding="utf-8") == x239.render_markdown(audit)


def test_json_file_matches_builder(audit):
    saved = x239.load_json_strict(x239.DEFAULT_OUT)
    assert x239.typed_differences(x239._stable_payload(saved), x239._stable_payload(audit)) == []


def test_paths_are_repo_relative():
    assert x239.SOURCE_PATH.is_relative_to(x239.REPO_ROOT)
    assert x239.EVIDENCE_PATH.is_relative_to(x239.REPO_ROOT)
    assert x239.DEFAULT_OUT.is_relative_to(x239.REPO_ROOT)
    assert x239.DEFAULT_MD.is_relative_to(x239.REPO_ROOT)


def test_math_is_finite_in_summary(audit):
    independent = audit["independent_reconstruction"]
    assert math.isfinite(independent["max_elasticity_relative_difference"])
    assert math.isfinite(independent["max_raw_history_relative_difference"])
