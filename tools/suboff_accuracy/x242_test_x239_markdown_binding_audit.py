import copy
import json
from pathlib import Path

import pytest

import x242_x239_markdown_binding_audit as x242


@pytest.fixture(scope="module")
def audit():
    return x242.build_audit()


@pytest.fixture(scope="module")
def canonical():
    return x242.x239.load_json_strict(x242.EVIDENCE_PATH)


@pytest.fixture(scope="module")
def recomputed():
    return x242.x88.x82.build_evidence(x242.SOURCE_PATH)


def test_schema_and_lane(audit):
    assert audit["schema"] == x242.SCHEMA
    assert audit["lane"] == "X242"
    assert audit["target"]["lane"] == "X239"


def test_baseline_real_and_strict_gates_accept(audit):
    assert audit["baseline"]["x239"]["ok"] is True
    assert audit["baseline"]["x88_with_md"]["ok"] is True
    assert audit["baseline"]["x88_with_md_crash"] is None
    assert audit["baseline"]["x242"]["ok"] is True


def test_summary_matches_predeclared_contract(audit):
    summary = audit["summary"]
    assert summary["mutation_classes"] == 12
    assert summary["x239_false_accepts"] == 12
    assert summary["x88_with_md_rejections"] == 12
    assert summary["x242_rejections"] == 12
    assert summary["crashes"] == 0
    assert summary["legal_controls"] == 7
    assert summary["legal_control_accepts"] == 7
    assert summary["x239_type_regression_rejections"] == 12
    assert summary["saved_markdown_matches_regenerated"] is True
    assert summary["pass"] is True


def test_target_markdown_hash_is_bound(audit):
    target = audit["target"]
    assert target["markdown_sha256"] == target["regenerated_markdown_sha256"]
    assert len(target["markdown_sha256"]) == 64
    assert len(target["tool_sha256"]) == 64
    assert len(target["source_sha256"]) == 64
    assert len(target["evidence_sha256"]) == 64


def test_findings_are_severity_ranked(audit):
    findings = audit["findings"]
    assert [item["id"] for item in findings] == ["X242-F1", "X242-F2", "X242-F3"]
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
    assert "REQUEST_CHANGES_TO_X239_MARKDOWN_BINDING" in audit["disposition"]
    assert "Pending independent review" in audit["disposition"]


def test_missing_checks_and_independence_are_explicit(audit):
    assert any("No flow-solver step" in item for item in audit["checks_not_run"])
    assert any("No different-model" in item for item in audit["checks_not_run"])
    assert any("Same executor" in item for item in audit["independence_limitations"])


def test_render_markdown_contains_key_numbers(audit):
    text = x242.render_markdown(audit)
    assert "12/12" in text
    assert "7/7" in text
    assert "not evaluated" in text
    assert "Pending independent review" in text


def test_check_audit_reproduces_committed_evidence():
    result = x242.check_audit()
    assert result["pass"] is True
    assert result["problems"] == []
    assert result["target_gate_pass"] is False


@pytest.mark.parametrize("mutation_id,title,old,new", x242.MARKDOWN_MUTATIONS)
def test_predeclared_markdown_mutation_is_single_defect_and_rejected(
    audit, canonical, recomputed, mutation_id, title, old, new
):
    canonical_md = x242.x88.x82.render_markdown(recomputed)
    mutated_md = x242.apply_markdown_mutation(canonical_md, old, new)
    assert mutated_md != canonical_md
    assert mutated_md.count(new) >= 1
    row = next(item for item in audit["mutations"] if item["id"] == mutation_id)
    assert row["x239_ok"] is True
    assert row["x88_with_md_ok"] is False
    assert row["x242_ok"] is False
    assert row["x239_crash"] is None
    assert row["x88_with_md_crash"] is None
    assert row["x242_crash"] is None
    assert any("Markdown report differs" in problem for problem in row["x242_problems"])


def test_each_markdown_mutation_changes_exactly_one_declared_anchor(recomputed):
    canonical_md = x242.x88.x82.render_markdown(recomputed)
    for _mutation_id, _title, old, new in x242.MARKDOWN_MUTATIONS:
        assert canonical_md.count(old) == 1
        mutated = x242.apply_markdown_mutation(canonical_md, old, new)
        assert mutated.count(new) == 1


def test_canonical_and_legal_json_serializations_are_accepted(audit, canonical, recomputed, tmp_path):
    canonical_md = x242.x88.x82.render_markdown(recomputed)
    md_path = tmp_path / "report with spaces.md"
    md_path.write_text(canonical_md, encoding="utf-8")
    controls = [("canonical", canonical)]
    controls.extend(
        (control_id, x242.x239.loads_json_strict(text))
        for control_id, text in x242.x239.serialization_controls(canonical)
    )
    assert len(controls) == 7
    for control_id, evidence in controls:
        result = x242.validate_bound_evidence(evidence, recomputed, md_path)
        assert result["ok"] is True, (control_id, result["problems"])
        row = next(item for item in audit["legal_controls"] if item["id"] == control_id)
        assert row["x242_ok"] is True


def test_strict_gate_requires_explicit_markdown_path(canonical, recomputed):
    result = x242.validate_bound_evidence(canonical, recomputed, None)
    assert result["ok"] is False
    assert any("md_path is required" in problem for problem in result["problems"])


def test_strict_gate_rejects_missing_markdown_file(canonical, recomputed, tmp_path):
    result = x242.validate_bound_evidence(canonical, recomputed, tmp_path / "missing.md")
    assert result["ok"] is False
    assert any("Markdown read failed" in problem for problem in result["problems"])


def test_strict_gate_rejects_appended_report_claim(canonical, recomputed, tmp_path):
    md_path = tmp_path / "report.md"
    md_path.write_text(
        x242.x88.x82.render_markdown(recomputed) + "\nEngineering acceptance: PASS.\n",
        encoding="utf-8",
    )
    result = x242.validate_bound_evidence(canonical, recomputed, md_path)
    assert result["ok"] is False
    assert any("Markdown report differs" in problem for problem in result["problems"])


@pytest.mark.parametrize("mutation_id,title,path,value", x242.x239.MUTATIONS)
def test_x239_type_mutations_remain_rejected_by_composed_gate(
    audit, canonical, recomputed, tmp_path, mutation_id, title, path, value
):
    md_path = tmp_path / "report.md"
    md_path.write_text(x242.x88.x82.render_markdown(recomputed), encoding="utf-8")
    mutated = x242.x239.apply_mutation(canonical, path, value)
    result = x242.validate_bound_evidence(mutated, recomputed, md_path)
    assert result["ok"] is False
    assert any("x239:" in problem for problem in result["problems"])
    row = next(item for item in audit["x239_type_regression"] if item["id"] == mutation_id)
    assert row["x242_ok"] is False
    assert row["x242_crash"] is None


def test_no_unexpected_crash_fields(audit):
    assert all(
        row["x239_crash"] is None
        and row["x88_with_md_crash"] is None
        and row["x242_crash"] is None
        for row in audit["mutations"]
    )
    assert all(row["x242_crash"] is None for row in audit["legal_controls"])
    assert all(row["x242_crash"] is None for row in audit["x239_type_regression"])


def test_check_audit_detects_saved_type_mutation(tmp_path, audit):
    saved = copy.deepcopy(audit)
    saved["summary"]["x239_false_accepts"] = 12.0
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    md_path = tmp_path / "audit.md"
    md_path.write_text(x242.render_markdown(audit), encoding="utf-8")
    result = x242.check_audit(path, md_path)
    assert result["pass"] is False
    assert any("json_type" in problem for problem in result["problems"])


def test_markdown_file_matches_renderer(audit):
    assert x242.DEFAULT_MD.read_text(encoding="utf-8") == x242.render_markdown(audit)


def test_json_file_matches_builder(audit):
    saved = x242.x239.load_json_strict(x242.DEFAULT_OUT)
    assert x242.x239.typed_differences(
        x242._stable_payload(saved), x242._stable_payload(audit)
    ) == []


def test_paths_are_repo_relative():
    assert x242.SOURCE_PATH.is_relative_to(x242.REPO_ROOT)
    assert x242.EVIDENCE_PATH.is_relative_to(x242.REPO_ROOT)
    assert x242.TARGET_MD_PATH.is_relative_to(x242.REPO_ROOT)
    assert x242.DEFAULT_OUT.is_relative_to(x242.REPO_ROOT)
    assert x242.DEFAULT_MD.is_relative_to(x242.REPO_ROOT)


def test_wall_time_is_finite(audit):
    assert isinstance(audit["wall_s"], float)
    assert audit["wall_s"] >= 0.0
