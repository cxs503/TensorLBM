"""Tests for the X130 independent adversarial audit of X55."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = Path(__file__).with_name("x130_x55_adversarial_audit.py")
SPEC = importlib.util.spec_from_file_location("x130_x55_adversarial_audit", TOOL)
assert SPEC is not None and SPEC.loader is not None
x130 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x130)


@pytest.fixture(scope="module")
def audit():
    return x130.build_audit()


@pytest.fixture(scope="module")
def clean_repo(tmp_path_factory):
    return x130.make_clean_repo(tmp_path_factory.mktemp("x130_clean") / "repo")


def test_summary_reproduces_real_baseline(audit):
    summary = audit["summary"]
    assert summary["n_inputs"] == 8
    assert summary["n_baseline_rows"] == 8
    assert summary["max_baseline_relative_error"] <= 1.0e-12
    assert summary["committed_evidence_matches"] is True
    assert summary["committed_markdown_matches"] is True
    assert summary["baseline_pass"] is True


def test_clean_control_passes_both_gates(audit):
    assert audit["clean_control"]["gate_pass"] is True
    assert audit["clean_control"]["strict_errors"] == []
    assert audit["summary"]["clean_control_pass"] is True


def test_mutation_summary(audit):
    summary = audit["summary"]
    assert summary["n_mutations"] == 12
    assert summary["n_target_false_accepts"] == 12
    assert summary["n_strict_rejections"] == 12


def test_numeric_summary(audit):
    summary = audit["summary"]
    assert summary["n_numeric_edges"] == 8
    assert summary["n_numeric_defects"] == 8
    assert summary["n_reference_handled"] == 8


def test_target_fails_but_strict_reference_passes(audit):
    assert audit["summary"]["target_gate_pass"] is False
    assert audit["summary"]["strict_reference_pass"] is True
    assert audit["disposition"] == "request_changes_to_X55_before_use_as_a_strict_evidence_gate"


def test_scope_has_no_solver_or_remote_work(audit):
    scope = audit["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["node_hours"] == 0.0
    assert scope["physical_accuracy_claim"] is False
    assert "one agent" in scope["independence_limitation"]


def test_target_identity_is_bound(audit):
    assert audit["target"]["commit"] == x130.TARGET_COMMIT
    assert len(audit["target"]["source_hashes"]) == 8
    assert all(len(value) == 64 for value in audit["target"]["source_hashes"].values())
    assert len(audit["target"]["tool_sha256"]) == 64
    assert len(audit["target"]["evidence_json_sha256"]) == 64
    assert len(audit["target"]["evidence_markdown_sha256"]) == 64


@pytest.mark.parametrize("name", x130.MUTATION_NAMES)
def test_each_predeclared_mutation_is_false_accept_and_strict_reject(audit, name):
    row = next(item for item in audit["mutations"] if item["name"] == name)
    assert row["target_accepted"] is True
    assert row["strict_rejected"] is True
    assert row["strict_error_count"] >= 1


@pytest.mark.parametrize("name", x130.NUMERIC_EDGE_NAMES)
def test_each_numeric_edge_is_real_and_reference_handled(audit, name):
    row = next(item for item in audit["numeric_edges"] if item["name"] == name)
    assert row["target_defect"] is True
    assert row["reference_handled"] is True


@pytest.mark.parametrize(
    "name",
    [item for item in x130.MUTATION_NAMES if item != "saved_evidence_bool_int_alias"],
)
def test_strict_repo_validator_rejects_each_repo_mutation(tmp_path, name):
    root = x130.make_clean_repo(tmp_path / "repo")
    x130._mutate_repo(root, name)
    assert x130.strict_validate_repo(root)


def test_strict_repo_validator_accepts_clean_control(clean_repo):
    assert x130.strict_validate_repo(clean_repo) == []


def test_strict_bundle_validator_accepts_clean_outputs(clean_repo, tmp_path):
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    x130.x55.build_outputs(clean_repo, json_path, md_path)
    assert x130.strict_validate_bundle(clean_repo, json_path, md_path) == []


def test_strict_bundle_validator_rejects_bool_int_alias(clean_repo, tmp_path):
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    x130.x55.build_outputs(clean_repo, json_path, md_path)
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    saved["scope"]["solver_steps"] = False
    x130._save_json(json_path, saved)
    errors = x130.strict_validate_bundle(clean_repo, json_path, md_path)
    assert any("type bool != int" in error for error in errors)


def test_strict_bundle_validator_rejects_duplicate_saved_key(clean_repo, tmp_path):
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    x130.x55.build_outputs(clean_repo, json_path, md_path)
    text = json_path.read_text(encoding="utf-8")
    text = text.replace('"solver_steps": 0,', '"solver_steps": 1, "solver_steps": 0,', 1)
    json_path.write_text(text, encoding="utf-8")
    errors = x130.strict_validate_bundle(clean_repo, json_path, md_path)
    assert any("duplicate JSON key" in error for error in errors)


def test_strict_bundle_validator_rejects_markdown_tamper(clean_repo, tmp_path):
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    x130.x55.build_outputs(clean_repo, json_path, md_path)
    md_path.write_text(md_path.read_text(encoding="utf-8") + "tamper\n", encoding="utf-8")
    errors = x130.strict_validate_bundle(clean_repo, json_path, md_path)
    assert "Markdown does not match rendered evidence" in errors


def test_tree_comparison_is_type_sensitive():
    assert x130._tree_errors(False, 0)
    assert x130._tree_errors(1, 1.0)
    assert x130._tree_errors({"a": [1.0]}, {"a": [1.0]}) == []


def test_strict_json_loader_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a":1,"a":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x130.load_json_strict(path)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_loader_rejects_nonfinite_constants(tmp_path, token):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a":' + token + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        x130.load_json_strict(path)


def test_reference_convert_ct_matches_target_on_representable_values():
    target = x130.x55.convert_ct(4.0, from_area_m2=6.0, to_area_m2=5.0)
    reference = x130.reference_convert_ct(4.0, from_area_m2=6.0, to_area_m2=5.0)
    assert reference == pytest.approx(target, rel=1.0e-15)


def test_reference_area_conventions_match_target_on_representable_values():
    kwargs = dict(length_m=4.356, wsa_m2=5.998, analytic_m2=5.991554691192238, r_over_l=1.0 / 17.14)
    target = x130.x55.area_conventions(**kwargs)
    reference = x130.reference_area_conventions(**kwargs)
    for key in target:
        assert reference[key] == pytest.approx(target[key], rel=1.0e-14)


def test_reference_integration_rejects_nonfinite_intermediate():
    with pytest.raises(ValueError, match="non-finite integration intermediate"):
        x130.reference_integrate_analytic_area(1.0e308, samples=16)


def test_reference_integration_accepts_normal_case():
    result = x130.reference_integrate_analytic_area(4.356, samples=100_001)
    assert result["analytic_richardson_m2"] == pytest.approx(5.991554691192238, rel=1.0e-12)


@pytest.mark.parametrize("value", [True, "1.0", float("nan"), float("inf"), 0.0, -1.0])
def test_reference_positive_float_rejects_invalid_values(value):
    with pytest.raises((TypeError, ValueError)):
        x130.reference_positive_float("value", value)


def test_reference_positive_float_rejects_huge_integer_with_value_error():
    with pytest.raises(ValueError, match="finite float range"):
        x130.reference_positive_float("value", 10**1000)


def test_reference_convert_ct_rejects_overflow_and_underflow():
    with pytest.raises(ValueError, match="overflows"):
        x130.reference_convert_ct(1.0e308, from_area_m2=1.0e308, to_area_m2=1.0e-308)
    with pytest.raises(ValueError, match="underflows"):
        x130.reference_convert_ct(1.0e-308, from_area_m2=1.0e-308, to_area_m2=1.0e308)


def test_reference_case_length_rejects_zero_and_malformed():
    with pytest.raises(ValueError, match="positive"):
        x130.reference_case_length_lu("L0_uniform")
    with pytest.raises(ValueError, match="malformed"):
        x130.reference_case_length_lu("L12")


def test_audit_is_deterministic(audit):
    fresh = x130.build_audit()
    assert x130._canonical_sha256(fresh) == x130._canonical_sha256(audit)


def test_committed_evidence_matches_fresh(audit):
    stored = x130.load_json_strict(x130.DEFAULT_OUT)
    assert x130._tree_errors(stored, audit) == []


def test_check_cli_returns_one_for_real_target_defects(capsys):
    assert x130.main(["--check"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["gate_pass"] is False
    assert payload["strict_reference_pass"] is True


def test_markdown_contains_key_findings(audit):
    text = x130.render_markdown(audit)
    assert "8/8" in text
    assert "12/12" in text
    assert "8/8" in text
    assert "request_changes_to_X55" in text
    assert "No solver step or remote job" in text


def test_audit_json_has_no_nonfinite_values(audit):
    encoded = json.dumps(audit, allow_nan=False)
    assert json.loads(encoded)["schema"] == x130.SCHEMA


def test_findings_are_severity_ranked_and_blocking(audit):
    assert [item["severity"] for item in audit["findings"]] == [
        "high",
        "high",
        "high",
        "medium",
        "medium",
        "medium",
    ]
    assert all(item["blocking"] for item in audit["findings"])


def test_checks_not_run_are_explicit(audit):
    assert any("physical C_T accuracy" in item for item in audit["checks_not_run"])
    assert any("second-model" in item for item in audit["checks_not_run"])
    assert any("resource-exhaustion" in item for item in audit["checks_not_run"])
