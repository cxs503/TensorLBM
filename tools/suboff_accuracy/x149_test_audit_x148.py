"""Invariant tests for the X149 adversarial audit of X148."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools/suboff_accuracy/x149_audit_x148.py"
TARGET_ROOT = pathlib.Path(os.environ.get("X149_TARGET_ROOT", str(REPO_ROOT)))
SPEC = importlib.util.spec_from_file_location("x149_audit", TOOL_PATH)
assert SPEC.loader is not None
x149 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x149)


@pytest.fixture()
def x148():
    return x149._load_x148(TARGET_ROOT)


@pytest.fixture()
def audit_payload() -> dict:
    return json.loads((TARGET_ROOT / x149.TARGET_AUDIT_REL).read_text(encoding="utf-8"))


@pytest.fixture()
def audit_markdown() -> str:
    return (TARGET_ROOT / x149.TARGET_AUDIT_MD_REL).read_text(encoding="utf-8")


@pytest.fixture()
def baseline() -> dict:
    payload = json.loads((TARGET_ROOT / x149.TARGET_BASELINE_REL).read_text(encoding="utf-8"))
    return x149._corrected_baseline(payload)


@pytest.fixture()
def baseline_markdown() -> str:
    return (TARGET_ROOT / x149.TARGET_BASELINE_MD_REL).read_text(encoding="utf-8")


def test_target_and_reference_baselines_pass(x148, audit_payload, audit_markdown, baseline, baseline_markdown) -> None:
    x148.REPO_ROOT = TARGET_ROOT
    assert x148.check_committed_evidence(TARGET_ROOT / x149.TARGET_AUDIT_REL, TARGET_ROOT / x149.TARGET_AUDIT_MD_REL)["passed"] is True
    x148.REPO_ROOT = REPO_ROOT
    assert x148.strict_check_evidence(baseline, baseline_markdown, repo_root=REPO_ROOT)["passed"] is True
    assert x149.strict_reference_audit(audit_payload, audit_markdown, TARGET_ROOT)["passed"] is True
    assert x149.strict_reference_baseline(baseline, baseline_markdown, REPO_ROOT)["passed"] is True


@pytest.mark.parametrize("mutation_id,description", x149.VERIFIER_MUTATIONS)
def test_verifier_mutation_is_false_accept(
    mutation_id: str,
    description: str,
    x148,
    audit_payload: dict,
    audit_markdown: str,
    tmp_path: pathlib.Path,
) -> None:
    mutated, markdown = x149.apply_verifier_mutation(audit_payload, audit_markdown, mutation_id, TARGET_ROOT)
    json_path, markdown_path = x149._write_pair(tmp_path, mutation_id, mutated, markdown)
    x148.REPO_ROOT = TARGET_ROOT
    target = x148.check_committed_evidence(json_path, markdown_path)
    reference = x149.strict_reference_audit(mutated, markdown, TARGET_ROOT)
    assert target["passed"] is True
    assert reference["passed"] is False
    assert reference["errors"]


@pytest.mark.parametrize("mutation_id,description", x149.STRICT_MUTATIONS)
def test_strict_gate_mutation_is_false_accept(
    mutation_id: str,
    description: str,
    x148,
    baseline: dict,
    baseline_markdown: str,
) -> None:
    mutated, markdown = x149.apply_strict_mutation(baseline, baseline_markdown, mutation_id, REPO_ROOT)
    x148.REPO_ROOT = REPO_ROOT
    target = x148.strict_check_evidence(mutated, markdown, repo_root=REPO_ROOT)
    reference = x149.strict_reference_baseline(mutated, markdown, REPO_ROOT)
    assert target["passed"] is True
    assert reference["passed"] is False
    assert reference["errors"]


@pytest.mark.parametrize("control_id,description,surface", x149.LEGAL_CONTROLS)
def test_legal_reordering_is_accepted(
    control_id: str,
    description: str,
    surface: str,
    x148,
    audit_payload: dict,
    audit_markdown: str,
    baseline: dict,
    baseline_markdown: str,
    tmp_path: pathlib.Path,
) -> None:
    if surface == "audit":
        controlled, markdown = x149.apply_legal_control(audit_payload, audit_markdown, control_id)
        json_path, markdown_path = x149._write_pair(tmp_path, control_id, controlled, markdown)
        x148.REPO_ROOT = TARGET_ROOT
        target = x148.check_committed_evidence(json_path, markdown_path)
        reference = x149.strict_reference_audit(controlled, markdown, TARGET_ROOT)
    else:
        controlled, markdown = x149.apply_legal_control(baseline, baseline_markdown, control_id)
        x148.REPO_ROOT = REPO_ROOT
        target = x148.strict_check_evidence(controlled, markdown, repo_root=REPO_ROOT)
        reference = x149.strict_reference_baseline(controlled, markdown, REPO_ROOT)
    assert target["passed"] is True
    assert reference["passed"] is True


def test_run_audit_reproduces_preregistered_counts(tmp_path: pathlib.Path) -> None:
    output = tmp_path / "audit.json"
    markdown = tmp_path / "audit.md"
    payload = x149.run_audit(output, markdown, TARGET_ROOT, REPO_ROOT)
    assert payload["summary"]["n_verifier_false_accepts"] == 12
    assert payload["summary"]["n_strict_gate_false_accepts"] == 12
    assert payload["summary"]["n_total_false_accepts"] == 24
    assert payload["summary"]["n_reference_rejections"] == 24
    assert payload["summary"]["n_legal_controls_accepted_by_both"] == 6
    result = x149.verify_committed(output, markdown, TARGET_ROOT)
    assert result["passed"] is True
    assert result["target_defect_reproduced"] is True


def test_verifier_rejects_tampered_summary(tmp_path: pathlib.Path) -> None:
    output = tmp_path / "audit.json"
    markdown = tmp_path / "audit.md"
    payload = x149.run_audit(output, markdown, TARGET_ROOT, REPO_ROOT)
    payload["summary"]["n_total_false_accepts"] = 23
    output.write_text(json.dumps(payload), encoding="utf-8")
    result = x149.verify_committed(output, markdown, TARGET_ROOT)
    assert result["passed"] is False
    assert result["checks"]["total_false_accepts_24"] is False


def test_reference_rejects_empty_source_manifest(audit_payload: dict, audit_markdown: str) -> None:
    mutated = copy.deepcopy(audit_payload)
    mutated["source_files"] = {}
    result = x149.strict_reference_audit(mutated, audit_markdown, TARGET_ROOT)
    assert result["passed"] is False
    assert "audit_semantic_hash" in result["errors"]
    assert "source_manifest_not_nonempty_mapping" in result["errors"]


def test_reference_rejects_markdown_claim_drift(audit_payload: dict, audit_markdown: str) -> None:
    result = x149.strict_reference_audit(audit_payload, audit_markdown + "\nforged claim\n", TARGET_ROOT)
    assert result["passed"] is False
    assert "audit_markdown_hash" in result["errors"]


def test_target_code_hash_is_pinned(x148) -> None:
    assert x149._sha256_file(TARGET_ROOT / x149.TARGET_CODE_REL) == x149.TARGET_SHA256["x148_code"]
    assert x149._load_x148(TARGET_ROOT) is not None
