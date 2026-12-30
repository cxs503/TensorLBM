from __future__ import annotations

import copy
import importlib.util
import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x162_audit_x149", REPO_ROOT / "tools/suboff_accuracy/x162_audit_x149.py"
)
assert SPEC is not None and SPEC.loader is not None
x162 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x162)


@pytest.fixture()
def x149():
    return x162._load_target_module(REPO_ROOT)


@pytest.fixture()
def baseline():
    return x162._baseline()


def _evaluate_case(x149, baseline, mutation_id: str, tmp_path: pathlib.Path):
    payload, markdown, raw = baseline
    case = x162.apply_mutation(payload, markdown, raw, mutation_id, REPO_ROOT, tmp_path / mutation_id)
    json_path, markdown_path = x162._write_case(tmp_path / mutation_id, mutation_id, case)
    target = x149.verify_committed(json_path, markdown_path, case["target_root"])
    strict = x162.strict_check_evidence(json_path, markdown_path, case["target_root"])
    return target, strict


def test_committed_baselines_pass(x149, baseline) -> None:
    payload, markdown, _ = baseline
    target = x149.verify_committed(
        REPO_ROOT / x162.TARGET_EVIDENCE_REL,
        REPO_ROOT / x162.TARGET_MARKDOWN_REL,
        REPO_ROOT,
    )
    strict = x162.strict_check_evidence(
        REPO_ROOT / x162.TARGET_EVIDENCE_REL,
        REPO_ROOT / x162.TARGET_MARKDOWN_REL,
        REPO_ROOT,
    )
    assert target["passed"] is True
    assert strict["passed"] is True
    assert x162._canonical_hash(payload) == x162.TARGET_CANONICAL_SHA256
    assert x162._text_sha256(markdown) == x162.TARGET_SHA256["x149_evidence_markdown"]


@pytest.mark.parametrize("mutation_id,description", x162.MUTATIONS)
def test_predeclared_mutation_is_false_accept(mutation_id, description, x149, baseline, tmp_path) -> None:
    target, strict = _evaluate_case(x149, baseline, mutation_id, tmp_path)
    assert target["passed"] is True
    assert strict["passed"] is False
    assert strict["errors"]


@pytest.mark.parametrize("control_id,description", x162.LEGAL_CONTROLS)
def test_legal_reordering_is_accepted_by_strict_gate(control_id, description, baseline, tmp_path) -> None:
    payload, markdown, _ = baseline
    controlled = x162.apply_legal_control(payload, control_id)
    case = {"payload": controlled, "markdown": markdown, "raw_json": None, "target_root": REPO_ROOT}
    json_path, markdown_path = x162._write_case(tmp_path / control_id, control_id, case)
    result = x162.strict_check_evidence(json_path, markdown_path, REPO_ROOT)
    assert result["passed"] is True
    assert result["errors"] == []


@pytest.mark.parametrize(
    "text",
    [
        '{"schema": "forged", "schema": "expected"}',
        '{"value": NaN}',
        '{"value": Infinity}',
        '{"value": 1e999}',
    ],
)
def test_strict_json_parser_rejects_ambiguous_or_nonfinite_json(text: str) -> None:
    with pytest.raises(x162.EvidenceError):
        x162.strict_json_loads(text)


def test_strict_json_parser_accepts_finite_control() -> None:
    assert x162.strict_json_loads('{"value": 1.25, "flag": true}') == {"value": 1.25, "flag": True}


def test_strict_gate_rejects_markdown_drift(baseline, tmp_path) -> None:
    payload, markdown, _ = baseline
    case = {"payload": payload, "markdown": markdown + "\nforged claim\n", "raw_json": None, "target_root": REPO_ROOT}
    json_path, markdown_path = x162._write_case(tmp_path / "markdown", "markdown", case)
    result = x162.strict_check_evidence(json_path, markdown_path, REPO_ROOT)
    assert result["passed"] is False
    assert "x149_markdown_hash" in result["errors"]


def test_run_audit_reproduces_preregistered_counts(tmp_path) -> None:
    output = tmp_path / "audit.json"
    markdown = tmp_path / "audit.md"
    payload = x162.run_audit(output, markdown)
    assert payload["summary"]["n_target_false_accepts"] == 24
    assert payload["summary"]["n_target_crashes"] == 0
    assert payload["summary"]["n_strict_rejections"] == 24
    assert payload["summary"]["n_legal_controls_accepted"] == 6
    assert payload["summary"]["n_target_legal_false_rejections"] == 1
    result = x162.verify_committed(output, markdown)
    assert result["passed"] is True


def test_verify_committed_rejects_tampered_summary(tmp_path) -> None:
    output = tmp_path / "audit.json"
    markdown = tmp_path / "audit.md"
    payload = x162.run_audit(output, markdown)
    payload["summary"]["n_target_false_accepts"] = 23
    output.write_text(json.dumps(payload), encoding="utf-8")
    result = x162.verify_committed(output, markdown)
    assert result["passed"] is False
    assert result["checks"]["target_false_accepts_24"] is False


def test_verify_committed_rejects_duplicate_keys(tmp_path) -> None:
    output = tmp_path / "audit.json"
    markdown = tmp_path / "audit.md"
    x162.run_audit(output, markdown)
    raw = output.read_text(encoding="utf-8")
    raw = raw.replace('"schema": "', '"schema": "forged", "schema": "', 1)
    output.write_text(raw, encoding="utf-8")
    result = x162.verify_committed(output, markdown)
    assert result["passed"] is False
    assert result["errors"][0].startswith("parse:")


def test_cli_check_evidence_returns_zero(tmp_path) -> None:
    output = tmp_path / "audit.json"
    markdown = tmp_path / "audit.md"
    x162.run_audit(output, markdown)
    assert x162.main(["--output", str(output), "--markdown", str(markdown), "--check-evidence"]) == 0


def test_target_code_hash_is_pinned(tmp_path) -> None:
    target_root = tmp_path / "target"
    code = target_root / x162.TARGET_CODE_REL
    code.parent.mkdir(parents=True)
    code.write_text("forged\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        x162._load_target_module(target_root)
