"""Regression tests for the X199 source-binding audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = ROOT / "tools/suboff_accuracy/x199_x188_source_binding_audit.py"
AUDIT_PATH = ROOT / "docs/suboff_accuracy/X199_x188_source_binding_audit.json"
REPORT_PATH = ROOT / "docs/suboff_accuracy/X199_x188_source_binding_audit.md"
CORRECTED_PATH = ROOT / "docs/suboff_accuracy/X188_of12_band_corrected.json"


def _load_tool():
    spec = importlib.util.spec_from_file_location("x199_tool_under_test", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tool():
    return _load_tool()


@pytest.fixture(scope="module")
def canonical(tool):
    return tool.load_json_strict(CORRECTED_PATH)


@pytest.fixture(scope="module")
def payload(tool):
    return tool.build_audit(ROOT)


def test_canonical_corrected_artifact_accepted(tool, canonical):
    assert tool.strict_validate(ROOT, canonical) == []


def test_all_frozen_inputs_match(tool):
    assert tool.frozen_file_violations(ROOT) == []


def test_independent_recompute_is_exact(tool, canonical):
    result = tool.independent_recompute(ROOT, canonical)
    assert result["max_abs_diff"] == 0.0
    assert result["n_records"] == 8
    assert result["n_bands"] == 2
    assert result["source_repo"] == tool.FROZEN_SOURCE_REPO
    assert result["source_commit"] == tool.FROZEN_SOURCE_COMMIT


def test_audit_scope_has_no_solver_or_remote_claim(payload):
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["physical_validation_verdict"] is None


def test_audit_key_numbers(payload):
    matrix = payload["mutation_matrix"]
    assert matrix["n_mutations"] == 12
    assert matrix["n_x188_accepted"] == 12
    assert matrix["n_x199_rejected"] == 12
    assert matrix["n_expected_codes_present"] == 12
    assert payload["strict_gate"]["canonical"]["accepted"] is True
    assert len(payload["strict_gate"]["controls"]) == 4
    assert all(control["accepted"] for control in payload["strict_gate"]["controls"])


@pytest.mark.parametrize("mutation_id", [f"S{i}" for i in range(1, 13)])
def test_predeclared_mutation_is_false_accepted_by_x188_and_rejected_by_x199(payload, mutation_id):
    row = next(item for item in payload["mutation_matrix"]["mutations"] if item["id"] == mutation_id)
    assert row["x188_accepted"] is True
    assert row["x188_n_violations"] == 0
    assert row["x199_accepted"] is False
    assert row["expected_code_present"] is True
    assert "FROZEN_FILE_HASH_MISMATCH" in row["x199_codes"]


@pytest.mark.parametrize("control_id", ["C1", "C2", "C3", "C4"])
def test_legal_control_accepted(payload, control_id):
    control = next(item for item in payload["strict_gate"]["controls"] if item["id"] == control_id)
    assert control["accepted"] is True
    assert control["n_violations"] == 0


def test_strict_gate_rejects_target_artifact_rebind(tool, canonical):
    mutated = copy.deepcopy(canonical)
    mutated["basis"]["source_artifact_sha256"] = "0" * 64
    codes = {item["code"] for item in tool.strict_validate(ROOT, mutated)}
    assert "TARGET_ARTIFACT_REBOUND" in codes


def test_strict_gate_rejects_target_commit_rebind(tool, canonical):
    mutated = copy.deepcopy(canonical)
    mutated["basis"]["source_commit"] = "0" * 40
    codes = {item["code"] for item in tool.strict_validate(ROOT, mutated)}
    assert "TARGET_COMMIT_REBOUND" in codes


def test_strict_gate_rejects_unexpected_field(tool, canonical):
    mutated = copy.deepcopy(canonical)
    mutated["unbound_claim"] = "must not pass"
    codes = {item["code"] for item in tool.strict_validate(ROOT, mutated)}
    assert "UNEXPECTED_FIELD" in codes


def test_strict_gate_rejects_non_object(tool):
    violations = tool.strict_validate(ROOT, [])
    assert violations[0]["code"] == "TYPE_MISMATCH"


def test_loader_rejects_duplicate_keys(tool, tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(tool.AuditError, match="duplicate JSON key"):
        tool.load_json_strict(path)


def test_loader_rejects_non_finite(tool, tmp_path):
    path = tmp_path / "nonfinite.json"
    path.write_text('{"a": NaN}', encoding="utf-8")
    with pytest.raises(tool.AuditError, match="non-finite"):
        tool.load_json_strict(path)


def test_committed_audit_matches_regenerated(payload):
    stored = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    assert json.dumps(stored, sort_keys=True, ensure_ascii=False) == json.dumps(
        payload, sort_keys=True, ensure_ascii=False
    )


def test_markdown_report_contains_key_numbers(payload):
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert "12/12" in text
    assert "4/4" in text
    assert "0.000e+00" in text
    assert "request changes" in text


def test_findings_are_severity_ranked(payload):
    findings = payload["findings"]
    assert findings[0]["severity"] == "HIGH"
    assert findings[1]["severity"] == "HIGH"
    assert findings[2]["severity"] == "MEDIUM"
    assert findings[3]["severity"] == "INFO"


def test_cli_check_passes():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-1000:] + proc.stderr[-1000:]
    assert "CHECK-OK" in proc.stdout
    assert "12/12" in proc.stdout
    assert "controls 4/4" in proc.stdout


def test_cli_validate_accepts_canonical():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--validate", str(CORRECTED_PATH)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout[-1000:] + proc.stderr[-1000:]
    assert "strict gate accepted=True violations=0" in proc.stdout


def test_cli_validate_rejects_unbound_field(tool, canonical, tmp_path):
    mutated = copy.deepcopy(canonical)
    mutated["unbound_claim"] = "must not pass"
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(mutated), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--validate", str(path)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 2
    assert "UNEXPECTED_FIELD" in proc.stdout
    assert "strict gate accepted=False" in proc.stdout
