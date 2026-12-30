"""Regression tests for the independent extreme-scale inverse audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme_siteadapt_1230_1034_14_inverse_scale_audit.py"
RESULTS = (
    ROOT
    / "docs"
    / "theme-siteadapt-1230-1034-14"
    / "theme-siteadapt-1230-1034-14-results.json"
)


def _load_tool():
    spec = importlib.util.spec_from_file_location("inverse_scale_audit_subject", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def audit():
    return _load_tool()


@pytest.fixture(scope="module")
def candidate(audit):
    source = audit._git_show(audit.CANDIDATE_REF, audit.CANDIDATE_SOURCE_PATH)
    return audit._load_module(source, "audit_candidate", audit.CANDIDATE_SOURCE_PATH)


@pytest.fixture(scope="module")
def candidate_tool(audit):
    source = audit._git_show(audit.CANDIDATE_REF, audit.CANDIDATE_TOOL_PATH)
    return audit._load_module(source, "audit_candidate_tool", audit.CANDIDATE_TOOL_PATH)


@pytest.fixture(scope="module")
def canonical(audit):
    return json.loads(audit._git_show(audit.CANDIDATE_REF, audit.CANDIDATE_REPORT_PATH))


@pytest.fixture(scope="module")
def original(audit, candidate):
    return audit._original_evaluations(candidate)


@pytest.fixture(scope="module")
def full_report(audit):
    return audit.run_audit()


def test_candidate_identity_is_hash_bound(audit) -> None:
    source = audit._git_show(audit.CANDIDATE_REF, audit.CANDIDATE_SOURCE_PATH)
    tool = audit._git_show(audit.CANDIDATE_REF, audit.CANDIDATE_TOOL_PATH)
    assert audit._sha256_bytes(source.encode()) == audit.EXPECTED_SOURCE_SHA256
    assert audit._sha256_bytes(tool.encode()) == audit.EXPECTED_TOOL_SHA256


def test_original_reproduction_is_unchanged(audit, original) -> None:
    summary = original["summary"]
    assert summary["legacy_counterexample_failures"] == 3
    assert summary["fixed_counterexamples_accepted"] == 3
    assert summary["family_accepted"] == 100
    assert summary["max_relative_frobenius_error"] <= audit.RELATIVE_TOLERANCE
    assert summary["max_equilibrated_two_sided_residual"] < audit.RESIDUAL_TOLERANCE
    assert summary["passed"] is True


def test_new_counterexamples_are_false_accepts(audit, candidate) -> None:
    findings = audit._new_evaluations(candidate)
    assert findings["summary"]["cases"] == 12
    assert findings["summary"]["finite_returns"] == 12
    assert findings["summary"]["candidate_residual_passes"] == 12
    assert findings["summary"]["false_accepts"] == 12
    assert findings["summary"]["max_original_left_residual"] == pytest.approx(1.0)
    assert findings["summary"]["max_key_relative_error"] == pytest.approx(1.0)
    for row in findings["rows"]:
        assert row["accepted"] is True
        assert row["false_accept"] is True
        assert row["equilibrated_two_sided_residual"] < audit.RESIDUAL_TOLERANCE
        assert row["original_left_residual"] == pytest.approx(1.0)
        assert row["key_relative_error"] == pytest.approx(1.0)


def test_guard_preserves_original_family(audit, candidate) -> None:
    source = audit._git_show(audit.CANDIDATE_REF, audit.CANDIDATE_SOURCE_PATH)
    guarded = audit._load_module(
        audit._guarded_source(source), "guarded_candidate", audit.CANDIDATE_SOURCE_PATH
    )
    summary = audit._original_evaluations(guarded)["summary"]
    assert summary["passed"] is True
    assert summary["legacy_counterexample_failures"] == 3
    assert summary["fixed_counterexamples_accepted"] == 3
    assert summary["family_accepted"] == 100


def test_guard_rejects_all_new_false_accepts(audit) -> None:
    source = audit._git_show(audit.CANDIDATE_REF, audit.CANDIDATE_SOURCE_PATH)
    guarded = audit._load_module(
        audit._guarded_source(source), "guarded_candidate_new", audit.CANDIDATE_SOURCE_PATH
    )
    findings = audit._new_evaluations(guarded)
    assert findings["summary"]["finite_returns"] == 0
    assert findings["summary"]["false_accepts"] == 0
    assert all(row["error_type"] == "RuntimeError" for row in findings["rows"])


def test_old_validator_accepts_all_declared_mutations(
    audit, candidate_tool, canonical, candidate, original
) -> None:
    result = audit._run_mutation_audit(candidate_tool, canonical, candidate, original)
    assert result["summary"] == {
        "mutations": 12,
        "old_false_accepts": 12,
        "strict_rejections": 12,
    }
    assert all(row["old_validator_accepted"] for row in result["rows"])


def test_strict_validator_accepts_canonical(audit, candidate, canonical, original) -> None:
    audit.validate_candidate_report(canonical, candidate, original)


def test_strict_validator_rejects_all_declared_mutations(
    audit, candidate_tool, canonical, candidate, original
) -> None:
    result = audit._run_mutation_audit(candidate_tool, canonical, candidate, original)
    assert all(not row["strict_validator_accepted"] for row in result["rows"])
    assert all(row["strict_validator_error"] == "ValueError" for row in result["rows"])


def test_full_audit_summary(audit, full_report) -> None:
    assert full_report["summary"] == {
        "audit_passed": True,
        "guard_new_false_accepts": 0,
        "guard_new_rejections": 12,
        "new_false_accepts": 12,
        "new_max_key_relative_error": 1.0,
        "new_max_original_left_residual": 1.0,
        "old_validator_false_accepts": 12,
        "original_family_accepted": 100,
        "original_fixed_accepted": 3,
        "original_legacy_failures": 3,
        "strict_validator_rejections": 12,
    }
    assert full_report["disposition"] == "request_changes"


def test_audit_report_validator_accepts_archived_evidence(audit, full_report) -> None:
    audit.validate_audit_report(full_report)
    archived = json.loads(RESULTS.read_text(encoding="utf-8"))
    audit.validate_audit_report(archived)


def test_audit_report_validator_rejects_summary_tamper(audit, full_report) -> None:
    broken = copy.deepcopy(full_report)
    broken["summary"]["new_false_accepts"] = 0
    with pytest.raises(ValueError, match="new_false_accepts"):
        audit.validate_audit_report(broken)


def test_patch_contains_both_fail_closed_guards(audit) -> None:
    source = audit._git_show(audit.CANDIDATE_REF, audit.CANDIDATE_SOURCE_PATH)
    patch = audit._guard_patch(source, audit._guarded_source(source))
    assert patch.count('return float("inf")') == 1
    assert patch.count("equilibration underflow lost nonzero matrix entries") == 1
    assert patch.count("(matrix != 0.0) & (balanced == 0.0)") == 2


def test_guard_patch_applies_to_candidate_source(audit, tmp_path: Path) -> None:
    source = audit._git_show(audit.CANDIDATE_REF, audit.CANDIDATE_SOURCE_PATH)
    candidate_file = tmp_path / "src" / "tensorlbm" / "linalg_safe.py"
    candidate_file.parent.mkdir(parents=True)
    candidate_file.write_text(source, encoding="utf-8")
    patch = audit._guard_patch(source, audit._guarded_source(source))
    completed = subprocess.run(
        ["git", "apply", "--check", "-"],
        cwd=tmp_path,
        input=patch,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_without_lapack_restores_entry_points(audit) -> None:
    original_torch = torch.linalg.inv
    original_numpy = np.linalg.inv
    with audit._without_lapack():
        with pytest.raises(RuntimeError, match="LAPACK unavailable"):
            torch.linalg.inv(np.eye(2))
        with pytest.raises(RuntimeError, match="LAPACK unavailable"):
            np.linalg.inv(np.eye(2))
    assert torch.linalg.inv is original_torch
    assert np.linalg.inv is original_numpy


def test_cli_check_accepts_archived_report(audit) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--check", str(RESULTS)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["audit_passed"] is True


def test_cli_check_rejects_tampered_report(audit, tmp_path: Path) -> None:
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
    report["guard_patch"]["summary"]["new_false_accepts"] = 12
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(report), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--check", str(broken)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode != 0
