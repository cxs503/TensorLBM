"""Tests for the independent raw-loss audit of SUBOFF AD sensitivity evidence."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools/theme_adapp_1230_0339_27_m36124_audit.py"
EVIDENCE_DIR = ROOT / "docs/theme-adapp-1230-0339-27"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_0339_27_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


def _load(name: str) -> dict:
    return json.loads((EVIDENCE_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def raw() -> dict:
    return _load("raw_audit.json")


@pytest.fixture(scope="module")
def results() -> dict:
    return _load("results.json")


def test_frozen_evidence_passes_strict_gate(raw: dict, results: dict) -> None:
    checks = AUDIT.validate_evidence(
        raw,
        results,
        expected_config=AUDIT.AUDIT_CONFIG,
        require_archived=True,
    )
    assert all(checks.values())
    assert results["overall_pass"] is True


def test_independent_rerun_matches_archive_within_predeclared_tolerance(results: dict) -> None:
    comparison = results["archived_comparison"]
    assert comparison["status"] == "compared"
    assert comparison["rankings_exact"] is True
    assert comparison["within_absolute_tolerance"] is True
    assert comparison["max_abs_difference"] <= AUDIT.ARCHIVED_ABS_TOL


def test_separate_legacy_reproduction_is_bit_exact() -> None:
    payload = _load("legacy_reproduction.json")
    archived = json.loads(AUDIT.ARCHIVED_PATH.read_text(encoding="utf-8"))
    assert payload["archived_sha256"] == AUDIT.ARCHIVED_SHA256
    assert payload["comparison"]["exact"] is True
    assert payload["comparison"]["max_abs_difference"] == 0.0
    assert payload["result"] == archived


def test_mutation_summary_meets_predeclared_counts(raw: dict, results: dict) -> None:
    report = AUDIT.run_mutations(raw, results)
    summary = report["summary"]
    assert summary["mutation_count"] == 16
    assert summary["legacy_raw_rule_false_accepts"] >= 12
    assert summary["legacy_summary_rule_false_accepts"] >= 12
    assert summary["strict_gate_rejects"] == 16


@pytest.mark.parametrize("name", AUDIT.MUTATION_NAMES)
def test_predeclared_mutation_is_rejected(name: str, raw: dict, results: dict) -> None:
    mutated_raw = copy.deepcopy(raw)
    mutated_results = copy.deepcopy(results)
    AUDIT.apply_mutation(name, mutated_raw, mutated_results)
    with pytest.raises(AUDIT.GateError):
        AUDIT.validate_evidence(
            mutated_raw,
            mutated_results,
            expected_config=AUDIT.AUDIT_CONFIG,
            require_archived=True,
        )


def test_legacy_rule_accepts_late_nan_counterexample(raw: dict, results: dict) -> None:
    mutated_raw = copy.deepcopy(raw)
    mutated_results = copy.deepcopy(results)
    AUDIT.apply_mutation("ad_hull_late_nan", mutated_raw, mutated_results)
    mutated_results["raw_audit_sha256"] = AUDIT._sha256_bytes(AUDIT._canonical_bytes(mutated_raw))
    assert AUDIT._legacy_pass_from_raw(mutated_raw) is True
    assert AUDIT._legacy_summary_pass(mutated_results) is True
    with pytest.raises(AUDIT.GateError, match="finite"):
        AUDIT.validate_evidence(
            mutated_raw,
            mutated_results,
            expected_config=AUDIT.AUDIT_CONFIG,
            require_archived=True,
        )


def test_strict_gate_rejects_boolean_gradient(raw: dict, results: dict) -> None:
    mutated_raw = copy.deepcopy(raw)
    mutated_results = copy.deepcopy(results)
    AUDIT.apply_mutation("boolean_gradient", mutated_raw, mutated_results)
    with pytest.raises(AUDIT.GateError):
        AUDIT.validate_evidence(
            mutated_raw,
            mutated_results,
            expected_config=AUDIT.AUDIT_CONFIG,
            require_archived=True,
        )


def test_strict_gate_rejects_raw_hash_change(raw: dict, results: dict) -> None:
    mutated = copy.deepcopy(results)
    mutated["raw_audit_sha256"] = "0" * 64
    with pytest.raises(AUDIT.GateError, match="raw_audit_sha256"):
        AUDIT.validate_evidence(raw, mutated, expected_config=AUDIT.AUDIT_CONFIG, require_archived=True)


def test_strict_gate_rejects_relaxed_threshold(raw: dict, results: dict) -> None:
    mutated = copy.deepcopy(results)
    mutated["thresholds"]["ad_fd_rel"] = 0.05
    with pytest.raises(AUDIT.GateError, match="thresholds"):
        AUDIT.validate_evidence(raw, mutated, expected_config=AUDIT.AUDIT_CONFIG, require_archived=True)


def test_relative_error_rejects_nonfinite_and_boolean() -> None:
    with pytest.raises(AUDIT.GateError):
        AUDIT._relative_error(math.nan, 1.0)
    with pytest.raises(AUDIT.GateError):
        AUDIT._relative_error(True, 1.0)


def test_ranking_ties_follow_parameter_order() -> None:
    grads = {name: 0.0 for name in AUDIT.PARAMS}
    assert AUDIT._ranking(grads) == list(AUDIT.PARAMS)


def test_report_contains_raw_numbers_and_limitations() -> None:
    report = (EVIDENCE_DIR / "report.md").read_text(encoding="utf-8")
    assert "Baseline Cd:" in report
    assert "16/16" in report
    assert "does not establish steady SUBOFF" in report
    assert "pending independent review" in report


def test_real_smoke_run_and_cli_check(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke"
    cmd = [
        sys.executable,
        str(TOOL_PATH),
        "run",
        "--L",
        "8",
        "--steps",
        "2",
        "--threads",
        "1",
        "--out-dir",
        str(out_dir),
    ]
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    check_cmd = [
        sys.executable,
        str(TOOL_PATH),
        "check",
        "--raw",
        str(out_dir / "raw_audit.json"),
        "--results",
        str(out_dir / "results.json"),
        "--smoke",
    ]
    checked = subprocess.run(check_cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert checked.returncode == 0, checked.stderr
    assert '"overall_pass": true' in checked.stdout


def test_cli_check_fails_closed_on_corrupted_results(tmp_path: Path, raw: dict, results: dict) -> None:
    corrupted = copy.deepcopy(results)
    corrupted["fd_grads"]["r_over_l"] += 1.0
    raw_path = tmp_path / "raw.json"
    result_path = tmp_path / "results.json"
    raw_path.write_text(json.dumps(raw), encoding="utf-8")
    result_path.write_text(json.dumps(corrupted), encoding="utf-8")
    cmd = [
        sys.executable,
        str(TOOL_PATH),
        "check",
        "--raw",
        str(raw_path),
        "--results",
        str(result_path),
    ]
    checked = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert checked.returncode == 1
