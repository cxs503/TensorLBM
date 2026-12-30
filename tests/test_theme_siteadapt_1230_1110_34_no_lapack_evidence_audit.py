"""Regression and adversarial tests for the no-LAPACK evidence audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme_siteadapt_1230_1110_34_no_lapack_evidence_audit.py"
SPEC = importlib.util.spec_from_file_location("no_lapack_evidence_audit_under_test", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
audit_tool = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit_tool
SPEC.loader.exec_module(audit_tool)


@pytest.fixture(scope="session")
def evidence():
    base = audit_tool._load_module(audit_tool.BASE_PATH, "_test_base_no_lapack_smoke")
    cumulant = audit_tool._load_module(
        audit_tool.CUMULANT_PATH, "_test_cumulant_no_lapack_smoke"
    )
    canonical = {
        "base": base.run_suite(threads=1),
        "cumulant": cumulant.run_suite(),
    }
    results = audit_tool.run_audit(canonical)
    return base, cumulant, canonical, results


def test_canonical_reports_pass_old_and_strict(evidence) -> None:
    base, cumulant, canonical, _ = evidence
    for subject, module in (("base", base), ("cumulant", cumulant)):
        module.validate_report(canonical[subject])
    audit_tool.strict_validate_base(base, canonical["base"])
    audit_tool.strict_validate_cumulant(cumulant, canonical["cumulant"])


def test_audit_metrics_meet_predeclared_thresholds(evidence) -> None:
    *_, results = evidence
    assert results["disposition"] == "request_changes"
    assert results["metrics"] == {
        "canonical_reports_accepted": 2,
        "mutations": 12,
        "old_false_accepts": 12,
        "strict_rejections": 12,
        "strict_false_accepts": 0,
    }


@pytest.mark.parametrize("name", audit_tool.MUTATION_NAMES)
def test_old_validator_false_accepts_each_semantic_mutation(evidence, name: str) -> None:
    *_, results = evidence
    row = next(item for item in results["mutation_rows"] if item["name"] == name)
    assert row["old_validator_accepted"] is True
    assert row["old_validator_error"] is None


@pytest.mark.parametrize("name", audit_tool.MUTATION_NAMES)
def test_strict_validator_rejects_each_semantic_mutation(evidence, name: str) -> None:
    *_, results = evidence
    row = next(item for item in results["mutation_rows"] if item["name"] == name)
    assert row["strict_validator_accepted"] is False
    assert row["strict_validator_error"]["type"] == "ValueError"


def test_strict_base_rejects_output_hash_drift(evidence) -> None:
    base, _, canonical, _ = evidence
    changed = copy.deepcopy(canonical["base"])
    audit_tool._mutate_base_gemm_output_hash(base, changed)
    base.validate_report(changed)
    with pytest.raises(ValueError, match="gemm.output_sha256"):
        audit_tool.strict_validate_base(base, changed)


def test_strict_cumulant_rejects_comparison_metric_drift(evidence) -> None:
    _, cumulant, canonical, _ = evidence
    changed = copy.deepcopy(canonical["cumulant"])
    changed["comparison"]["collision_output_relative_difference"] = 0.0
    changed["comparison"]["passed"] = True
    cumulant.validate_report(changed)
    with pytest.raises(ValueError, match="comparison mismatch"):
        audit_tool.strict_validate_cumulant(cumulant, changed)


def test_strict_cumulant_rejects_extra_runtime_call_label(evidence) -> None:
    _, cumulant, canonical, _ = evidence
    changed = copy.deepcopy(canonical["cumulant"])
    changed["runtime_lapack_calls"]["no_lapack"]["unexpected.linalg.call"] = 0
    cumulant.validate_report(changed)
    with pytest.raises(ValueError, match="runtime call labels"):
        audit_tool.strict_validate_cumulant(cumulant, changed)


def test_strict_base_rejects_extra_metric_field(evidence) -> None:
    base, _, canonical, _ = evidence
    changed = copy.deepcopy(canonical["base"])
    audit_tool._base_metrics(changed, "control", "gemm")["unexpected_metric"] = 1.0
    base.validate_report(changed)
    with pytest.raises(ValueError, match="gemm fields"):
        audit_tool.strict_validate_base(base, changed)


def test_mutation_names_are_unique_and_complete(evidence) -> None:
    *_, results = evidence
    assert len(audit_tool.MUTATION_NAMES) == len(set(audit_tool.MUTATION_NAMES)) == 12
    assert tuple(row["name"] for row in results["mutation_rows"]) == audit_tool.MUTATION_NAMES
    assert set(audit_tool.MUTATIONS) == set(audit_tool.MUTATION_NAMES)


def test_reference_qualification_is_explicit(evidence) -> None:
    *_, results = evidence
    assert "not experimental data" in results["reference_qualification"]
    assert "real no-LAPACK wheel installation" in results["checks_not_run"]
    assert "production SUBOFF C_T run" in results["checks_not_run"]


def test_check_saved_accepts_current_evidence(evidence, tmp_path: Path) -> None:
    *_, results = evidence
    results_path = tmp_path / "results.json"
    verdict_path = tmp_path / "verdict.json"
    audit_tool._write_json(results_path, results)
    audit_tool._write_json(verdict_path, audit_tool._verdict(results, results_path))
    checked = audit_tool.check_saved(results_path, verdict_path)
    assert checked["metrics"] == results["metrics"]


def test_check_saved_rejects_tampered_metrics(evidence, tmp_path: Path, monkeypatch) -> None:
    *_, results = evidence
    saved = copy.deepcopy(results)
    saved["metrics"]["old_false_accepts"] = 0
    results_path = tmp_path / "results.json"
    audit_tool._write_json(results_path, saved)
    monkeypatch.setattr(audit_tool, "run_audit", lambda: copy.deepcopy(results))
    with pytest.raises(ValueError, match="metrics drift"):
        audit_tool.check_saved(results_path)


def test_results_are_json_serializable_without_nonfinite_values(evidence) -> None:
    *_, results = evidence
    text = json.dumps(results, allow_nan=False, sort_keys=True)
    assert json.loads(text)["schema"] == audit_tool.AUDIT_SCHEMA
