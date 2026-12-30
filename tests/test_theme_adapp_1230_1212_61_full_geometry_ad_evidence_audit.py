from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "tools/theme-adapp-1230-1212-61_full_geometry_ad_evidence_audit.py"
SPEC = importlib.util.spec_from_file_location("full_geometry_evidence_audit", AUDIT_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


@pytest.fixture(scope="module")
def diagnostic() -> dict:
    return json.loads((ROOT / AUDIT.CANONICAL_DIAGNOSTIC).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def original() -> dict:
    return json.loads((ROOT / AUDIT.CANONICAL_ORIGINAL).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def producer():
    return AUDIT._load_producer()


def test_predeclared_mutation_set_is_exact() -> None:
    assert len(AUDIT.MUTATIONS) == 33
    assert len(set(AUDIT.MUTATIONS)) == 33
    assert AUDIT.MUTATIONS[0] == "config_L"
    assert AUDIT.MUTATIONS[-1] == "wall_seconds_negative"


def test_diagnostic_is_integrity_valid_and_acceptance_passes(diagnostic) -> None:
    assert AUDIT.validation_problems(diagnostic, check_hashes=True) == []
    assert diagnostic["overall_pass"] is True


def test_original_is_integrity_valid_but_honest_failure(original) -> None:
    assert AUDIT.validation_problems(original, check_hashes=True) == []
    assert original["overall_pass"] is False
    assert original["checks"]["all_ad_fd_steps_pass"] is False


def test_independent_recompute_matches_canonical(diagnostic) -> None:
    derived, max_difference = AUDIT.independent_recompute(diagnostic)
    assert max_difference <= 1.0e-12
    assert derived["fd_metrics"] == diagnostic["fd_metrics"]
    assert derived["cross_solver"] == diagnostic["cross_solver"]
    assert derived["controls"] == diagnostic["controls"]
    assert derived["checks"] == diagnostic["checks"]


@pytest.mark.parametrize("mutation", AUDIT.MUTATIONS)
def test_predeclared_mutation_is_old_false_accept_and_strict_reject(
    diagnostic, producer, mutation
) -> None:
    mutated = AUDIT.apply_mutation(diagnostic, mutation)
    old_problems = producer.validation_problems(mutated, check_hashes=True)
    strict_problems = AUDIT.validation_problems(mutated, check_hashes=True)
    assert old_problems == [], mutation
    assert strict_problems, mutation


def test_audit_summary_matches_predeclared_acceptance(diagnostic) -> None:
    audit = AUDIT.run_audit()
    assert audit["summary"] == {
        "mutation_count": 33,
        "old_false_accepts": 33,
        "strict_rejects": 33,
        "canonical_integrity_accepts": 2,
        "expected_result": True,
    }
    assert audit["canonical_artifacts"]["diagnostic"]["acceptance_pass"] is True
    assert audit["canonical_artifacts"]["original"]["acceptance_pass"] is False
    assert audit["independent_recompute_max_relative_difference"] <= 1.0e-12


def test_cli_check_accepts_diagnostic(diagnostic, tmp_path, capsys) -> None:
    path = tmp_path / "diagnostic.json"
    path.write_text(json.dumps(diagnostic), encoding="utf-8")
    assert AUDIT.main(["--check", "--output", str(path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["acceptance_pass"] is True


def test_cli_check_rejects_representative_mutation(diagnostic, tmp_path, capsys) -> None:
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(AUDIT.apply_mutation(diagnostic, "fd_plus_loss")), encoding="utf-8")
    assert AUDIT.main(["--check", "--output", str(path)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["integrity_ok"] is False


def test_cli_check_allow_failed_preserves_original_semantics(original, tmp_path, capsys) -> None:
    path = tmp_path / "original.json"
    path.write_text(json.dumps(original), encoding="utf-8")
    assert AUDIT.main(["--check", "--allow-failed", "--output", str(path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["integrity_ok"] is True
    assert payload["acceptance_pass"] is False
    assert payload["overall_pass"] is False


def test_cli_audit_writes_machine_and_human_reports(tmp_path, capsys) -> None:
    audit_path = tmp_path / "audit.json"
    report_path = tmp_path / "REPORT.md"
    assert AUDIT.main(["--audit", "--audit-output", str(audit_path), "--markdown", str(report_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["expected_result"] is True
    assert json.loads(audit_path.read_text(encoding="utf-8"))["summary"] == summary
    report = report_path.read_text(encoding="utf-8")
    assert "33/33" in report
    assert "request changes to the original evidence gate" in report


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_config",
        "config_not_object",
        "config_steps_not_integer",
        "empty_force_history",
        "extra_gradient_parameter",
        "nan_loss",
        "bad_source_hash",
        "fd_row_missing_field",
        "checks_not_object",
        "overall_not_boolean",
    ],
)
def test_malformed_evidence_fails_closed(diagnostic, mutation) -> None:
    mutated = copy.deepcopy(diagnostic)
    if mutation == "missing_config":
        mutated.pop("config")
    elif mutation == "config_not_object":
        mutated["config"] = None
    elif mutation == "config_steps_not_integer":
        mutated["config"]["steps"] = "thirty"
    elif mutation == "empty_force_history":
        mutated["full_ad_gemm"]["force_history"] = []
    elif mutation == "extra_gradient_parameter":
        mutated["full_ad_gemm"]["gradients"]["extra"] = 1.0
    elif mutation == "nan_loss":
        mutated["full_ad_gemm"]["loss"] = float("nan")
    elif mutation == "bad_source_hash":
        mutated["source"]["adapter_sha256"] = "0" * 64
    elif mutation == "fd_row_missing_field":
        mutated["fd"]["1e-05"]["sail_scale"].pop("plus_loss")
    elif mutation == "checks_not_object":
        mutated["checks"] = []
    elif mutation == "overall_not_boolean":
        mutated["overall_pass"] = "true"
    problems = AUDIT.validation_problems(mutated, check_hashes=True)
    assert problems, mutation


def test_report_contains_required_audit_sections() -> None:
    audit = AUDIT.run_audit()
    report = AUDIT.render_report(audit)
    for heading in (
        "## 1. Case and contract",
        "## 2. Method",
        "## 3. Results",
        "## 4. Severity-ranked findings",
        "## 5. Checks not run and limitations",
        "## 6. Error judgment and disposition",
    ):
        assert heading in report
    assert "Experimental/reference C_T error is **not assessed**" in report
    assert "pending independent review" in report
