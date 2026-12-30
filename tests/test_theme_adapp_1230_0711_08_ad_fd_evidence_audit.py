"""Regression tests for the independent AD/FD evidence-gate audit."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools import theme_adapp_1230_0711_08_ad_fd_evidence_audit as audit

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "theme_adapp_1230_0711_08" / "evidence.json"
REPORT = ROOT / "docs" / "theme_adapp_1230_0711_08" / "REPORT.md"
TOOL = ROOT / "tools" / "theme_adapp_1230_0711_08_ad_fd_evidence_audit.py"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_real_seven_case_evidence_is_strictly_accepted(evidence: dict) -> None:
    assert audit.strict_failures(evidence, ROOT) == []


@pytest.mark.parametrize("name", ["original", "deep_copy", "reversed_keys", "json_roundtrip"])
def test_legal_controls_are_accepted(evidence: dict, name: str) -> None:
    result = evidence["audit"]["controls"][name]
    assert result["accepted"] is True
    assert result["failures"] == []


@pytest.mark.parametrize("name", audit.MUTATION_NAMES)
def test_predeclared_mutation_is_strictly_rejected(evidence: dict, name: str) -> None:
    mutated = audit.apply_mutation(name, evidence)
    failures = audit.strict_failures(mutated, ROOT)
    assert failures
    assert evidence["audit"]["mutations"][name]["strict_accepted"] is False


def test_legacy_gate_false_accepts_at_least_sixteen_without_crashing(evidence: dict) -> None:
    summary = evidence["audit"]["summary"]
    assert summary["mutations_legacy_false_accepts"] >= 16
    assert summary["mutations_legacy_crashes"] == 0


def test_predeclared_mutation_counts_are_exact(evidence: dict) -> None:
    summary = evidence["audit"]["summary"]
    assert summary["cases_total"] == 7
    assert summary["controls_total"] == 4
    assert summary["controls_strict_accepted"] == 4
    assert summary["mutations_total"] == 20
    assert summary["mutations_strict_rejected"] == 20
    assert summary["real_strict_accepted"] is True
    assert evidence["audit"]["audit_verdict"] == "FINDINGS_CONFIRMED"
    assert evidence["audit"]["strict_gate_verdict"] == "PASS"


def test_every_legacy_false_accept_is_recorded(evidence: dict) -> None:
    for name, result in evidence["audit"]["mutations"].items():
        if result["legacy_accepted"]:
            assert result["legacy_crash"] is None
            assert result["strict_failure_count"] >= 1


def test_recomputed_comparisons_match_archived_values(evidence: dict) -> None:
    worst = 0.0
    for row in evidence["cases"]:
        recomputed = audit.recompute_case(row)
        for key, value in recomputed.items():
            if key == "classification":
                assert row["comparisons"][key] == value
            else:
                worst = max(worst, abs(float(row["comparisons"][key]) - float(value)))
    assert worst <= 1.0e-12


def test_recomputed_classification_matches_predeclared_rule(evidence: dict) -> None:
    for row in evidence["cases"]:
        recomputed = audit.recompute_case(row)
        assert recomputed["classification"] == row["comparisons"]["classification"]


def test_recomputed_best_fp32_sweep_step_matches(evidence: dict) -> None:
    for row in evidence["cases"]:
        recomputed = audit.recompute_case(row)
        assert recomputed["fd32_sweep_best_h_rel"] == row["comparisons"]["fd32_sweep_best_h_rel"]
        assert recomputed["fd32_sweep_best_rel_to_fd64"] == row["comparisons"]["fd32_sweep_best_rel_to_fd64"]


def test_summary_is_recomputed_from_cases(evidence: dict) -> None:
    rows = evidence["cases"]
    summary = evidence["summary"]
    assert summary["case_count"] == len(rows)
    assert summary["max_adjoint64_vs_fd64_rel"] == max(
        row["comparisons"]["adjoint64_vs_fd64_rel"] for row in rows
    )
    assert summary["max_adjoint32_vs_fd64_rel"] == max(
        row["comparisons"]["adjoint32_vs_fd64_rel"] for row in rows
    )
    assert summary["max_fd32_vs_fd64_rel"] == max(
        row["comparisons"]["fd32_vs_fd64_rel"] for row in rows
    )
    assert summary["raw_ad32_fd32_mismatch_count"] == sum(
        row["comparisons"]["raw_adjoint32_vs_fd32_rel"] > audit.RAW_AD32_FD32_MAX for row in rows
    )


def test_case_registry_is_exact_and_unique(evidence: dict) -> None:
    keys = [row["key"] for row in evidence["cases"]]
    assert len(keys) == len(set(keys)) == 7
    assert set(keys) == set(audit.CASE_SPECS)


def test_provenance_subject_hashes_are_bound(evidence: dict) -> None:
    provenance = evidence["provenance"]
    assert len(provenance["source_commit"]) == 40
    assert provenance["harness_sha256"] == audit._sha256_file(audit.HARNESS)
    assert provenance["source_evidence_sha256"] == audit._sha256_file(audit.LEGACY_EVIDENCE)
    for name, digest in provenance["subject_sha256"].items():
        assert digest == audit._sha256_file(ROOT / name)


def test_strict_gate_rejects_provenance_hash_mismatch(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["provenance"]["subject_sha256"]["src/tensorlbm/suboff_ad.py"] = "0" * 64
    failures = audit.strict_failures(mutated, ROOT)
    assert any("subject_hash_mismatch" in failure for failure in failures)


def test_strict_gate_rejects_threshold_tamper(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["preregistration"]["adjoint64_vs_fd64_max"] = 1.0
    assert any("preregistration:mismatch" in failure for failure in audit.strict_failures(mutated, ROOT))


def test_strict_gate_rejects_nan_comparison(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["cases"][0]["comparisons"]["adjoint64_vs_fd64_rel"] = float("nan")
    failures = audit.strict_failures(mutated, ROOT)
    assert any("nonfinite_or_negative" in failure for failure in failures)


def test_strict_gate_rejects_negative_error(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["cases"][0]["comparisons"]["adjoint64_vs_fd64_rel"] = -1.0
    assert any("nonfinite_or_negative" in failure for failure in audit.strict_failures(mutated, ROOT))


def test_strict_gate_rejects_method_gradient_tamper(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["cases"][0]["methods"]["fd64"]["gradient"] = 123.0
    failures = audit.strict_failures(mutated, ROOT)
    assert any("comparison_mismatch" in failure for failure in failures)


def test_strict_gate_rejects_self_asserted_roundoff_cover(evidence: dict) -> None:
    mutated = copy.deepcopy(evidence)
    mutated["cases"][0]["comparisons"]["fd32_vs_fd64_rel"] = 0.5
    mutated["cases"][0]["comparisons"]["classification"] = "rounding_limited"
    failures = audit.strict_failures(mutated, ROOT)
    assert any("classification_mismatch" in failure for failure in failures)


@pytest.mark.parametrize("payload", [None, [], {}, {"cases": None}, {"schema": audit.SCHEMA}])
def test_strict_gate_fails_closed_on_malformed_payload(payload: object) -> None:
    failures = audit.strict_failures(payload, ROOT)
    assert failures


def test_relative_error_zero_contract() -> None:
    assert audit._relative_error(0.0, 0.0) == 0.0
    assert audit._relative_error(2.0, 1.0) == pytest.approx(0.5)
    assert audit._relative_error(-2.0, 1.0) == pytest.approx(1.5)


def test_roundoff_bound_grows_when_step_shrinks() -> None:
    coarse = audit._roundoff_bound(1.0, 1.0e-2, 1.0e-4, audit.EPS32, 1.0)
    fine = audit._roundoff_bound(1.0, 1.0e-4, 1.0e-4, audit.EPS32, 1.0)
    assert fine > coarse


def test_report_contains_predeclared_counts_and_limitations(evidence: dict) -> None:
    report = audit.render_report(evidence)
    assert "20/20" in report
    assert "4/4" in report
    assert ">=16/20" in report
    assert "not applicable" in report
    assert "request changes" in report
    assert REPORT.read_text(encoding="utf-8") == report


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_check_cli_accepts_committed_evidence() -> None:
    completed = _run_cli("--check", str(EVIDENCE))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["accepted"] is True
    assert payload["failures"] == []


def test_check_cli_rejects_tampered_evidence(tmp_path: Path) -> None:
    data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    mutated = audit.apply_mutation("method_gradient_tamper", data)
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(mutated), encoding="utf-8")
    completed = _run_cli("--check", str(path))
    assert completed.returncode == 1, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["accepted"] is False
    assert payload["failures"]


def test_check_cli_rejects_nan_without_crashing(tmp_path: Path) -> None:
    data = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    mutated = audit.apply_mutation("nan_comparison", data)
    path = tmp_path / "nan.json"
    path.write_text(json.dumps(mutated), encoding="utf-8")
    completed = _run_cli("--check", str(path))
    assert completed.returncode == 1, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["accepted"] is False
    assert payload["failures"]


def test_no_nonfinite_values_are_serialized_in_committed_evidence(evidence: dict) -> None:
    text = EVIDENCE.read_text(encoding="utf-8")
    assert "NaN" not in text
    assert "Infinity" not in text
    json.dumps(evidence, allow_nan=False)


def test_physical_accuracy_claim_is_not_overstated(evidence: dict) -> None:
    report = audit.render_report(evidence)
    assert "No physical drag baseline is used" in report
    assert "engineering acceptance remains pending independent verification" in report.lower()
    assert math.isfinite(evidence["summary"]["max_adjoint64_vs_fd64_rel"])
