"""Regression tests for the periodic-AD nested-contract residual audit."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tensorlbm import theme_adapp_1230_2027_44_periodic_ad_nested_audit as gate

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "docs" / "theme-adapp-1230-2027-44" / "evidence.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def mutation_results(evidence: dict) -> dict[str, dict]:
    return gate._evaluate_mutations(
        evidence, evidence["source_commit"], evidence["subject_sha256"]
    )


def _strict_case(evidence: dict, case: dict, name: str) -> tuple[bool, list[str]]:
    legacy_subject = {
        path: evidence["subject_sha256"][path] for path in gate.TARGET_CASE_SUBJECT_PATHS
    }
    return gate.strict_case_gate(
        case, evidence["target"]["source_commit"], legacy_subject, expected_control=name
    )


def test_bundle_gate_accepts_canonical_evidence(evidence: dict) -> None:
    accepted, reasons = gate.strict_bundle_gate(evidence)
    assert accepted, reasons


def test_target_bundle_is_the_real_preceding_collector_output(evidence: dict) -> None:
    assert evidence["target_module"] == gate.legacy.AUDIT_MODULE
    assert evidence["target"]["schema"] == gate.legacy.SCHEMA
    assert set(evidence["target"]["controls"]) == set(gate.CONTROL_BY_NAME)


@pytest.mark.parametrize("name", [item[0] for item in gate.LEGAL_CONTROLS])
def test_legal_controls_are_strictly_accepted(evidence: dict, name: str) -> None:
    case = evidence["target"]["controls"][name]
    accepted, reasons = _strict_case(evidence, case, name)
    assert accepted, reasons


@pytest.mark.parametrize("name", gate.MUTATIONS)
def test_preceding_default_gate_false_accepts_each_mutation(
    evidence: dict, mutation_results: dict[str, dict], name: str
) -> None:
    assert mutation_results[name]["naive_accepted"] is True


@pytest.mark.parametrize("name", gate.MUTATIONS)
def test_cumulative_gate_rejects_each_mutation(
    evidence: dict, mutation_results: dict[str, dict], name: str
) -> None:
    result = mutation_results[name]
    assert result["strict_accepted"] is False
    assert result["reasons"] == gate.FINDING_REASON_CODES[name]


def test_archived_findings_match_fresh_gate_results(
    evidence: dict, mutation_results: dict[str, dict]
) -> None:
    for name in gate.MUTATIONS:
        assert evidence["findings"][name] == mutation_results[name]


def test_summary_counts_are_exact(evidence: dict) -> None:
    assert evidence["summary"] == {
        "n_controls": 4,
        "n_controls_accepted": 4,
        "n_mutations": 12,
        "n_naive_false_accepts": 12,
        "n_strict_rejections": 12,
        "max_recompute_abs_error": 0.0,
    }
    assert evidence["passed"] is True


def test_predeclared_contract_is_exact(evidence: dict) -> None:
    assert evidence["predeclared"] == gate._expected_predeclared()
    assert evidence["predeclared"]["max_elapsed_s"] == 120.0


def test_reason_code_contract_is_complete(evidence: dict) -> None:
    assert tuple(gate.FINDING_REASON_CODES) == gate.MUTATIONS
    assert all(gate.FINDING_REASON_CODES[name] for name in gate.MUTATIONS)


def test_report_injects_counts_and_limitations(evidence: dict) -> None:
    report = gate.render_report(evidence)
    assert "4/4" in report
    assert "12/12" in report
    assert "not applicable" in report
    assert "pending independent verification" in report
    assert "multi-node rendezvous" in report


def test_strict_gate_rejects_summary_extra_key(evidence: dict) -> None:
    mutated = gate.apply_mutation(evidence, "summary_extra_key")
    accepted, reasons = gate.strict_bundle_gate(mutated, validate_findings=False, validate_target_findings=False)
    assert not accepted
    assert "target_summary_keys_mismatch" in reasons


def test_strict_gate_rejects_float_counts(evidence: dict) -> None:
    mutated = gate.apply_mutation(evidence, "summary_float_counts")
    accepted, reasons = gate.strict_bundle_gate(mutated, validate_findings=False, validate_target_findings=False)
    assert not accepted
    assert "target_summary_count_type" in reasons


def test_strict_gate_rejects_nonboolean_check_flags(evidence: dict) -> None:
    mutated = gate.apply_mutation(evidence, "checks_int")
    accepted, reasons = gate.strict_bundle_gate(mutated, validate_findings=False, validate_target_findings=False)
    assert not accepted
    assert "control_canonical_w2:checks_not_boolean" in reasons


def test_strict_gate_rejects_negative_error_metric(evidence: dict) -> None:
    mutated = gate.apply_mutation(evidence, "metric_negative_tiny")
    accepted, reasons = gate.strict_bundle_gate(mutated, validate_findings=False, validate_target_findings=False)
    assert not accepted
    assert "control_canonical_w2:negative_metric:distributed_final_rel_error" in reasons


def test_strict_gate_rejects_elapsed_above_collector_timeout(evidence: dict) -> None:
    mutated = gate.apply_mutation(evidence, "elapsed_huge")
    accepted, reasons = gate.strict_bundle_gate(mutated, validate_findings=False, validate_target_findings=False)
    assert not accepted
    assert "control_canonical_w2:elapsed_above_limit" in reasons


def test_bundle_gate_rejects_tampered_finding(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["findings"]["summary_extra_key"]["reasons"] = ["forged"]
    accepted, reasons = gate.strict_bundle_gate(tampered, validate_findings=False, validate_target_findings=False)
    assert not accepted
    assert "finding_summary_extra_key_reasons_mismatch" in reasons


def test_unknown_mutation_is_rejected(evidence: dict) -> None:
    with pytest.raises(KeyError):
        gate.apply_mutation(evidence, "not_predeclared")
