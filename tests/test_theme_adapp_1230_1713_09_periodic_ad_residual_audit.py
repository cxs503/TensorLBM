"""Regression tests for the residual periodic-AD evidence audit."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tensorlbm import theme_adapp_1230_1713_09_periodic_ad_residual_audit as gate

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "docs" / "theme-adapp-1230-1713-09" / "evidence.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _case(evidence: dict, name: str = "canonical_w2") -> dict:
    return evidence["controls"][name]


def _strict_case(evidence: dict, case: dict, name: str = "canonical_w2") -> tuple[bool, list[str]]:
    legacy_subject = {
        path: evidence["subject_sha256"][path] for path in gate.legacy.SUBJECT_PATHS
    }
    return gate.strict_case_gate(
        case,
        evidence["source_commit"],
        legacy_subject,
        expected_control=name,
    )


def _evaluate(evidence: dict, name: str) -> dict:
    legacy_subject = {
        path: evidence["subject_sha256"][path] for path in gate.legacy.SUBJECT_PATHS
    }
    return gate._evaluate_mutation(
        evidence,
        name,
        evidence["source_commit"],
        evidence["subject_sha256"],
        legacy_subject,
    )


def test_bundle_gate_accepts_canonical_evidence(evidence: dict) -> None:
    accepted, reasons = gate.strict_bundle_gate(evidence)
    assert accepted, reasons


@pytest.mark.parametrize("name", [item[0] for item in gate.LEGAL_CONTROLS])
def test_legal_controls_are_strictly_accepted(evidence: dict, name: str) -> None:
    accepted, reasons = _strict_case(evidence, _case(evidence, name), name)
    assert accepted, reasons


@pytest.mark.parametrize("name", [item[0] for item in gate.LEGAL_CONTROLS])
def test_rank_records_recompute_to_summary(evidence: dict, name: str) -> None:
    case = _case(evidence, name)
    recomputed = gate.recompute_case(case)
    assert case["recomputation"]["max_abs_error"] <= 1.0e-12
    for key in gate.legacy.SUMMARY_METRIC_KEYS:
        assert abs(case["summary"]["metrics"][key] - recomputed["metrics"][key]) <= 1.0e-12
    for key in gate.legacy.RAW_SCALAR_KEYS:
        assert abs(case["summary"]["metrics"][key] - recomputed["metrics"][key]) <= 1.0e-12


@pytest.mark.parametrize("name", [item[0] for item in gate.LEGAL_CONTROLS])
def test_per_rank_tau_gradients_are_independently_recomputed(evidence: dict, name: str) -> None:
    residual = _case(evidence, name)["residual_recomputation"]
    assert residual["method"] == "unsharded-per-cell-tau-adjoint/v1"
    assert residual["rank_grad_tau_max_abs_error"] <= 1.0e-12
    assert len(residual["ranks"]) == _case(evidence, name)["summary"]["config"]["world_size"]


@pytest.mark.parametrize("name", gate.MUTATIONS)
def test_preceding_gate_false_accepts_each_residual_mutation(evidence: dict, name: str) -> None:
    result = _evaluate(evidence, name)
    assert result["naive_accepted"] is True


@pytest.mark.parametrize("name", gate.MUTATIONS)
def test_cumulative_gate_rejects_each_residual_mutation(evidence: dict, name: str) -> None:
    result = _evaluate(evidence, name)
    assert result["strict_accepted"] is False
    assert result["reasons"] == gate.FINDING_REASON_CODES[name]


def test_archived_findings_match_fresh_gate_results(evidence: dict) -> None:
    for name in gate.MUTATIONS:
        assert evidence["findings"][name] == _evaluate(evidence, name)


def test_summary_counts_are_exact(evidence: dict) -> None:
    assert evidence["summary"] == {
        "n_controls": 4,
        "n_controls_accepted": 4,
        "n_mutations": 16,
        "n_naive_false_accepts": 16,
        "n_strict_rejections": 16,
        "max_recompute_abs_error": 0.0,
    }
    assert evidence["passed"] is True


def test_reason_code_contract_is_complete(evidence: dict) -> None:
    assert tuple(gate.FINDING_REASON_CODES) == gate.MUTATIONS
    assert all(gate.FINDING_REASON_CODES[name] for name in gate.MUTATIONS)
    assert evidence["predeclared"]["invalid_variants"] == list(gate.MUTATIONS)


def test_report_injects_counts_and_limitations(evidence: dict) -> None:
    report = gate.render_report(evidence)
    assert "4/4" in report
    assert "16/16" in report
    assert "not applicable" in report
    assert "pending independent verification" in report
    assert "multi-node rendezvous" in report


def test_strict_gate_rejects_nan_metric(evidence: dict) -> None:
    case = copy.deepcopy(_case(evidence))
    case["summary"]["metrics"]["distributed_final_rel_error"] = float("nan")
    accepted, reasons = _strict_case(evidence, case)
    assert not accepted
    assert "nonfinite_metric" in reasons


def test_strict_gate_rejects_infinite_raw_scalar(evidence: dict) -> None:
    case = copy.deepcopy(_case(evidence))
    case["summary"]["metrics"]["ad_tau"] = float("inf")
    accepted, reasons = _strict_case(evidence, case)
    assert not accepted
    assert "nonfinite_metric" in reasons


def test_strict_gate_rejects_relaxed_threshold(evidence: dict) -> None:
    case = copy.deepcopy(_case(evidence))
    case["summary"]["thresholds"]["distributed_final_rel_error"] = 1.0e-3
    accepted, reasons = _strict_case(evidence, case)
    assert not accepted
    assert "thresholds_mismatch" in reasons


def test_strict_gate_rejects_missing_rank(evidence: dict) -> None:
    case = copy.deepcopy(_case(evidence))
    case["ranks"].pop()
    accepted, reasons = _strict_case(evidence, case)
    assert not accepted
    assert "rank_count_mismatch" in reasons


def test_strict_gate_rejects_bad_halo_calls(evidence: dict) -> None:
    case = copy.deepcopy(_case(evidence))
    case["summary"]["halo_forward_calls"][0] += 1
    accepted, reasons = _strict_case(evidence, case)
    assert not accepted
    assert "halo_forward_calls_mismatch" in reasons


def test_strict_gate_rejects_bad_shard_plan_even_with_updated_hash(evidence: dict) -> None:
    case = copy.deepcopy(_case(evidence))
    case["ranks"][0]["z0"] += 1
    case["rank_sha256"]["0"] = gate.legacy._canonical_hash(case["ranks"][0])
    accepted, reasons = _strict_case(evidence, case)
    assert not accepted
    assert "rank_0_plan_mismatch" in reasons


def test_strict_gate_rejects_rank_hash_mismatch(evidence: dict) -> None:
    case = copy.deepcopy(_case(evidence))
    case["ranks"][0]["loss"] += 1.0e-3
    accepted, reasons = _strict_case(evidence, case)
    assert not accepted
    assert "rank_0_hash_mismatch" in reasons


def test_strict_gate_rejects_forged_subject_hash(evidence: dict) -> None:
    case = copy.deepcopy(_case(evidence))
    case["subject_sha256"][gate.legacy.SUBJECT_PATHS[0]] = "0" * 64
    accepted, reasons = _strict_case(evidence, case)
    assert not accepted
    assert "subject_manifest_mismatch" in reasons


def test_strict_gate_rejects_world_size_larger_than_nz(evidence: dict) -> None:
    case = copy.deepcopy(_case(evidence))
    case["summary"]["config"]["world_size"] = 7
    accepted, reasons = _strict_case(evidence, case)
    assert not accepted
    assert "config_world_size_exceeds_nz" in reasons


def test_bundle_gate_rejects_tampered_finding(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["findings"]["rank_halo_forward_count"]["reasons"] = ["forged"]
    accepted, reasons = gate.strict_bundle_gate(tampered, validate_findings=False)
    assert not accepted
    assert "finding_rank_halo_forward_count_reasons_mismatch" in reasons


def test_bundle_gate_rejects_tampered_legal_result(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["legal_results"]["canonical_w2"] = {"accepted": False, "reasons": ["forged"]}
    accepted, reasons = gate.strict_bundle_gate(tampered, validate_findings=False)
    assert not accepted
    assert "legal_results_mismatch" in reasons


def test_bundle_gate_rejects_duplicated_control(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["controls"]["uneven_w3"] = copy.deepcopy(tampered["controls"]["canonical_w2"])
    accepted, reasons = gate.strict_bundle_gate(tampered, validate_findings=False)
    assert not accepted
    assert any(reason.startswith("control_uneven_w3:") for reason in reasons)


def test_bundle_gate_rejects_forged_source_commit(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["source_commit"] = "1" * 40
    for case in tampered["controls"].values():
        case["source_commit"] = "1" * 40
    accepted, reasons = gate.strict_bundle_gate(tampered, validate_findings=False)
    assert not accepted
    assert "bundle_source_commit_manifest_mismatch" in reasons


def test_unknown_mutation_is_rejected(evidence: dict) -> None:
    with pytest.raises(KeyError):
        gate.apply_mutation(evidence, "not_predeclared")
