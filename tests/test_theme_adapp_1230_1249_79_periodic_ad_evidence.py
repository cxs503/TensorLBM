"""Regression tests for the periodic sharded AD strict evidence gate."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tensorlbm import theme_adapp_1230_1249_79_periodic_ad_evidence as gate

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "docs" / "theme-adapp-1230-1249-79" / "evidence.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _canonical(evidence: dict) -> dict:
    return evidence["controls"]["canonical_w2"]


def _strict(evidence: dict, case: dict) -> tuple[bool, list[str]]:
    return gate.strict_case_gate(
        case,
        evidence["source_commit"],
        evidence["subject_sha256"],
    )


def test_bundle_schema_and_audited_module(evidence: dict) -> None:
    assert evidence["schema"] == gate.SCHEMA
    assert evidence["audited_module"] == "tensorlbm.theme_adapp_1230_0009_37_periodic_distributed"


def test_source_identity_is_complete(evidence: dict) -> None:
    assert len(evidence["source_commit"]) == 40
    assert set(evidence["subject_sha256"]) == set(gate.SUBJECT_PATHS)
    assert all(len(value) == 64 for value in evidence["subject_sha256"].values())


def test_predeclared_contract_is_exact(evidence: dict) -> None:
    pre = evidence["predeclared"]
    assert pre["legal_controls"] == [item[0] for item in gate.LEGAL_CONTROLS]
    assert pre["invalid_variants"] == list(gate.MUTATIONS)
    assert pre["thresholds"] == gate.EXPECTED_THRESHOLDS
    assert pre["metric_abs_tol"] == 1.0e-12
    assert pre["naive_false_accept_target"] == 12
    assert pre["strict_reject_target"] == 12
    assert pre["legal_accept_target"] == 4


@pytest.mark.parametrize("name", [item[0] for item in gate.LEGAL_CONTROLS])
def test_legal_controls_are_strictly_accepted(evidence: dict, name: str) -> None:
    accepted, reasons = _strict(evidence, evidence["controls"][name])
    assert accepted, reasons


@pytest.mark.parametrize("name", [item[0] for item in gate.LEGAL_CONTROLS])
def test_rank_records_recompute_to_summary(evidence: dict, name: str) -> None:
    case = evidence["controls"][name]
    recomputed = gate.recompute_case(case)
    assert case["recomputation"]["max_abs_error"] <= 1.0e-12
    for key in gate.SUMMARY_METRIC_KEYS:
        assert abs(case["summary"]["metrics"][key] - recomputed["metrics"][key]) <= 1.0e-12
    for key in gate.RAW_SCALAR_KEYS:
        assert abs(case["summary"]["metrics"][key] - recomputed["metrics"][key]) <= 1.0e-12


@pytest.mark.parametrize("name", gate.MUTATIONS)
def test_legacy_predicate_false_accepts_each_mutation(evidence: dict, name: str) -> None:
    mutated = gate.apply_mutation(_canonical(evidence), name)
    assert gate.naive_gate(mutated) is True


@pytest.mark.parametrize("name", gate.MUTATIONS)
def test_strict_gate_rejects_each_mutation(evidence: dict, name: str) -> None:
    mutated = gate.apply_mutation(_canonical(evidence), name)
    accepted, reasons = _strict(evidence, mutated)
    assert accepted is False
    assert reasons


def test_archived_findings_match_fresh_gate_results(evidence: dict) -> None:
    for name in gate.MUTATIONS:
        finding = evidence["findings"][name]
        mutated = gate.apply_mutation(_canonical(evidence), name)
        accepted, reasons = _strict(evidence, mutated)
        assert finding["naive_accepted"] is True
        assert finding["strict_accepted"] is False
        assert accepted is False
        assert reasons == finding["reasons"]


def test_bundle_gate_accepts_canonical_evidence(evidence: dict) -> None:
    accepted, reasons = gate.strict_bundle_gate(evidence)
    assert accepted, reasons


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


def test_report_injects_counts_and_limitations(evidence: dict) -> None:
    report = gate.render_report(evidence)
    assert "4/4" in report
    assert "12/12" in report
    assert "not applicable" in report
    assert "pending independent verification" in report
    assert "multi-node rendezvous" in report


def test_strict_gate_rejects_nan_metric(evidence: dict) -> None:
    case = copy.deepcopy(_canonical(evidence))
    case["summary"]["metrics"]["distributed_final_rel_error"] = float("nan")
    accepted, reasons = _strict(evidence, case)
    assert not accepted
    assert "nonfinite_metric" in reasons


def test_strict_gate_rejects_infinite_raw_scalar(evidence: dict) -> None:
    case = copy.deepcopy(_canonical(evidence))
    case["summary"]["metrics"]["ad_tau"] = float("inf")
    accepted, reasons = _strict(evidence, case)
    assert not accepted
    assert "nonfinite_metric" in reasons


def test_strict_gate_rejects_relaxed_threshold(evidence: dict) -> None:
    case = copy.deepcopy(_canonical(evidence))
    case["summary"]["thresholds"]["distributed_final_rel_error"] = 1.0e-3
    accepted, reasons = _strict(evidence, case)
    assert not accepted
    assert "thresholds_mismatch" in reasons


def test_strict_gate_rejects_missing_rank(evidence: dict) -> None:
    case = copy.deepcopy(_canonical(evidence))
    case["ranks"].pop()
    accepted, reasons = _strict(evidence, case)
    assert not accepted
    assert "rank_count_mismatch" in reasons


def test_strict_gate_rejects_bad_halo_calls(evidence: dict) -> None:
    case = copy.deepcopy(_canonical(evidence))
    case["summary"]["halo_forward_calls"][0] += 1
    accepted, reasons = _strict(evidence, case)
    assert not accepted
    assert "halo_forward_calls_mismatch" in reasons


def test_strict_gate_rejects_bad_shard_plan_even_with_updated_hash(evidence: dict) -> None:
    case = copy.deepcopy(_canonical(evidence))
    case["ranks"][0]["z0"] += 1
    case["rank_sha256"]["0"] = gate._canonical_hash(case["ranks"][0])
    accepted, reasons = _strict(evidence, case)
    assert not accepted
    assert "rank_0_plan_mismatch" in reasons


def test_strict_gate_rejects_rank_hash_mismatch(evidence: dict) -> None:
    case = copy.deepcopy(_canonical(evidence))
    case["ranks"][0]["loss"] += 1.0e-3
    accepted, reasons = _strict(evidence, case)
    assert not accepted
    assert "rank_0_hash_mismatch" in reasons


def test_strict_gate_rejects_forged_subject_hash(evidence: dict) -> None:
    case = copy.deepcopy(_canonical(evidence))
    case["subject_sha256"][gate.SUBJECT_PATHS[0]] = "0" * 64
    accepted, reasons = _strict(evidence, case)
    assert not accepted
    assert "subject_manifest_mismatch" in reasons


def test_strict_gate_rejects_world_size_larger_than_nz(evidence: dict) -> None:
    case = copy.deepcopy(_canonical(evidence))
    case["summary"]["config"]["world_size"] = 7
    accepted, reasons = _strict(evidence, case)
    assert not accepted
    assert "config_world_size_exceeds_nz" in reasons


def test_legacy_predicate_rejects_failed_summary(evidence: dict) -> None:
    case = copy.deepcopy(_canonical(evidence))
    case["summary"]["passed"] = False
    assert gate.naive_gate(case) is False


def test_unknown_mutation_is_rejected(evidence: dict) -> None:
    with pytest.raises(KeyError):
        gate.apply_mutation(_canonical(evidence), "not_predeclared")


def test_bundle_gate_rejects_tampered_finding(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["findings"]["metric_final_inflated"]["strict_accepted"] = True
    accepted, reasons = gate.strict_bundle_gate(tampered)
    assert not accepted
    assert "finding_metric_final_inflated_strict_not_rejected" in reasons
