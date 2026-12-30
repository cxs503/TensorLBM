#!/usr/bin/env python3
"""Regression tests for the X195 adversarial audit of the X189 strict gate."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import x195_x189_adversarial_audit as audit  # noqa: E402


@pytest.fixture(scope="module")
def report() -> dict:
    return audit.build_report()


@pytest.fixture(scope="module")
def modules() -> tuple[Any, Any, Any]:
    repo = _ROOT.resolve()
    x189 = audit._load_module(repo, "x195_test_x189", audit.X189_PATH)
    x143 = audit._load_module(repo, "x195_test_x143", audit.X143_PATH)
    x119 = audit._load_module(repo, "x195_test_x119", audit.X119_PATH)
    return x189, x143, x119


@pytest.fixture(scope="module")
def anchor() -> dict:
    return audit._independent_anchor(_ROOT)


def test_summary_counts(report: dict) -> None:
    summary = report["summary"]
    assert summary["mutation_count"] == 10
    assert summary["x189_false_accepts"] == 10
    assert summary["x195_strict_rejections"] == 10
    assert summary["legal_control_count"] == 8
    assert summary["legal_controls_accepted"] == 8
    assert summary["canonical_accepted"] is True
    assert summary["gate_pass"] is True


def test_target_identity_is_frozen(report: dict) -> None:
    target = report["target"]
    assert target["commit"] == audit.TARGET_COMMIT
    assert target["tool_sha256"] == audit.TARGET_TOOL_SHA256
    assert target["json_sha256"] == audit.TARGET_JSON_SHA256
    assert target["markdown_sha256"] == audit.TARGET_MD_SHA256
    assert target["identity_matches"] is True


def test_canonical_archive_has_zero_eligible_rows(report: dict) -> None:
    canonical = report["canonical"]
    assert canonical["accepted"] is True
    assert canonical["x195"]["eligible_count"] == 0
    assert canonical["x195"]["selected_id"] is None
    assert canonical["x195"]["group_count"] == 0


@pytest.mark.parametrize("mutation", audit._mutation_specs(), ids=lambda item: item["id"])
def test_each_predeclared_mutation_is_false_accepted_by_x189_and_rejected_by_x195(
    mutation: dict,
    report: dict,
    modules: tuple[Any, Any, Any],
    anchor: dict,
) -> None:
    x189, x143, _ = modules
    payload = audit._base_payload(_ROOT, anchor, x143)
    mutation["mutate"](payload)
    target = audit._observe_target(_ROOT, payload, x189)
    strict = audit._observe_strict(_ROOT, payload, x189)
    recorded = next(item for item in report["mutations"]["rows"] if item["id"] == mutation["id"])
    assert recorded["x189_false_accept"] is True
    assert recorded["x195_strict_reject"] is True
    assert target["exception"] is None
    assert target["selected_id"] == "x143_valid_control"
    assert strict["exception"] is not None
    assert strict["selected_id"] is None


def test_all_legal_controls_are_accepted(report: dict) -> None:
    assert report["legal_controls"]["n_controls"] == 8
    assert report["legal_controls"]["n_accepted"] == 8
    assert all(item["accepted"] for item in report["legal_controls"]["rows"])


@pytest.mark.parametrize(
    "control",
    audit.build_report()["legal_controls"]["rows"],
    ids=lambda item: item["id"],
)
def test_each_legal_control_row_is_selected(control: dict) -> None:
    assert control["accepted"] is True
    assert control["x195"]["exception"] is None
    assert control["x195"]["eligible_count"] == 1
    assert control["x195"]["selected_id"] == "x143_valid_control"


def test_independent_anchor_is_exact(report: dict) -> None:
    independent = report["independent_recompute"]
    assert independent["archived_anchor_max_rel_diff"] <= audit.REL_TOL
    assert independent["archived_anchor_max_rel_diff"] == 0.0


def test_independent_budget_identity_is_exact(report: dict) -> None:
    independent = report["independent_recompute"]
    assert independent["budget_identity_max_rel_diff"] <= audit.REL_TOL
    assert independent["budget_identity_max_rel_diff"] == 0.0


def test_report_stable_hash_authenticates_payload(report: dict) -> None:
    stable = report["stable_sha256"]
    payload = dict(report)
    payload.pop("stable_sha256")
    assert audit._stable_sha256(payload) == stable


def test_stable_hash_changes_on_claim_mutation(report: dict) -> None:
    mutated = copy.deepcopy(report)
    mutated["scope"]["physical_C_T_accuracy_evaluated"] = True
    assert audit._stable_sha256(mutated) != report["stable_sha256"]


@pytest.mark.parametrize("key", ["cfd_validation", "physical_validation", "physical_C_T_accuracy_evaluated"])
def test_top_level_validation_true_is_rejected(key: str, modules: tuple[Any, Any, Any], anchor: dict) -> None:
    x189, x143, _ = modules
    payload = audit._base_payload(_ROOT, anchor, x143)
    payload[key] = True
    with pytest.raises(ValueError, match=key):
        audit.strict_repair_payload_x195(_ROOT, payload, x189)


@pytest.mark.parametrize("key", ["stationary", "C_T", "physical_C_T_accuracy_evaluated", "engineering_acceptance"])
def test_row_claim_fields_are_rejected(key: str, modules: tuple[Any, Any, Any], anchor: dict) -> None:
    x189, x143, _ = modules
    payload = audit._base_payload(_ROOT, anchor, x143)
    payload["evidence_rows"][0][key] = True if key != "C_T" else 0.003142
    with pytest.raises(ValueError, match="unbound claim"):
        audit.strict_repair_payload_x195(_ROOT, payload, x189)


@pytest.mark.parametrize("dimension", ["C_T", "physical_error_pct", "stationarity", "engineering_acceptance"])
def test_physical_coverage_dimensions_are_rejected(
    dimension: str,
    modules: tuple[Any, Any, Any],
    anchor: dict,
) -> None:
    x189, x143, _ = modules
    payload = audit._base_payload(_ROOT, anchor, x143)
    payload["evidence_rows"][0]["coverage"][dimension] = {"status": "REAL", "value": 1.0}
    with pytest.raises(ValueError, match="unbound physical dimensions"):
        audit.strict_repair_payload_x195(_ROOT, payload, x189)


def test_safe_extra_coverage_dimension_remains_legal(modules: tuple[Any, Any, Any], anchor: dict) -> None:
    x189, x143, _ = modules
    payload = audit._base_payload(_ROOT, anchor, x143)
    payload["evidence_rows"][0]["coverage"]["turbulence"] = {"status": "REAL", "value": "SST"}
    repaired = audit.strict_repair_payload_x195(_ROOT, payload, x189)
    assert repaired["selection_gate"]["selected_id"] == "x143_valid_control"


def test_strict_gate_does_not_mutate_input(modules: tuple[Any, Any, Any], anchor: dict) -> None:
    x189, x143, _ = modules
    payload = audit._base_payload(_ROOT, anchor, x143)
    before = copy.deepcopy(payload)
    audit.strict_repair_payload_x195(_ROOT, payload, x189)
    assert payload == before


def test_markdown_contains_key_numbers(report: dict) -> None:
    text = audit.render_markdown(report)
    assert "10/10" in text
    assert "8/8" in text
    assert "0.000e+00" in text
    assert "not evaluated" in text
    assert "REQUEST_CHANGES_TO_X189_STRICT_GATE" in text


def test_findings_are_severity_ranked(report: dict) -> None:
    severities = [item["severity"] for item in report["findings"]]
    assert severities == ["HIGH", "HIGH", "HIGH", "MEDIUM"]
    assert all(item["evidence"] and item["impact"] and item["remediation"] for item in report["findings"])


def test_disposition_requests_changes(report: dict) -> None:
    assert report["disposition"] == "REQUEST_CHANGES_TO_X189_STRICT_GATE"
    assert any("Different-model independent review" in item for item in report["checks_not_run"])


def test_check_evidence_accepts_saved_audit() -> None:
    ok, report = audit.check_evidence()
    assert ok is True
    assert report["summary"]["gate_pass"] is True


def test_check_evidence_rejects_semantic_json_mutation(tmp_path: Path, report: dict) -> None:
    json_path = tmp_path / "audit.json"
    md_path = tmp_path / "audit.md"
    mutated = copy.deepcopy(report)
    mutated["summary"]["x189_false_accepts"] = 9
    json_path.write_text(audit._serialize(mutated), encoding="utf-8")
    md_path.write_text(audit.render_markdown(report), encoding="utf-8")
    ok, _ = audit.check_evidence(json_path=json_path, markdown_path=md_path)
    assert ok is False


def test_check_evidence_rejects_markdown_drift(tmp_path: Path, report: dict) -> None:
    json_path = tmp_path / "audit.json"
    md_path = tmp_path / "audit.md"
    json_path.write_text(audit._serialize(report), encoding="utf-8")
    md_path.write_text(audit.render_markdown(report) + "\ndrift\n", encoding="utf-8")
    ok, _ = audit.check_evidence(json_path=json_path, markdown_path=md_path)
    assert ok is False


def test_one_click_check_accepts_saved_audit() -> None:
    assert audit.main(["--check"]) == 0
