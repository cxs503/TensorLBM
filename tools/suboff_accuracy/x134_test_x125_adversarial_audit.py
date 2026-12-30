"""Tests for the X134 adversarial audit of the X125 strict budget reference."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x134_x125_adversarial_audit", ROOT / "tools/suboff_accuracy/x134_x125_adversarial_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
x134 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x134)


@pytest.fixture(scope="module")
def audit() -> dict:
    return x134.build_audit(ROOT)


@pytest.fixture(scope="module")
def target():
    return x134._load_target(ROOT)


def test_schema_target_and_exact_commit(audit: dict) -> None:
    assert audit["schema"] == "suboff-x125-strict-reference-adversarial-audit/v1"
    assert audit["tool"] == "X134"
    assert audit["target"] == "X125"
    assert audit["reviewed_commit"] == "3ea686e9c9952999ab5340d4e6748b35c1973086"
    assert audit["target_last_commit"] == audit["reviewed_commit"]


def test_source_hashes_are_bound(audit: dict) -> None:
    assert len(audit["source_sha256"]) == len(x134.SOURCE_PATHS)
    assert set(audit["source_sha256"]) == set(x134.SOURCE_PATHS)
    assert all(len(value) == 64 for value in audit["source_sha256"].values())


def test_five_evidence_rows_reproduced(audit: dict) -> None:
    baseline = audit["baseline"]
    assert baseline["n_rows"] == 5
    assert baseline["n_source_hash_matches"] == 5
    assert all(row["source_hashes_match"] for row in baseline["rows"])


def test_four_budget_rows_reproduced(audit: dict) -> None:
    baseline = audit["baseline"]
    assert baseline["n_budget_rows"] == 4
    assert baseline["n_budget_matches"] == 4
    assert baseline["max_budget_rel_diff"] <= x134.REL_TOL


def test_target_artifact_reproduced(audit: dict) -> None:
    assert audit["baseline"]["target_artifact_reproduced"] is True


def test_current_zero_eligible_snapshot_preserved(audit: dict) -> None:
    assert audit["baseline"]["current_zero_eligible_reproduced"] is True
    assert audit["target_gate_pass"] is False


def test_predeclared_probe_catalog_is_complete(audit: dict) -> None:
    probes = audit["probes"]
    assert probes["n_probes"] == 35
    assert [row["id"] for row in probes["probes"]] == [
        f"P{i:02d}" for i in range(1, 10)
    ] + [f"S{i:02d}" for i in range(1, 27)]


def test_target_false_accept_count(audit: dict) -> None:
    assert audit["probes"]["n_target_false_accepts"] == 31


def test_target_untyped_exception_count(audit: dict) -> None:
    assert audit["probes"]["n_target_untyped_exceptions"] == 4
    exceptions = {
        row["id"]: row["target"]["exception"]
        for row in audit["probes"]["probes"]
        if row["target"]["exception"] is not None
    }
    assert exceptions == {
        "P08": "OverflowError",
        "P09": "OverflowError",
        "S25": "TypeError",
        "S26": "AttributeError",
    }


def test_target_defect_and_reference_rejection_counts(audit: dict) -> None:
    assert audit["probes"]["n_target_defects"] == 35
    assert audit["probes"]["n_reference_rejections"] == 35


def test_legal_controls_are_accepted(audit: dict) -> None:
    assert audit["probes"]["n_controls"] == 7
    assert audit["probes"]["n_target_control_accepts"] == 7
    assert audit["probes"]["n_reference_control_accepts"] == 7


def test_audit_flags(audit: dict) -> None:
    assert audit["baseline_pass"] is True
    assert audit["strict_reference_pass"] is True
    assert audit["hypothesis_supported"] is True
    assert audit["target_gate_pass"] is False


def test_findings_are_severity_ranked(audit: dict) -> None:
    findings = audit["findings"]
    assert [row["id"] for row in findings] == [f"F{i}" for i in range(1, 7)]
    assert [row["severity"] for row in findings] == ["HIGH"] * 4 + ["MEDIUM"] * 2
    assert sum(row["blocking"] for row in findings) == 5


def test_disposition_and_limits(audit: dict) -> None:
    assert audit["disposition"] == "REQUEST_CHANGES"
    assert "No archived or new C_T is claimed accurate or stationary" in audit["overstated_claims_avoided"]
    assert "Independent second-model review" in audit["checks_not_run"]
    assert "Full repository test suite" in audit["checks_not_run"]


def test_markdown_binds_key_numbers_and_error_judgment(audit: dict) -> None:
    text = x134.render_markdown(audit)
    assert "**35/35**" in text
    assert "**7/7**" in text
    assert "**31/35**" in text
    assert "**4/35**" in text
    assert "not evaluated" in text
    assert "待独立复核" in text


def test_check_evidence_reproduces_committed_outputs(audit: dict) -> None:
    ok, fresh = x134.check_evidence(
        ROOT,
        ROOT / "docs/suboff_accuracy/X134_x125_adversarial_audit.json",
        ROOT / "docs/suboff_accuracy/X134_x125_adversarial_audit.md",
    )
    assert ok is True
    assert fresh == audit


def test_physical_ftt_uses_exact_decimal_arithmetic() -> None:
    assert x134.physical_flow_through_steps(240.0, 0.06, 6.0) == 24000
    assert x134.physical_flow_through_steps(120.0, 0.06, 6.0) == 12000
    assert x134.physical_flow_through_steps(1.0, 0.3, 1.0) == 4


@pytest.mark.parametrize("index", range(35))
def test_target_defect_for_each_predeclared_probe(audit: dict, index: int) -> None:
    row = audit["probes"]["probes"][index]
    assert row["target_defect"] is True, row["id"]
    assert row["target"]["accepted"] or row["target"]["exception"] is not None, row["id"]


@pytest.mark.parametrize("index", range(35))
def test_reference_rejects_each_predeclared_probe(audit: dict, index: int) -> None:
    row = audit["probes"]["probes"][index]
    assert row["reference_rejected"] is True, row["id"]
    assert row["reference"]["accepted"] is False, row["id"]


@pytest.mark.parametrize("index", range(7))
def test_target_accepts_each_legal_control(audit: dict, index: int) -> None:
    row = audit["probes"]["controls"][index]
    assert row["target_accepted"] is True, row["id"]


@pytest.mark.parametrize("index", range(7))
def test_reference_accepts_each_legal_control(audit: dict, index: int) -> None:
    row = audit["probes"]["controls"][index]
    assert row["reference_accepted"] is True, row["id"]


def test_reference_plan_failures_are_typed_value_errors(target) -> None:
    for spec in x134.probe_specs():
        if spec["kind"] != "plan":
            continue
        plan = x134._valid_plan()
        spec["mutate"](plan)
        with pytest.raises(ValueError):
            x134.reference_validate_plan(plan)


def test_target_module_is_the_reviewed_implementation(target) -> None:
    assert target.__file__.endswith("tools/suboff_accuracy/x125_confirm_budget_audit.py")
    assert callable(target.strict_validate_plan)
    assert callable(target.strict_selection_status)


def test_payload_is_finite_json(audit: dict) -> None:
    text = x134._serialize(audit)

    def reject_constant(value: str) -> None:
        raise AssertionError(f"non-finite JSON constant: {value}")

    assert json.loads(text, parse_constant=reject_constant) == audit
