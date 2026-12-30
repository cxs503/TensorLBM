"""Tests for the X143 adversarial audit of the X141 strict candidate gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x143_x141_adversarial_audit", ROOT / "tools/suboff_accuracy/x143_x141_adversarial_audit.py"
)
assert SPEC is not None and SPEC.loader is not None
x143 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x143)


@pytest.fixture(scope="module")
def audit() -> dict:
    return x143.build_audit(ROOT)


@pytest.fixture(scope="module")
def target():
    return x143._load_target(ROOT)


def test_schema_target_and_exact_commit(audit: dict) -> None:
    assert audit["schema"] == "suboff-x141-strict-reference-adversarial-audit/v1"
    assert audit["tool"] == "X143"
    assert audit["target"] == "X141"
    assert audit["reviewed_commit"] == "36477a6bd19a2869db0b2f9fe5f4980847977a70"


def test_baseline_reproduces_x141_evidence_and_counts(audit: dict) -> None:
    baseline = audit["baseline"]
    assert baseline["committed_artifact_reproduced"] is True
    assert baseline["target_baseline_pass"] is True
    assert baseline["target_strict_reference_pass"] is True
    assert baseline["target_hypothesis_supported"] is True
    assert baseline["n_target_false_accepts"] == baseline["n_target_probes"] == 18
    assert baseline["n_target_control_accepts"] == baseline["n_target_controls"] == 8


def test_target_source_hashes_are_bound_to_current_files(audit: dict) -> None:
    assert len(audit["source_sha256"]) == 4
    for relative, digest in audit["source_sha256"].items():
        assert x143._sha256(ROOT / relative) == digest


def test_predeclared_probe_catalog_is_complete(audit: dict) -> None:
    probes = audit["probes"]
    assert probes["n_probes"] == 13
    assert [row["id"] for row in probes["probes"]] == [
        "P01",
        "P02",
        "P03",
        "P04",
        "P05",
        "P06",
        "S01",
        "S02",
        "S03",
        "G01",
        "G02",
        "G03",
        "G04",
    ]


def test_target_defect_counts_match_preregistration(audit: dict) -> None:
    probes = audit["probes"]
    assert probes["n_target_false_accepts"] == 8
    assert probes["n_target_false_rejections"] == 5
    assert probes["n_target_untyped_exceptions"] == 0
    assert probes["n_reference_correct"] == 13


@pytest.mark.parametrize("index", range(13))
def test_reference_classifies_each_predeclared_probe(audit: dict, index: int) -> None:
    row = audit["probes"]["probes"][index]
    assert row["reference_correct"] is True, row["id"]
    assert row["reference"]["result"] == row["expected_reference"], row["id"]


@pytest.mark.parametrize("index", range(6))
def test_missing_or_unbound_plan_is_false_accepted(audit: dict, index: int) -> None:
    row = audit["probes"]["probes"][index]
    assert row["family"] == "plan_presence_binding"
    assert row["target_false_accept"] is True, row["id"]
    assert row["target"]["result"] == "ELIGIBLE"
    assert row["reference"]["result"] == "WITHHELD"


@pytest.mark.parametrize("index", range(6, 9))
def test_protocol_valid_long_sample_window_is_false_rejected(audit: dict, index: int) -> None:
    row = audit["probes"]["probes"][index]
    assert row["family"] == "sample_window"
    assert row["target_false_reject"] is True, row["id"]
    assert row["target"]["result"] == "WITHHELD"
    assert row["reference"]["result"] == "ELIGIBLE"


@pytest.mark.parametrize("index", range(9, 13))
def test_grid_flow_through_pair_has_expected_direction(audit: dict, index: int) -> None:
    row = audit["probes"]["probes"][index]
    assert row["family"] == "grid_flow_through"
    if row["id"] in {"G01", "G02"}:
        assert row["target_false_accept"] is True
        assert row["reference"]["result"] == "WITHHELD"
    else:
        assert row["target_false_reject"] is True
        assert row["reference"]["result"] == "ELIGIBLE"


@pytest.mark.parametrize("index", range(8))
def test_both_gates_accept_each_legal_control(audit: dict, index: int) -> None:
    row = audit["controls"]["controls"][index]
    assert row["target_accepted"] is True, row["id"]
    assert row["reference_accepted"] is True, row["id"]


def test_control_summary_counts(audit: dict) -> None:
    controls = audit["controls"]
    assert controls["n_controls"] == 8
    assert controls["n_target_control_accepts"] == 8
    assert controls["n_reference_control_accepts"] == 8


def test_audit_flags(audit: dict) -> None:
    assert audit["baseline_pass"] is True
    assert audit["reference_pass"] is True
    assert audit["hypothesis_supported"] is True
    assert audit["target_false_accepts"] == 8
    assert audit["target_false_rejections"] == 5


def test_findings_are_severity_ranked(audit: dict) -> None:
    findings = audit["findings"]
    assert [row["id"] for row in findings] == ["F1", "F2", "F3", "F4"]
    assert [row["severity"] for row in findings] == ["HIGH", "MEDIUM", "MEDIUM", "MEDIUM"]
    assert sum(row["blocking"] for row in findings) == 3


def test_disposition_and_limits(audit: dict) -> None:
    assert audit["disposition"] == "REQUEST_CHANGES"
    assert "No archived or new C_T is claimed accurate or stationary" in audit["overstated_claims_avoided"]
    assert "Independent second-model review" in audit["checks_not_run"]
    assert "Categorical vocabulary audit beyond non-empty string semantics" in audit["checks_not_run"]


def test_markdown_binds_key_numbers_and_error_judgment(audit: dict) -> None:
    text = x143.render_markdown(audit)
    assert "**8/13**" in text
    assert "**5/13**" in text
    assert "**13/13**" in text
    assert "**8/8**" in text
    assert "not evaluated" in text
    assert "待独立复核" in text


def test_check_evidence_reproduces_committed_outputs(audit: dict) -> None:
    ok, fresh = x143.check_evidence(
        ROOT,
        ROOT / "docs/suboff_accuracy/X143_x141_adversarial_audit.json",
        ROOT / "docs/suboff_accuracy/X143_x141_adversarial_audit.md",
    )
    assert ok is True
    assert fresh == audit


def test_cli_check_returns_one_for_reproduced_target_defects(capsys: pytest.CaptureFixture[str]) -> None:
    assert x143.main(["--repo", str(ROOT), "--check"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["baseline_pass"] is True
    assert payload["reference_pass"] is True
    assert payload["target_false_accepts"] == 8
    assert payload["target_false_rejections"] == 5
    assert payload["reference_correct"] == 13


def test_production_grid_flow_through_values() -> None:
    assert x143._production_grid_shape(240.0) == (504, 504, 1440)
    assert x143._grid_flow_through_steps(240.0) == 24_000
    assert x143._production_grid_shape(240.1) == (504, 504, 1441)
    assert x143._grid_flow_through_steps(240.1) == 24_017
    assert x143._production_grid_shape(0.3) == (1, 1, 2)
    assert x143._grid_flow_through_steps(0.3) == 34


def test_x141_continuous_flow_through_values_are_reproduced() -> None:
    assert x143._x141_flow_through_steps(240.0) == 24_000
    assert x143._x141_flow_through_steps(240.1) == 24_010
    assert x143._x141_flow_through_steps(0.3) == 30


def test_missing_plan_is_rejected_by_reference() -> None:
    row = x143._valid_row(ROOT)
    row.pop("protocol_plan")
    assert x143.strict_selection_status(row, x143.TARGET_RE, ROOT) == "WITHHELD"


def test_zero_warm_metadata_is_rejected_by_reference() -> None:
    row = x143._valid_row(ROOT)
    row["warm"] = 0
    assert x143.strict_selection_status(row, x143.TARGET_RE, ROOT) == "WITHHELD"


def test_wrong_speed_metadata_is_rejected_by_reference() -> None:
    row = x143._valid_row(ROOT)
    row["u_in"] = 0.12
    assert x143.strict_selection_status(row, x143.TARGET_RE, ROOT) == "WITHHELD"


def test_wrong_domain_ratio_metadata_is_rejected_by_reference() -> None:
    row = x143._valid_row(ROOT)
    row["nx_over_l"] = 5.0
    assert x143.strict_selection_status(row, x143.TARGET_RE, ROOT) == "WITHHELD"


@pytest.mark.parametrize("warmup_flow", [10.0, 11.0, 12.0])
def test_sample_windows_between_20_and_80_percent_are_legal(warmup_flow: float) -> None:
    row = x143._valid_row(ROOT)
    plan = x143._make_plan(240.0, total_flow=20.0, warmup_flow=warmup_flow, ftt_mode="grid")
    x143._set_plan(row, plan)
    assert plan["sample_fraction"] >= 0.2
    assert plan["sample_fraction"] < 0.8
    assert x143.strict_selection_status(row, x143.TARGET_RE, ROOT) == "ELIGIBLE"


def test_sample_window_below_20_percent_is_rejected() -> None:
    row = x143._valid_row(ROOT)
    plan = x143._make_plan(240.0, total_flow=40.0, warmup_flow=32.0, ftt_mode="grid")
    x143._set_plan(row, plan)
    assert plan["sample_fraction"] == 0.2
    assert plan["sample_steps"] == 8 * plan["steps_per_flow_through"]
    assert x143.strict_selection_status(row, x143.TARGET_RE, ROOT) == "ELIGIBLE"
    plan["warmup_flow_throughs"] = 32.1
    plan["warmup_steps"] = x143._ceil_decimal(x143._decimal(32.1) * plan["steps_per_flow_through"])
    plan["sample_steps"] = plan["total_steps"] - plan["warmup_steps"]
    plan["sample_fraction"] = plan["sample_steps"] / plan["total_steps"]
    x143._set_plan(row, plan)
    assert plan["sample_fraction"] < 0.2
    assert x143.strict_selection_status(row, x143.TARGET_RE, ROOT) == "WITHHELD"


def test_continuous_noninteger_plan_is_rejected_by_reference() -> None:
    row = x143._valid_row(ROOT)
    x143._set_plan(row, x143._make_plan(240.1, ftt_mode="x141"))
    assert x143.strict_selection_status(row, x143.TARGET_RE, ROOT) == "WITHHELD"


def test_rounded_noninteger_plan_is_accepted_by_reference() -> None:
    row = x143._valid_row(ROOT)
    x143._set_plan(row, x143._make_plan(240.1, ftt_mode="grid"))
    assert x143.strict_selection_status(row, x143.TARGET_RE, ROOT) == "ELIGIBLE"


def test_payload_is_finite_json(audit: dict) -> None:
    text = x143._serialize(audit)

    def reject_constant(value: str) -> None:
        raise AssertionError(f"non-finite JSON constant: {value}")

    assert json.loads(text, parse_constant=reject_constant) == audit


def test_report_receipt_has_no_mission_identity_field() -> None:
    receipt = json.loads((ROOT / "docs/suboff_accuracy/X143_report_receipt.json").read_text(encoding="utf-8"))
    assert receipt["report_id"] == 40041
    assert receipt["http_status"] == 200
    assert "mission_id" not in receipt
