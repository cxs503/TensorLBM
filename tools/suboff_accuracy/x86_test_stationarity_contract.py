from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x86_stationarity_contract as x86


@pytest.mark.parametrize("case", x86.X59.build_cases(), ids=lambda case: case["name"])
def test_strict_path_preserves_all_x59_baseline_expectations(case) -> None:
    result = x86.assess_stationarity_strict(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert result["stationary"] is case["expected_stationary"]
    assert result["protocol_contract"] == "suboff-stationarity/frozen-v1"
    assert result["block_count_method"] == "decimal-exact-no-absolute-tolerance"


@pytest.mark.parametrize(
    "case", x86.build_counterexamples(), ids=lambda case: case["name"]
)
def test_predeclared_counterexamples_reproduce_x59_false_pass_and_strict_contract(case) -> None:
    target = x86._run_target(case)
    strict = x86._run_strict(case)
    assert target["accepted"] is True
    assert target["result"]["stationary"] is True
    if case["expected_x86"] == "rejected":
        assert strict["accepted"] is False
        assert strict["error_type"] == "StationarityContractError"
    else:
        assert strict["accepted"] is True
        assert strict["result"]["stationary"] is False


def test_three_defect_classes_are_reproduced() -> None:
    rows = x86.audit_counterexamples()
    classes = {row["defect_class"] for row in rows if row["x59_false_pass"]}
    assert classes == {"protocol_override", "type_coercion", "boundary_tolerance"}
    assert all(row["x86_contract_holds"] for row in rows)


@pytest.mark.parametrize(
    "case", x86.build_invalid_calls(), ids=lambda case: case["name"]
)
def test_strict_path_rejects_every_predeclared_invalid_call(case) -> None:
    with pytest.raises(x86.StationarityContractError):
        x86.assess_stationarity_strict(case["values"], **case["kwargs"])


def test_invalid_call_battery_has_at_least_twelve_cases_and_no_false_accepts() -> None:
    rows = x86.audit_invalid_calls()
    assert len(rows) >= 12
    assert all(row["x86_rejected"] for row in rows)
    assert sum(not row["x86_rejected"] for row in rows) == 0


@pytest.mark.parametrize(
    "dof,expected",
    [
        (1, 12.706204736432095),
        (2, 4.302652729696142),
        (7, 2.3646242510102993),
        (31, 2.0395134463964077),
        (32, 2.036933343460101),
        (100, 1.9839715184496334),
    ],
)
def test_student_t_quantile_matches_independent_reference_values(dof, expected) -> None:
    assert x86.X59.student_t_ppf975(dof) == pytest.approx(expected, rel=1.0e-8)


def test_decimal_block_count_does_not_invent_a_boundary_block() -> None:
    ftt = Decimal("10.0000000000001")
    assert x86._complete_ftt_block_count(80, ftt) == 7
    assert x86.X59._complete_ftt_block_count(80, 10.0000000000001) == 8


def test_fractional_ftt_exact_boundary_still_has_eight_blocks() -> None:
    ftt = Decimal("10.5")
    assert x86._complete_ftt_block_count(84, ftt) == 8
    assert x86._ftt_block_bounds(7, ftt) == (74, 84)


def test_protocol_override_rejection_precedes_series_execution() -> None:
    with pytest.raises(x86.StationarityContractError, match="min_blocks"):
        x86.assess_stationarity_strict(
            [0.003142] * 12,
            total_steps=12,
            warmup_steps=2,
            flow_through_steps=1.0,
            min_blocks=2,
        )


def test_boolean_scalar_parameters_are_rejected_even_when_numerically_equal() -> None:
    with pytest.raises(x86.StationarityContractError, match="ci_threshold_pct"):
        x86.assess_stationarity_strict(
            [0.003142] * 12,
            total_steps=12,
            warmup_steps=2,
            flow_through_steps=1.0,
            ci_threshold_pct=True,
        )


def test_strict_result_marks_zero_and_negative_constant_series_as_mathematically_stationary() -> None:
    # Stationarity is not physical validity.  This test freezes that boundary so
    # the contract audit cannot silently be misreported as a positivity gate.
    for value in (0.0, -0.003142):
        result = x86.assess_stationarity_strict(
            [value] * 12,
            total_steps=12,
            warmup_steps=2,
            flow_through_steps=1.0,
        )
        assert result["stationary"] is True
        assert result["post_warmup_mean"] == value


def test_archived_classifications_agree_with_x59_and_x46() -> None:
    payload = x86.audit_archived()
    assert payload["n_runs"] == 4
    assert payload["n_x59_x86_classification_agreements"] == 4
    assert payload["n_x86_x46_classification_agreements"] == 4
    assert payload["n_stationary"] == 0
    assert payload["n_not_stationary"] == 4


def test_payload_summary_is_complete_and_fail_closed() -> None:
    payload = x86.build_payload()
    summary = payload["summary"]
    assert summary["n_baseline_cases"] == 13
    assert summary["n_x59_baseline_matches"] == 13
    assert summary["n_x86_baseline_matches"] == 13
    assert summary["n_baseline_classification_agreements"] == 13
    assert summary["max_baseline_numeric_relative_difference"] <= 1.0e-12
    assert summary["n_x59_false_passes"] == 4
    assert summary["n_defect_classes_reproduced"] == 3
    assert summary["n_x86_counterexample_contract_holds"] == 4
    assert summary["n_invalid_calls"] == 18
    assert summary["n_x86_invalid_rejections"] == 18
    assert summary["n_x86_invalid_false_accepts"] == 0
    assert summary["n_archived_runs"] == 4
    assert summary["n_archived_x59_x86_agreements"] == 4
    assert summary["n_archived_x86_x46_agreements"] == 4


def test_payload_is_deterministic() -> None:
    assert x86._canonical(x86.build_payload()) == x86._canonical(x86.build_payload())


def test_evidence_round_trip_and_check(tmp_path: Path) -> None:
    payload = x86.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x86.write_evidence(payload, out, md_out)
    assert x86.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"].endswith("/v1")


def test_check_rejects_tampered_json(tmp_path: Path) -> None:
    payload = x86.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x86.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_x86_invalid_false_accepts"] = 1
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x86.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path) -> None:
    payload = x86.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x86.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x86.check_evidence(out, md_out)


def test_markdown_contains_key_numbers_and_disposition() -> None:
    text = x86.render_markdown(x86.build_payload())
    assert "X59 false passes reproduced: **4/4**" in text
    assert "X86 invalid-call rejections: **18/18**" in text
    assert "X59/X86 classification agreements: **4/4**" in text
    assert "request_changes_to_x59_before_production_use" in text


def test_scope_records_no_solver_or_remote_work_and_binds_sources() -> None:
    scope = x86.build_payload()["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["node_hours"] == 0.0
    assert len(scope["x86_source_sha256"]) == 64
    assert len(scope["x59_source_sha256"]) == 64
    assert len(scope["x46_evidence_sha256"]) == 64
    assert len(scope["prereg_sha256"]) == 64


def test_selftest_cli_returns_zero(capsys) -> None:
    assert x86.main(["--selftest"]) == 0
    assert "SELFTEST PASS" in capsys.readouterr().out


def test_check_cli_returns_zero_after_write(tmp_path: Path, capsys) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x86.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x86.main(["--check", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out
