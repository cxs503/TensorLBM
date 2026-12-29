from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x92_stationarity_contract_audit as x92


@pytest.mark.parametrize("case", x92.X86.X59.build_cases(), ids=lambda case: case["name"])
def test_x92_preserves_all_x59_baseline_expectations(case) -> None:
    result = x92.assess_stationarity_x92(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    assert result["stationary"] is case["expected_stationary"]
    assert result["protocol_contract"].endswith("+x92-full-window-trend")


def test_mixed_bool_float_warmup_is_rejected_before_numpy_promotion() -> None:
    case = x92.build_counterexamples()[0]
    target = x92._run_x86(case)
    assert target["accepted"] is True
    assert target["result"]["stationary"] is True
    with pytest.raises(x92.StationarityContractError, match="boolean"):
        x92.assess_stationarity_x92(
            case["values"],
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_steps=case["flow_through_steps"],
        )


def test_mixed_numpy_bool_float_warmup_is_rejected() -> None:
    case = x92.build_counterexamples()[1]
    assert x92._run_x86(case)["accepted"] is True
    corrected = x92._run_x92(case)
    assert corrected["accepted"] is False
    assert corrected["error_type"] == "StationarityContractError"


def test_mixed_bool_float_post_warmup_is_rejected_even_when_x86_is_not_stationary() -> None:
    case = x92.build_counterexamples()[2]
    target = x92._run_x86(case)
    assert target["accepted"] is True
    assert target["result"]["stationary"] is False
    corrected = x92._run_x92(case)
    assert corrected["accepted"] is False
    assert corrected["error_type"] == "StationarityContractError"


def test_full_window_trend_counterexample_changes_the_verdict() -> None:
    case = x92.build_counterexamples()[3]
    target = x92._run_x86(case)
    corrected = x92._run_x92(case)
    assert target["accepted"] is True
    assert target["result"]["stationary"] is True
    assert target["result"]["trend_pct"] == pytest.approx(0.8, rel=1.0e-12)
    assert corrected["accepted"] is True
    assert corrected["result"]["stationary"] is False
    assert corrected["result"]["trend_pct"] == pytest.approx(1.6, rel=1.0e-12)
    assert corrected["result"]["trend_pct_x86_half_window"] == pytest.approx(0.8, rel=1.0e-12)
    assert corrected["result"]["trend_window_steps"] == 16
    assert corrected["result"]["trend_fit_steps"] == 8
    assert "split_or_trend_exceeds_threshold" in corrected["result"]["reasons"]


def test_full_window_trend_positive_control_remains_stationary() -> None:
    case = x92.build_counterexamples()[4]
    target = x92._run_x86(case)
    corrected = x92._run_x92(case)
    assert target["result"]["stationary"] is True
    assert corrected["result"]["stationary"] is True
    assert corrected["result"]["trend_pct"] == pytest.approx(0.8, rel=1.0e-12)


def test_full_window_trend_matches_independent_linear_regression() -> None:
    values = [0.003142] * 8 + [
        0.003142 + 0.003142 * 0.001 * (index - 3.5) for index in range(8)
    ]
    half = values[8:]
    x_mean = 3.5
    y_mean = math.fsum(half) / len(half)
    slope = math.fsum((index - x_mean) * (value - y_mean) for index, value in enumerate(half))
    slope /= math.fsum((index - x_mean) ** 2 for index in range(8))
    expected = abs(slope) * len(values) / abs(math.fsum(values) / len(values)) * 100.0
    assert x92._full_window_trend_pct(values) == pytest.approx(expected, rel=1.0e-12)


def test_original_sequence_is_not_mutated() -> None:
    values = [0.003142] * 24
    before = list(values)
    x92.assess_stationarity_x92(
        values, total_steps=24, warmup_steps=8, flow_through_steps=2.0
    )
    assert values == before


def test_real_numpy_array_remains_accepted() -> None:
    result = x92.assess_stationarity_x92(
        np.full(24, 0.003142, dtype=np.float64),
        total_steps=24,
        warmup_steps=8,
        flow_through_steps=2.0,
    )
    assert result["stationary"] is True



def test_unordered_collections_are_rejected() -> None:
    with pytest.raises(x92.StationarityContractError, match="sequence"):
        x92.assess_stationarity_x92(
            {0.003142}, total_steps=1, warmup_steps=0, flow_through_steps=1.0
        )
    with pytest.raises(x92.StationarityContractError, match="sequence"):
        x92.assess_stationarity_x92(
            {0: 0.003142}, total_steps=1, warmup_steps=0, flow_through_steps=1.0
        )

def test_all_x86_invalid_calls_remain_rejected() -> None:
    rows = x92.audit_invalid_calls()
    assert len(rows) == 18
    assert all(row["x92_rejected"] for row in rows)


def test_payload_summary_is_complete_and_fail_closed() -> None:
    payload = x92.build_payload()
    summary = payload["summary"]
    assert summary["n_baseline_cases"] == 13
    assert summary["n_x86_baseline_matches"] == 13
    assert summary["n_x92_baseline_matches"] == 13
    assert summary["n_baseline_classification_agreements"] == 13
    assert summary["n_counterexamples"] == 5
    assert summary["n_x86_expected_reproductions"] == 5
    assert summary["n_x92_contract_holds"] == 5
    assert summary["n_defect_classes_reproduced"] == 2
    assert summary["n_invalid_calls"] == 18
    assert summary["n_x92_invalid_rejections"] == 18
    assert summary["n_x92_invalid_false_accepts"] == 0
    assert summary["n_archived_runs"] == 4
    assert summary["n_archived_x86_x92_agreements"] == 4
    assert summary["n_archived_x92_x46_agreements"] == 4


def test_payload_is_deterministic() -> None:
    assert x92._canonical(x92.build_payload()) == x92._canonical(x92.build_payload())


def test_evidence_round_trip_and_check(tmp_path: Path) -> None:
    payload = x92.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x92.write_evidence(payload, out, md_out)
    assert x92.check_evidence(out, md_out)
    assert json.loads(out.read_text(encoding="utf-8"))["schema"].endswith("/v1")


def test_check_rejects_tampered_json(tmp_path: Path) -> None:
    payload = x92.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x92.write_evidence(payload, out, md_out)
    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["summary"]["n_x92_invalid_false_accepts"] = 1
    out.write_text(json.dumps(tampered), encoding="utf-8")
    assert not x92.check_evidence(out, md_out)


def test_check_rejects_tampered_markdown(tmp_path: Path) -> None:
    payload = x92.build_payload()
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    x92.write_evidence(payload, out, md_out)
    md_out.write_text(md_out.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    assert not x92.check_evidence(out, md_out)


def test_markdown_contains_key_numbers_and_disposition() -> None:
    text = x92.render_markdown(x92.build_payload())
    assert "X86 expected reproductions: **5/5**" in text
    assert "X92 contract holds: **5/5**" in text
    assert "X92 invalid-call rejections: **18/18**" in text
    assert "request_changes_to_x86_before_production_use" in text


def test_scope_records_no_solver_or_remote_work_and_binds_sources() -> None:
    scope = x92.build_payload()["scope"]
    assert scope["solver_steps"] == 0
    assert scope["remote_jobs"] == 0
    assert scope["node_hours"] == 0.0
    for key in (
        "x92_source_sha256",
        "x86_source_sha256",
        "x59_source_sha256",
        "x46_evidence_sha256",
        "prereg_sha256",
    ):
        assert len(scope[key]) == 64


def test_selftest_cli_returns_zero(capsys) -> None:
    assert x92.main(["--selftest"]) == 0
    assert "SELFTEST PASS" in capsys.readouterr().out


def test_check_cli_returns_zero_after_write(tmp_path: Path, capsys) -> None:
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    assert x92.main(["--out", str(out), "--md-out", str(md_out)]) == 0
    capsys.readouterr()
    assert x92.main(["--check", "--out", str(out), "--md-out", str(md_out)]) == 0
    assert "CHECK PASS" in capsys.readouterr().out
