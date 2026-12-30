"""Regression tests for the X155 independent X151 preregistration audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools/suboff_accuracy/x155_x151_prereg_audit.py"
SPEC = importlib.util.spec_from_file_location("x155_under_test", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def payload() -> dict:
    return audit.load_json_strict(audit.TARGET_PAYLOAD)


@pytest.fixture(scope="module")
def prereg() -> dict:
    return audit.load_json_strict(audit.TARGET_PREREG)


@pytest.fixture(scope="module")
def evidence() -> dict:
    return audit.load_json_strict(audit.EVIDENCE)


@pytest.fixture(scope="module")
def mutation_results(payload: dict, prereg: dict) -> list[dict]:
    return audit.evaluate_mutations(payload, prereg)


@pytest.fixture(scope="module")
def control_results(payload: dict) -> list[dict]:
    return audit.evaluate_controls(payload)


def test_target_prereg_is_unrelated_budget(prereg: dict) -> None:
    assert prereg["lane"] == "X151"
    assert prereg["hypothesis"].startswith("Q1 确认算预算表")
    assert audit.semantic_hits(prereg) == {token: False for token in audit.SEMANTIC_TOKENS}


@pytest.mark.parametrize("token", audit.SEMANTIC_TOKENS)
def test_control_prereg_has_all_semantic_tokens(token: str) -> None:
    assert audit.semantic_hits(audit.make_control_prereg(1))[token] is True


@pytest.mark.parametrize(
    "value,expected",
    [
        ("2026-12-30T05:38:59+00:00", True),
        ("2026-12-30T05:38:59Z", True),
        ("2026-12-30T05:38:59", False),
        ("2026-12-30", False),
        ("2026-12-30T05:38:59+08:00", False),
        (None, False),
        (123, False),
        ("not-a-time", False),
    ],
)
def test_utc_contract(value: object, expected: bool) -> None:
    assert audit.is_utc(value) is expected


@pytest.mark.parametrize("L", [20, 30])
@pytest.mark.parametrize("variant", ["ti1", "ti5", "ti5_phase_reversed"])
def test_independent_comparison_matches_archive(payload: dict, L: int, variant: str) -> None:
    runs = {(run["L"], run["variant"]): run for run in payload["runs"] if not run["repeat"]}
    actual = audit.independent_comparison(runs[(L, variant)], runs[(L, "ti0")])
    expected = next(row for row in payload["turbulence_comparisons"] if row["L"] == L and row["profile"] == variant)
    for key in ("window_samples", "early_abs_delta_pct", "tail_abs_delta_pct", "decay_ratio", "signed_tail_delta_pct"):
        assert math.isclose(actual[key], expected[key], rel_tol=1.0e-13, abs_tol=1.0e-13)


@pytest.mark.parametrize("L", [20, 30])
def test_independent_phase_comparison_matches_archive(payload: dict, L: int) -> None:
    runs = {(run["L"], run["variant"]): run for run in payload["runs"] if not run["repeat"]}
    actual = audit.independent_comparison(runs[(L, "ti5")], runs[(L, "ti5_phase_reversed")])
    expected = payload["phase_controls"][str(L)]
    for key in ("window_samples", "early_abs_delta_pct", "tail_abs_delta_pct", "decay_ratio", "signed_tail_delta_pct"):
        assert math.isclose(actual[key], expected[key], rel_tol=1.0e-13, abs_tol=1.0e-13)


@pytest.mark.parametrize("run_index", range(10))
def test_archive_stationarity_is_explicitly_false(payload: dict, run_index: int) -> None:
    run = payload["runs"][run_index]
    assert run["stationarity"]["stationary"] is False
    assert run["stationarity"]["label"] == "未定常"
    assert "warmup_lt_2_ftt" in run["stationarity"]["reasons"]
    assert "fewer_than_8_complete_ftt_blocks" in run["stationarity"]["reasons"]


def test_strict_gate_rejects_actual_x151(payload: dict, prereg: dict) -> None:
    reasons = audit.strict_reasons(payload, prereg, audit.TARGET_PREREG)
    assert "prereg_is_unrelated_budget_hypothesis" in reasons
    assert "report_binding_missing_or_mismatched" in reasons
    assert any(reason.startswith("prereg_semantic_tokens_missing_") for reason in reasons)


@pytest.mark.parametrize(
    "index",
    [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
    ],
)
def test_predeclared_mutation_is_false_accept_then_strict_reject(mutation_results: list[dict], index: int) -> None:
    row = mutation_results[index]
    assert row["x151_accepted"] is True, row["x151_error"]
    assert row["strict_accepted"] is False
    assert row["strict_reasons"]


def test_mutation_count_and_prediction(mutation_results: list[dict]) -> None:
    assert len(mutation_results) == 12
    assert sum(row["x151_accepted"] for row in mutation_results) >= 10
    assert sum(not row["strict_accepted"] for row in mutation_results) == 12


@pytest.mark.parametrize("index", range(4))
def test_synthetic_contract_control_is_accepted(control_results: list[dict], index: int) -> None:
    row = control_results[index]
    assert row["x151_accepted"] is True, row["x151_error"]
    assert row["strict_accepted"] is True
    assert row["strict_reasons"] == []
    assert "not admissible scientific evidence" in row["notice"]


def test_duplicate_json_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.load_json_strict_text('{"schema": "bad", "schema": "good"}')


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_constant_is_rejected(token: str) -> None:
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        audit.load_json_strict_text('{"value": ' + token + "}")


def test_report_binding_matches_receipt() -> None:
    receipt = audit.load_json_strict(audit.TARGET_RECEIPT)
    binding = audit.expected_report_binding()
    assert binding["id"] == receipt["report_id"]
    assert binding["markdown_sha256"] == receipt["markdown_sha256"]
    assert binding["figures_count"] == receipt["figures_count"]


def test_source_commit_tool_is_lane_normalized_identical() -> None:
    observed = audit.source_commit_observations()
    assert observed["exists"] is True
    assert observed["lane_normalized_tool_equal"] is True
    assert observed["source_tool_sha256"] != observed["current_tool_sha256"]


def test_checked_in_evidence_validates(evidence: dict) -> None:
    audit.validate_evidence(evidence)


def test_checked_in_evidence_summary(evidence: dict) -> None:
    summary = evidence["summary"]
    assert summary["x151_check_exit_code"] == 0
    assert summary["x151_pytest_exit_code"] == 0
    assert summary["x151_false_accepts"] == 12
    assert summary["strict_rejections"] == 12
    assert summary["controls_accepted"] == 4
    assert summary["max_abs_ct_delta_vs_archive"] <= 1.0e-12
    assert math.isclose(summary["max_tail_abs_delta_pct"], audit.MAX_TAIL_EXPECTED, rel_tol=1.0e-10)
    assert summary["all_nonstationary"] is True


def test_checked_in_rerun_scope(evidence: dict) -> None:
    rerun = evidence["rerun"]
    assert len(rerun["records"]) == 6
    assert rerun["solver_steps"] == 480
    assert rerun["remote_jobs"] == 0
    assert rerun["gpu_jobs"] == 0
    assert rerun["node_hours"] == 0
    assert all(record["stationarity"]["label"] == "未定常" for record in rerun["records"])


def test_control_payload_does_not_mutate_target(payload: dict) -> None:
    before = copy.deepcopy(payload)
    control = audit.make_control_payload(payload, audit.make_control_prereg(1))
    assert payload == before
    assert control is not payload
    assert control["report"] == audit.expected_report_binding()
    assert "Synthetic contract control only" in control["control_notice"]


def test_evidence_contains_no_site_paths(evidence: dict) -> None:
    text = json.dumps(evidence, ensure_ascii=False)
    assert "/root/" not in text
    assert "/tmp/" not in text
    assert "m36571" not in text
