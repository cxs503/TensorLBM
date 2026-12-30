"""Regression tests for the X175 independent X105 evidence audit."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.suboff_accuracy import x175_x105_factorial_audit as x175


@pytest.fixture(scope="module")
def payload() -> dict:
    return x175.strict_load(x175.TARGET_JSON)


@pytest.fixture(scope="module")
def archive() -> dict:
    return x175.strict_load(x175.ARCHIVE_PATH)


@pytest.fixture(scope="module")
def audit() -> dict:
    return x175.build_audit()


def test_original_strict_semantics_accepts(payload: dict, archive: dict) -> None:
    problems, details = x175.validate_semantics(payload, archive)
    assert problems == []
    assert len(details["runs"]) == 50


def test_original_gate_still_accepts(payload: dict) -> None:
    assert x175.old.validate_evidence(payload, script_path=Path(x175.old.__file__)) == []


def test_independent_reconstruction_is_exact(audit: dict) -> None:
    summary = audit["summary"]
    assert summary["runs_reconstructed"] == 50
    assert summary["max_area_abs_diff"] <= 1e-12
    assert summary["max_ct_window_abs_diff"] <= 1e-12
    assert summary["max_stationarity_abs_diff"] <= 1e-12
    assert summary["max_effect_abs_diff"] <= 1e-12
    assert summary["max_oat_abs_diff"] <= 1e-12


def test_controls_effects_and_stationarity_reproduce(audit: dict) -> None:
    summary = audit["summary"]
    reconstruction = audit["reconstruction"]
    assert summary["controls_bitwise_identical"] == 18
    assert summary["main_effect_count"] == 24
    assert summary["interaction_count"] == 36
    assert summary["not_stationary_count"] == 50
    assert reconstruction["effects"]["all_gates_pass"] is True
    assert reconstruction["effects"]["max_interaction_ratio"] == pytest.approx(0.01935309531070412, abs=1e-15)


def test_all_ledger_ct_values_remain_null(payload: dict) -> None:
    assert all(rec["ledger_row"]["C_T"] is None for rec in payload["runs"].values())
    assert all(rec["ledger_row"]["stationary"] is False for rec in payload["runs"].values())


def test_campaign_order_mismatch_is_recorded(audit: dict) -> None:
    assert audit["summary"]["order_index_mismatches"] == 32
    assert any(finding["id"] == "X175-F6" for finding in audit["findings"])


def test_mutation_matrix_has_expected_counts(audit: dict) -> None:
    assert audit["summary"]["mutation_count"] == 18
    assert audit["summary"]["old_false_accepts"] >= 16
    assert audit["summary"]["strict_rejections"] == 18


@pytest.mark.parametrize("row", x175.build_audit()["mutation_results"], ids=lambda row: row["id"])
def test_each_predeclared_mutation_old_accept_strict_reject(row: dict) -> None:
    assert row["old_accepted"] is True
    assert row["strict_accepted"] is False
    assert row["strict_problems"]


def test_duplicate_json_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x175.strict_loads('{"schema":1,"schema":1}')


def test_nonstandard_json_constant_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-standard JSON constant"):
        x175.strict_loads('{"value":NaN}')


def test_boolean_is_not_an_integer_code() -> None:
    code = {param: 1 for param in x175.PARAMS}
    code["u_in"] = True
    payload = copy.deepcopy(x175.strict_load(x175.TARGET_JSON))
    tag = x175._first_factorial(payload)
    payload["runs"][tag]["code"] = code
    problems, _ = x175.validate_semantics(payload, x175.strict_load(x175.ARCHIVE_PATH))
    assert any("code: values must be typed integers" in problem for problem in problems)


def test_committed_audit_evidence_validates() -> None:
    evidence = x175.strict_load(x175.DEFAULT_OUTPUT)
    assert x175.validate_audit_evidence(evidence) == []


def test_source_artifacts_are_bound() -> None:
    evidence = x175.strict_load(x175.DEFAULT_OUTPUT)
    assert x175.validate_artifacts(evidence) == []
    assert evidence["artifacts"]["target_json"]["sha256"] == x175._sha256_file(x175.TARGET_JSON)
    assert evidence["artifacts"]["target_md"]["sha256"] == x175._sha256_file(x175.TARGET_MD)


def test_no_solver_or_remote_resources_were_used(audit: dict) -> None:
    assert audit["resource_usage"] == {
        "solver_steps": 0, "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0,
    }
