"""Tests for the X222 residual metadata/provenance audit of X218."""

from __future__ import annotations

import copy
import json
import math
import sys

import pytest

import tools.suboff_accuracy.x222_x218_metadata_audit as x222


@pytest.fixture(scope="module")
def audit_result():
    return x222.run_audit()


@pytest.fixture(scope="module")
def context():
    x218, x212, x211, frozen = x222._load_frozen_x218()
    normalized = frozen["x209"]._identity_normalized_runs(frozen["snapshot"])
    expected = {run["run_id"]: run for run in normalized}
    return x218, x212, x211, frozen, normalized, expected


def test_target_source_and_artifact_hashes(audit_result):
    assert audit_result["target"]["x218_hash_ok"] is True
    assert audit_result["target"]["x218_json_hash_ok"] is True
    assert audit_result["target"]["all_hashes_ok"] is True


def test_canonical_numeric_control_is_accepted(audit_result):
    assert audit_result["canonical_numeric_control"]["x222_accepted"] is True


def test_identity_normalized_control_is_accepted(audit_result):
    assert audit_result["identity_normalized_control"]["x222_accepted"] is True


def test_predeclared_mutation_total(audit_result):
    assert audit_result["summary"]["mutation_total"] == 12


@pytest.mark.parametrize("index", range(12))
def test_x218_false_accepts_each_residual_mutation(audit_result, index):
    assert audit_result["mutations"][index]["x218_accepted"] is True


@pytest.mark.parametrize("index", range(12))
def test_x222_rejects_each_residual_mutation(audit_result, index):
    assert audit_result["mutations"][index]["x222_accepted"] is False


@pytest.mark.parametrize("index", range(12))
def test_each_residual_mutation_has_metadata_reason(audit_result, index):
    reasons = audit_result["mutations"][index]["x222_additional_reasons"]
    assert reasons
    assert all("metadata_" in reason for reason in reasons)


def test_legal_control_total(audit_result):
    assert audit_result["summary"]["legal_control_total"] == 7


@pytest.mark.parametrize("index", range(7))
def test_each_legal_control_is_accepted(audit_result, index):
    assert audit_result["legal_controls"][index]["x222_accepted"] is True


def test_malformed_probe_total(audit_result):
    assert audit_result["summary"]["malformed_probe_total"] == 4


@pytest.mark.parametrize("index", range(4))
def test_x218_false_accepts_each_malformed_metadata_probe(audit_result, index):
    assert audit_result["malformed_probes"][index]["x218_accepted"] is True


@pytest.mark.parametrize("index", range(4))
def test_x222_rejects_each_malformed_metadata_probe(audit_result, index):
    assert audit_result["malformed_probes"][index]["x222_accepted"] is False


def test_prior_mutation_total(audit_result):
    assert audit_result["summary"]["prior_mutation_total"] == 68


def test_all_prior_mutations_remain_rejected(audit_result):
    summary = audit_result["summary"]
    assert summary["x222_prior_mutation_rejections"] == summary["prior_mutation_total"]


def test_cumulative_mutation_total(audit_result):
    assert audit_result["summary"]["cumulative_mutation_total"] == 80


def test_all_cumulative_mutations_remain_rejected(audit_result):
    summary = audit_result["summary"]
    assert summary["cumulative_mutation_rejections"] == 80


def test_independent_snapshot_rebuild_has_zero_mismatches(audit_result):
    checks = audit_result["summary"]["independent_canonical_checks"]
    assert checks["independent_snapshot_mismatches"] == 0
    assert checks["bound_field_comparisons"] == 90
    assert checks["active_runs"] == 6


def test_x218_independent_check_aliasing_is_exposed(audit_result):
    checks = audit_result["summary"]["independent_canonical_checks"]
    assert checks["x218_self_comparison_aliased"] is True
    assert checks["x218_reported_independent_mismatches"] == 0


def test_independent_rebuild_does_not_mutate_snapshot(context):
    _, _, _, frozen, _, _ = context
    before = copy.deepcopy(frozen["snapshot"])
    x222._independent_normalized_runs(frozen["snapshot"])
    assert frozen["snapshot"] == before


def test_valid_timezone_timestamp_is_accepted():
    assert x222._valid_timestamp("2026-12-30T00:00:00+00:00") is True
    assert x222._valid_timestamp("2026-12-30T00:00:00Z") is True


@pytest.mark.parametrize(
    "value",
    [None, float("nan"), "2026-12-30", "not-a-time", 123, []],
)
def test_invalid_timestamp_is_rejected(value):
    assert x222._valid_timestamp(value) is False


def test_nonfinite_performance_number_is_rejected():
    assert x222._finite_positive_number(float("nan")) is False
    assert x222._finite_positive_number(float("inf")) is False
    assert x222._finite_positive_number(1.0) is True


def test_unknown_top_level_claim_has_reason(context):
    _, _, _, _, normalized, expected = context
    run = copy.deepcopy(normalized[0])
    run["engineering_acceptance"] = "PASS"
    reasons = x222._metadata_reasons(run, expected[run["run_id"]], False)
    assert "metadata_unexpected_top_level:engineering_acceptance" in reasons


def test_environment_snapshot_mismatch_has_reason(context):
    _, _, _, _, normalized, expected = context
    run = copy.deepcopy(normalized[0])
    run["environment"]["backend_sha256"] = "forged"
    reasons = x222._metadata_reasons(run, expected[run["run_id"]], False)
    assert "metadata_environment_snapshot_mismatch" in reasons


def test_performance_extra_claim_has_reason(context):
    _, _, _, _, normalized, expected = context
    run = copy.deepcopy(normalized[0])
    run["performance"]["engineering_acceptance"] = "PASS"
    reasons = x222._metadata_reasons(run, expected[run["run_id"]], False)
    assert "metadata_performance_schema" in reasons


def test_numeric_mode_skips_strict_metadata_binding(context):
    x218, x212, x211, frozen, normalized, expected = context
    runs = copy.deepcopy(normalized)
    runs[0]["engineering_acceptance"] = "PASS"
    result = x222._x222_evaluate(x218, x212, x211, frozen, runs, expected, False)
    assert result["x222_accepted"] is True


def test_strict_mode_rejects_top_level_claim(context):
    x218, x212, x211, frozen, normalized, expected = context
    runs = copy.deepcopy(normalized)
    runs[0]["engineering_acceptance"] = "PASS"
    result = x222._x222_evaluate(x218, x212, x211, frozen, runs, expected, True)
    assert result["x218_accepted"] is True
    assert result["x222_accepted"] is False


def test_smoke_run_metadata_is_schema_checked_but_not_identity_bound(context):
    _, _, _, _, normalized, _ = context
    smoke = copy.deepcopy(normalized[0])
    smoke["run_id"] = "harmless_smoke"
    smoke["parameters"]["smoke_steps"] = 12
    assert x222._metadata_reasons(smoke, None, True) == []


def test_resource_usage_is_static(audit_result):
    usage = audit_result["resource_usage"]
    assert usage["solver_steps"] == 0
    assert usage["remote_jobs"] == 0
    assert usage["gpu_jobs"] == 0
    assert usage["node_hours"] == 0.0


def test_disposition_requests_changes(audit_result):
    assert audit_result["disposition"].startswith("REQUEST_CHANGES to X218")


def test_markdown_contains_key_numbers(audit_result):
    text = x222._markdown(audit_result)
    assert "X218 accepted | X222 accepted" in text
    assert "X222 legal controls accepted: `7/7`" in text
    assert "X222 cumulative mutation rejections: `80/80`" in text


def test_result_is_strict_json_serializable(audit_result):
    encoded = json.dumps(audit_result, allow_nan=False)
    assert encoded
    assert json.loads(encoded)["schema"] == "suboff-x222-x218-metadata-provenance-audit/v1"


def test_check_mode_returns_zero(capsys):
    argv = sys.argv
    try:
        sys.argv = ["x222", "--check"]
        assert x222.main() == 0
    finally:
        sys.argv = argv
    output = capsys.readouterr().out
    assert '"ok": true' in output
