"""Tests for the X230 residual performance/timestamp audit of X222."""

from __future__ import annotations

import copy
import json
import sys

import pytest

import tools.suboff_accuracy.x230_x222_residual_metadata_audit as x230


@pytest.fixture(scope="module")
def audit_result():
    return x230.run_audit()


@pytest.fixture(scope="module")
def context():
    x222, x218, x212, x211, frozen = x230._load_frozen_x222()
    normalized = frozen["x209"]._identity_normalized_runs(frozen["snapshot"])
    independent = x222._independent_normalized_runs(frozen["snapshot"])
    expected = {run["run_id"]: run for run in independent}
    return x222, x218, x212, x211, frozen, normalized, expected


def test_target_source_and_artifact_hashes(audit_result):
    assert audit_result["target"]["x222_hash_ok"] is True
    assert audit_result["target"]["x222_json_hash_ok"] is True
    assert audit_result["target"]["x222_md_hash_ok"] is True
    assert audit_result["target"]["all_hashes_ok"] is True


def test_canonical_numeric_control_is_accepted(audit_result):
    assert audit_result["canonical_numeric_control"]["x230_accepted"] is True


def test_identity_normalized_control_is_accepted(audit_result):
    assert audit_result["identity_normalized_control"]["x230_accepted"] is True


def test_predeclared_mutation_total(audit_result):
    assert audit_result["summary"]["mutation_total"] == 12


@pytest.mark.parametrize("index", range(12))
def test_x222_false_accepts_each_residual_mutation(audit_result, index):
    assert audit_result["mutations"][index]["x222_accepted"] is True


@pytest.mark.parametrize("index", range(12))
def test_x230_rejects_each_residual_mutation(audit_result, index):
    assert audit_result["mutations"][index]["x230_accepted"] is False


@pytest.mark.parametrize("index", range(12))
def test_each_residual_mutation_has_x230_reason(audit_result, index):
    assert audit_result["mutations"][index]["x230_additional_reasons"]


def test_legal_control_total(audit_result):
    assert audit_result["summary"]["legal_control_total"] == 6


@pytest.mark.parametrize("index", range(6))
def test_each_legal_or_equivalent_control_is_accepted(audit_result, index):
    assert audit_result["legal_controls"][index]["x230_accepted"] is True


def test_reclassified_control_total(audit_result):
    assert audit_result["summary"]["reclassified_control_total"] == 3


@pytest.mark.parametrize("index", range(3))
def test_x222_accepted_reclassified_control(audit_result, index):
    assert audit_result["reclassified_x222_controls"][index]["x222_accepted"] is True


@pytest.mark.parametrize("index", range(3))
def test_x230_rejected_reclassified_control(audit_result, index):
    assert audit_result["reclassified_x222_controls"][index]["x230_accepted"] is False


def test_prior_mutation_total(audit_result):
    assert audit_result["summary"]["prior_mutation_total"] == 80


def test_all_prior_mutations_remain_rejected(audit_result):
    summary = audit_result["summary"]
    assert summary["x230_prior_mutation_rejections"] == 80


def test_independent_snapshot_rebuild_has_zero_mismatches(audit_result):
    checks = audit_result["summary"]["independent_canonical_checks"]
    assert checks["independent_snapshot_mismatches"] == 0
    assert checks["bound_field_comparisons"] == 90
    assert checks["active_runs"] == 6


def test_expected_objects_are_not_aliased(audit_result):
    checks = audit_result["summary"]["independent_canonical_checks"]
    assert checks["x230_expected_objects_aliased"] is False


def test_independent_rebuild_does_not_mutate_snapshot(context):
    x222, _, _, _, frozen, _, _ = context
    before = copy.deepcopy(frozen["snapshot"])
    x222._independent_normalized_runs(frozen["snapshot"])
    assert frozen["snapshot"] == before


def test_wall_time_identity_holds_for_canonical_run(context):
    _, _, _, _, _, normalized, _ = context
    run = normalized[0]
    performance = run["performance"]
    steps = performance["cell_steps"] // run["parameters"]["cells_total"]
    assert performance["wall_seconds"] == performance["s_per_step"] * steps


def test_wall_time_plus_one_has_identity_reason(context):
    _, _, _, _, _, normalized, expected = context
    run = copy.deepcopy(normalized[0])
    run["performance"]["wall_seconds"] += 1.0
    reasons = x230._residual_reasons(run, expected[run["run_id"]], True)
    assert "x230_performance_wall_identity" in reasons
    assert "x230_performance_snapshot_mismatch" in reasons


def test_coherent_timing_change_has_snapshot_reason(context):
    _, _, _, _, _, normalized, expected = context
    run = copy.deepcopy(normalized[0])
    run["performance"]["s_per_step"] *= 2.0
    run["performance"]["wall_seconds"] *= 2.0
    reasons = x230._residual_reasons(run, expected[run["run_id"]], True)
    assert "x230_performance_wall_identity" not in reasons
    assert "x230_performance_snapshot_mismatch" in reasons


def test_non_utc_timestamp_has_reason(context):
    _, _, _, _, _, normalized, expected = context
    run = copy.deepcopy(normalized[0])
    run["created_utc"] = "2026-12-30T22:47:24.187802+08:00"
    reasons = x230._residual_reasons(run, expected[run["run_id"]], True)
    assert "x230_created_utc_not_utc" in reasons


def test_future_timestamp_has_snapshot_reason(context):
    _, _, _, _, _, normalized, expected = context
    run = copy.deepcopy(normalized[0])
    run["created_utc"] = "2099-01-01T00:00:00Z"
    reasons = x230._residual_reasons(run, expected[run["run_id"]], True)
    assert "x230_created_utc_snapshot_mismatch" in reasons


def test_equivalent_z_timestamp_is_accepted(context):
    _, _, _, _, _, normalized, expected = context
    run = copy.deepcopy(normalized[0])
    run["created_utc"] = x230._format_utc_z(run["created_utc"])
    assert x230._residual_reasons(run, expected[run["run_id"]], True) == []


def test_claim_bearing_audit_note_has_reason(context):
    _, _, _, _, _, normalized, expected = context
    run = copy.deepcopy(normalized[0])
    run["audit_note"] = "engineering acceptance PASS"
    reasons = x230._residual_reasons(run, expected[run["run_id"]], True)
    assert "x230_audit_note_presence_mismatch" in reasons


def test_smoke_run_is_schema_checked_but_not_snapshot_bound(context):
    _, _, _, _, _, normalized, _ = context
    smoke = copy.deepcopy(normalized[0])
    smoke["run_id"] = "harmless_smoke"
    smoke["parameters"]["smoke_steps"] = 12
    assert x230._residual_reasons(smoke, None, True) == []


def test_resource_usage_is_static(audit_result):
    usage = audit_result["resource_usage"]
    assert usage["solver_steps"] == 0
    assert usage["remote_jobs"] == 0
    assert usage["gpu_jobs"] == 0
    assert usage["node_hours"] == 0.0


def test_disposition_requests_changes(audit_result):
    assert audit_result["disposition"].startswith("REQUEST_CHANGES to X222")


def test_markdown_contains_key_numbers(audit_result):
    text = x230._markdown(audit_result)
    assert "X230 legal/equivalent controls accepted: `6/6`" in text
    assert "X230 residual mutation rejections: `12/12`" in text
    assert "X230 prior mutation rejections: `80/80`" in text


def test_result_is_strict_json_serializable(audit_result):
    encoded = json.dumps(audit_result, allow_nan=False)
    assert encoded
    assert json.loads(encoded)["schema"] == "suboff-x230-x222-residual-metadata-audit/v1"


def test_check_mode_returns_zero(capsys):
    assert x230.main(["--check"]) == 0
    output = capsys.readouterr().out
    assert '"ok": true' in output


def test_optimized_check_mode_returns_zero(capsys):
    assert x230.main(["--check"]) == 0
    assert '"ok": true' in capsys.readouterr().out
