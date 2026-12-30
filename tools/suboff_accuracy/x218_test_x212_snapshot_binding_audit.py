#!/usr/bin/env python3
"""Tests for the X218 residual snapshot-binding audit of X212."""

from __future__ import annotations

import copy
import json
import math
import sys

import pytest

from tools.suboff_accuracy import x218_x212_snapshot_binding_audit as x218


@pytest.fixture(scope="module")
def audit_result():
    return x218.run_audit()


@pytest.fixture(scope="module")
def context():
    x212, x211, frozen = x218._load_frozen_x212()
    normalized = frozen["x209"]._identity_normalized_runs(frozen["snapshot"])
    expected = {run["run_id"]: run for run in normalized}
    return x212, x211, frozen, normalized, expected


def test_frozen_target_hashes(audit_result):
    assert audit_result["target"]["x212_hash_ok"] is True
    assert audit_result["target"]["all_hashes_ok"] is True
    assert audit_result["target"]["x212_commit"] == x218.TARGET_X212_COMMIT


def test_canonical_numeric_control_accepted(audit_result):
    assert audit_result["canonical_numeric_control"]["x218_accepted"] is True


def test_identity_normalized_full_control_accepted(audit_result):
    assert audit_result["identity_normalized_control"]["x218_accepted"] is True
    assert audit_result["identity_normalized_control"]["x218_additional_reasons"] == []


def test_mutation_total(audit_result):
    assert audit_result["summary"]["mutation_total"] == 12


def test_x212_false_accept_count(audit_result):
    assert audit_result["summary"]["x212_false_accepts"] == 12


def test_x218_mutation_rejection_count(audit_result):
    assert audit_result["summary"]["x218_mutation_rejections"] == 12


@pytest.mark.parametrize("index", range(12))
def test_each_mutation_is_false_accepted_by_x212(audit_result, index):
    assert audit_result["mutations"][index]["x212_accepted"] is True


@pytest.mark.parametrize("index", range(12))
def test_each_mutation_is_rejected_by_x218(audit_result, index):
    assert audit_result["mutations"][index]["x218_accepted"] is False


@pytest.mark.parametrize("index", range(12))
def test_each_mutation_has_snapshot_binding_reason(audit_result, index):
    reasons = audit_result["mutations"][index]["x218_additional_reasons"]
    assert reasons
    assert all("snapshot_" in reason for reason in reasons)


def test_legal_control_total(audit_result):
    assert audit_result["summary"]["legal_control_total"] == 7


@pytest.mark.parametrize("index", range(7))
def test_each_legal_control_is_accepted(audit_result, index):
    assert audit_result["legal_controls"][index]["x218_accepted"] is True


def test_prior_mutation_total_at_least_40(audit_result):
    assert audit_result["summary"]["prior_mutation_total"] >= 40


def test_all_prior_mutations_rejected(audit_result):
    summary = audit_result["summary"]
    assert summary["x218_prior_mutation_rejections"] == summary["prior_mutation_total"]


def test_prior_mutations_include_all_four_gates(audit_result):
    prefixes = {item["id"].split("-")[0] for item in audit_result["prior_mutations"]}
    assert prefixes == {"X206", "X209", "X211", "X212"}


def test_malformed_probes_rejected(audit_result):
    summary = audit_result["summary"]
    assert summary["malformed_probe_total"] == 3
    assert summary["x218_malformed_rejections"] == 3


def test_independent_canonical_binding_checks(audit_result):
    checks = audit_result["summary"]["independent_canonical_checks"]
    assert checks["all_frozen_hashes_ok"] is True
    assert checks["normalized_binding_field_mismatches"] == 0
    assert checks["bound_field_comparisons"] == 78
    assert checks["active_runs"] == 6


def test_strict_equal_distinguishes_bool_and_int():
    assert x218._strict_equal(True, 1) is False
    assert x218._strict_equal(1, True) is False


def test_strict_equal_distinguishes_int_and_float():
    assert x218._strict_equal(1, 1.0) is False
    assert x218._strict_equal(1.0, 1) is False


def test_strict_equal_distinguishes_signed_zero():
    assert x218._strict_equal(0.0, -0.0) is False
    assert x218._strict_equal(-0.0, 0.0) is False


def test_strict_equal_ignores_dict_order():
    assert x218._strict_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}) is True


def test_strict_equal_checks_list_order():
    assert x218._strict_equal([1, 2], [2, 1]) is False


def test_strict_equal_rejects_nonfinite_floats():
    assert x218._strict_equal(math.nan, math.nan) is False
    assert x218._strict_equal(math.inf, math.inf) is False


def test_binding_reasons_for_unknown_run_id():
    assert x218._binding_reasons({"run_id": "unknown"}, None) == ["snapshot_run_id_not_bound"]


def test_binding_reasons_for_missing_field():
    expected = {field: index for index, field in enumerate(x218.BOUND_FIELDS)}
    actual = copy.deepcopy(expected)
    del actual["samples"]
    reasons = x218._binding_reasons(actual, expected)
    assert "snapshot_field_missing:samples" in reasons


def test_numeric_mode_skips_identity_binding(context):
    x212, x211, frozen, normalized, expected = context
    runs = copy.deepcopy(normalized)
    x218._mutate_both(runs, 60.0, lambda run: run["parameters"].__setitem__("backend", "python"))
    result = x218._x218_evaluate(x212, x211, frozen, runs, expected, False)
    assert result["x218_accepted"] is True


def test_strict_mode_rejects_backend_mutation(context):
    x212, x211, frozen, normalized, expected = context
    runs = copy.deepcopy(normalized)
    x218._mutate_both(runs, 60.0, lambda run: run["parameters"].__setitem__("backend", "python"))
    result = x218._x218_evaluate(x212, x211, frozen, runs, expected, True)
    assert result["x212_accepted"] is True
    assert result["x218_accepted"] is False
    assert any("parameters" in reason for reason in result["x218_additional_reasons"])


def test_raw_sample_mutation_is_rejected(context):
    x212, x211, frozen, normalized, expected = context
    runs = copy.deepcopy(normalized)
    runs[0]["samples"][0][2] += 1.0
    result = x218._x218_evaluate(x212, x211, frozen, runs, expected, True)
    assert result["x212_accepted"] is False
    assert result["x218_accepted"] is False


def test_reference_note_mutation_is_rejected(context):
    x212, x211, frozen, normalized, expected = context
    runs = copy.deepcopy(normalized)
    x218._mutate_both(
        runs,
        60.0,
        lambda run: run["force"].__setitem__("reference_note", "unsupported accuracy claim"),
    )
    result = x218._x218_evaluate(x212, x211, frozen, runs, expected, True)
    assert result["x212_accepted"] is True
    assert result["x218_accepted"] is False
    assert any("force" in reason for reason in result["x218_additional_reasons"])


def test_resource_usage_is_static(audit_result):
    usage = audit_result["resource_usage"]
    assert usage["solver_steps"] == 0
    assert usage["remote_jobs"] == 0
    assert usage["gpu_jobs"] == 0
    assert usage["node_hours"] == 0.0


def test_disposition_requests_changes(audit_result):
    assert audit_result["disposition"].startswith("REQUEST_CHANGES to X212")


def test_markdown_contains_key_numbers(audit_result):
    text = x218._markdown(audit_result)
    assert "X212 false accepts: `12/12`" in text
    assert "X218 mutation rejections: `12/12`" in text
    assert "X218 legal controls accepted: `7/7`" in text


def test_result_is_strict_json_serializable(audit_result):
    encoded = json.dumps(audit_result, allow_nan=False)
    assert encoded
    assert json.loads(encoded)["schema"] == "suboff-x218-x212-snapshot-binding-audit/v1"


def test_check_mode_returns_zero(capsys):
    argv = sys.argv
    try:
        sys.argv = ["x218", "--check"]
        assert x218.main() == 0
    finally:
        sys.argv = argv
    output = capsys.readouterr().out
    assert '"ok": true' in output
