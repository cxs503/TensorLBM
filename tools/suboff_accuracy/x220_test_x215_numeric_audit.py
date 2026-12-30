#!/usr/bin/env python3
"""Tests for the X220 residual numeric-representation audit."""

from __future__ import annotations

import copy
import json
import math

import pytest

from tools.suboff_accuracy import x220_x215_numeric_audit as x220


@pytest.fixture(scope="module")
def audit_result():
    return x220.run_audit()


@pytest.fixture(scope="module")
def canonical():
    return x220._canonical_artifacts()


@pytest.mark.parametrize("case", x220._mutation_cases(), ids=lambda item: item["name"])
def test_x215_false_accepts_predeclared_numeric_mutation(case, canonical):
    expected, _, markdown = canonical
    assert (
        x220._outcome(
            x220.x215.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown
        )["status"]
        == "accepted"
    )


@pytest.mark.parametrize("case", x220._mutation_cases(), ids=lambda item: item["name"])
def test_x220_rejects_predeclared_numeric_mutation(case, canonical):
    expected, _, markdown = canonical
    outcome = x220._outcome(
        x220.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown
    )
    assert outcome["status"] == "rejected"
    assert outcome["error_type"] in {"StrictJSONError", "ValueError"}


@pytest.mark.parametrize("control", x220._legal_controls(), ids=lambda item: item["name"])
def test_x220_accepts_legal_serialization_control(control, canonical):
    expected, _, markdown = canonical
    parsed = x220.validate_evidence(control["json_text"], control["markdown_text"], expected, markdown)
    assert parsed == expected


@pytest.mark.parametrize("case", x220._loader_negatives(), ids=lambda item: item["name"])
def test_x220_loader_rejects_ambiguous_or_lossy_json(case):
    with pytest.raises(ValueError):
        x220.load_json_strict(case["text"])


@pytest.mark.parametrize(
    "case",
    [item for item in x220._loader_negatives() if item["name"] in {"positive_underflow", "negative_underflow"}],
    ids=lambda item: item["name"],
)
def test_x215_loader_false_accepts_underflow(case):
    assert x220.x215.load_json_strict(case["text"]) == {"a": 0.0}


def test_canonical_control_is_accepted_by_both_gates(canonical):
    expected, json_text, markdown = canonical
    assert x220.x215.validate_evidence(json_text, markdown, expected, markdown) == expected
    assert x220.validate_evidence(json_text, markdown, expected, markdown) == expected


def test_audit_summary_matches_preregistered_acceptance(audit_result):
    assert audit_result["summary"] == {
        "n_mutations": 12,
        "x215_false_accepts": 12,
        "x220_mutation_rejections": 12,
        "n_underflow_mutations": 6,
        "x215_underflow_false_accepts": 6,
        "n_signed_zero_mutations": 6,
        "x215_signed_zero_false_accepts": 6,
        "n_legal_controls": 6,
        "x220_legal_control_accepts": 6,
        "n_loader_negatives": 7,
        "x215_loader_false_accepts": 2,
        "x220_loader_rejections": 7,
        "canonical_x215_accepted": True,
        "canonical_x220_accepted": True,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_target_hashes_are_bound(audit_result):
    assert audit_result["target_hashes_ok"] == {"x215": True, "x210": True}
    assert audit_result["source_sha256"] == {
        "tools/suboff_accuracy/x215_x210_evidence_audit.py": x220.TARGET_X215_SHA256,
        "tools/suboff_accuracy/x210_stationarity_input_audit.py": x220.TARGET_X210_SHA256,
    }


def test_target_commit_is_bound(audit_result):
    assert audit_result["target_commit"] == x220.TARGET_COMMIT


def test_strict_equal_distinguishes_signed_zero():
    assert not x220._strict_equal(0.0, -0.0)
    assert not x220._strict_equal(-0.0, 0.0)
    assert x220._strict_equal(0.0, 0.0)
    assert x220._strict_equal(-0.0, -0.0)


def test_strict_equal_distinguishes_bool_int_and_float():
    assert not x220._strict_equal(True, 1)
    assert not x220._strict_equal(False, 0)
    assert not x220._strict_equal(1, 1.0)
    assert not x220._strict_equal(0, 0.0)


def test_strict_equal_rejects_nonfinite_floats():
    assert not x220._strict_equal(math.nan, math.nan)
    assert not x220._strict_equal(math.inf, math.inf)
    assert not x220._strict_equal(-math.inf, -math.inf)


@pytest.mark.parametrize("token", ["1e-9999", "-1e-9999", "9e-3240"])
def test_parser_rejects_nonzero_underflow(token):
    with pytest.raises(x220.StrictJSONError, match="underflows"):
        x220.load_json_strict('{"a": ' + token + "}")


@pytest.mark.parametrize("token", ["0e-9999", "-0e-9999", "0.0", "-0.0"])
def test_parser_accepts_exact_zero_tokens(token):
    assert x220.load_json_strict('{"a": ' + token + "}") == {"a": float(token)}


def test_parser_rejects_overflow():
    with pytest.raises(x220.StrictJSONError, match="non-finite"):
        x220.load_json_strict('{"a": 1e999}')


def test_markdown_tamper_is_rejected(canonical):
    expected, json_text, markdown = canonical
    with pytest.raises(ValueError, match="Markdown"):
        x220.validate_evidence(json_text, markdown + "\ntampered\n", expected, markdown)


def test_type_mutation_is_rejected(canonical):
    expected, json_text, markdown = canonical
    mutated = json_text.replace('"schema_version": 1', '"schema_version": true', 1)
    with pytest.raises(ValueError, match="JSON evidence"):
        x220.validate_evidence(mutated, markdown, expected, markdown)


def test_cli_check_returns_zero(capsys):
    assert x220.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x215_false_accepts"] == 12
    assert summary["x220_mutation_rejections"] == 12
    committed = json.loads(x220.OUT_JSON.read_text(encoding="utf-8"))
    assert committed["summary"] == summary


def test_markdown_contains_key_numbers(audit_result):
    text = x220._render_markdown(audit_result)
    assert "12/12" in text
    assert "6/6" in text
    assert "underflow" in text
    assert "signed zero" in text


def test_result_is_strict_json_serializable(audit_result):
    encoded = json.dumps(audit_result, allow_nan=False)
    assert json.loads(encoded)["lane"] == "X220"


def test_resource_usage_is_static(audit_result):
    summary = audit_result["summary"]
    assert summary["solver_steps"] == 0
    assert summary["remote_jobs"] == 0
    assert summary["gpu_jobs"] == 0
    assert summary["node_hours"] == 0.0


def test_disposition_requests_changes(audit_result):
    assert audit_result["disposition"] == "REQUEST_CHANGES_TO_X215_NUMERIC_CHECKER_BEFORE_REUSE"


def test_pilot_disclosure_is_preserved(audit_result):
    assert any("pilot-informed" in item for item in audit_result["independence_limitations"])


def test_mutation_names_are_unique(audit_result):
    names = [row["name"] for row in audit_result["mutations"]]
    assert len(names) == len(set(names)) == 12


def test_each_zero_float_field_has_four_mutations(audit_result):
    rows = audit_result["mutations"]
    for path, _, _ in x220.ZERO_FLOAT_FIELDS:
        assert sum(row["field"] == path for row in rows) == 4


def test_prior_x215_legal_controls_are_preserved(audit_result):
    assert [row["name"] for row in audit_result["legal_controls"]] == [
        "canonical",
        "sorted_keys",
        "compact_json",
        "indent_four",
        "ascii_escapes",
        "extra_trailing_newline",
    ]


def test_copy_of_canonical_result_is_not_mutated(audit_result, canonical):
    expected, _, _ = canonical
    snapshot = copy.deepcopy(expected)
    assert expected == snapshot
    assert audit_result["canonical_control"]["x220"]["status"] == "accepted"
