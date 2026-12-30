"""Tests for the X225 residual numeric-lexical audit of X220."""

from __future__ import annotations

import copy
import decimal
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x220_x215_numeric_audit as x220
from tools.suboff_accuracy import x225_x220_numeric_lexical_audit as x225


@pytest.fixture(scope="module")
def canonical():
    return x225._canonical_artifacts()


@pytest.fixture(scope="module")
def mutation_cases(canonical):
    return x225._mutation_cases()


@pytest.fixture(scope="module")
def legal_controls(canonical):
    return x225._legal_controls()


@pytest.fixture(scope="module")
def audit_result():
    return x225.run_audit()


@pytest.mark.parametrize("index", range(12))
def test_x220_false_accepts_and_x225_rejects_each_mutation(index, mutation_cases, canonical):
    case = mutation_cases[index]
    expected, _, markdown = canonical
    old = x225._outcome(
        x220.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown
    )
    new = x225._outcome(
        x225.validate_evidence, case["json_text"], case["markdown_text"], expected, markdown
    )
    assert old["status"] == "accepted"
    assert new["status"] == "rejected"
    assert new["error_type"] == "ValueError"


@pytest.mark.parametrize("index", range(10))
def test_both_gates_accept_every_legal_control(index, legal_controls, canonical):
    control = legal_controls[index]
    expected, _, markdown = canonical
    assert (
        x225._outcome(
            x220.validate_evidence, control["json_text"], control["markdown_text"], expected, markdown
        )["status"]
        == "accepted"
    )
    assert (
        x225._outcome(
            x225.validate_evidence, control["json_text"], control["markdown_text"], expected, markdown
        )["status"]
        == "accepted"
    )


@pytest.mark.parametrize("case", x225._loader_negatives(), ids=lambda item: item["name"])
def test_x225_loader_rejects_ambiguous_or_lossy_range_json(case):
    with pytest.raises(ValueError):
        x225.load_json_strict(case["text"])


@pytest.mark.parametrize(
    "case",
    [item for item in x225._loader_negatives() if item["name"] in {"positive_underflow", "negative_underflow"}],
    ids=lambda item: item["name"],
)
def test_x220_loader_rejects_underflow(case):
    with pytest.raises(ValueError):
        x220.load_json_strict(case["text"])


def test_canonical_control_is_accepted_by_both_gates(canonical):
    expected, json_text, markdown = canonical
    assert x220.validate_evidence(json_text, markdown, expected, markdown) == expected
    parsed = x225.validate_evidence(json_text, markdown, expected, markdown)
    assert x225._strict_equal(parsed, expected)


def test_audit_summary_matches_preregistered_acceptance(audit_result):
    assert audit_result["summary"] == {
        "n_mutations": 12,
        "x220_false_accepts": 12,
        "x225_mutation_rejections": 12,
        "n_legal_controls": 10,
        "x220_legal_control_accepts": 10,
        "x225_legal_control_accepts": 10,
        "n_exact_value_controls": 4,
        "n_loader_negatives": 7,
        "x220_loader_false_accepts": 0,
        "x225_loader_rejections": 7,
        "canonical_x220_accepted": True,
        "canonical_x225_accepted": True,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_target_hash_and_artifacts_are_bound(audit_result):
    assert audit_result["target_hashes_ok"] == {"x220": True}
    assert audit_result["source_sha256"] == {
        "tools/suboff_accuracy/x220_x215_numeric_audit.py": x225.TARGET_X220_SHA256
    }
    assert audit_result["reviewed_artifacts"] == [
        "tools/suboff_accuracy/x220_x215_numeric_audit.py",
        "tools/suboff_accuracy/x220_test_x215_numeric_audit.py",
        "docs/suboff_accuracy/X220_x215_numeric_audit.json",
        "docs/suboff_accuracy/X220_x215_numeric_audit.md",
    ]


def test_target_commit_is_bound(audit_result):
    assert audit_result["target_commit"] == x225.TARGET_COMMIT


def test_strict_equal_accepts_exact_decimal_equivalents():
    assert x225._strict_equal(decimal.Decimal("0.5"), 0.5)
    assert x225._strict_equal(decimal.Decimal("5e-1"), 0.5)
    assert x225._strict_equal(decimal.Decimal("2.75170"), 2.7517)
    assert x225._strict_equal(decimal.Decimal("1.5e1"), 15.0)


@pytest.mark.parametrize(
    "token,canonical",
    [
        ("0.50000000000000001", 0.5),
        ("5.0000000000000001e-1", 0.5),
        ("15.0000000000000001", 15.0),
        ("2.7517000000000001", 2.7517),
    ],
)
def test_strict_equal_rejects_same_float_different_decimal(token, canonical):
    assert float(decimal.Decimal(token)) == canonical
    assert not x225._strict_equal(decimal.Decimal(token), canonical)


def test_strict_equal_distinguishes_signed_zero():
    assert not x225._strict_equal(decimal.Decimal("0.0"), -0.0)
    assert not x225._strict_equal(decimal.Decimal("-0.0"), 0.0)
    assert x225._strict_equal(decimal.Decimal("0.0"), 0.0)
    assert x225._strict_equal(decimal.Decimal("-0.0"), -0.0)
    assert x225._strict_equal(decimal.Decimal("-0e-9999"), -0.0)


def test_strict_equal_distinguishes_bool_int_and_float():
    assert not x225._strict_equal(True, 1)
    assert not x225._strict_equal(False, 0)
    assert not x225._strict_equal(1, 1.0)
    assert not x225._strict_equal(decimal.Decimal("1.0"), 1)
    assert not x225._strict_equal(1.0, 1.0)


def test_strict_equal_rejects_nonfinite_floats():
    assert not x225._strict_equal(decimal.Decimal("NaN"), math.nan)
    assert not x225._strict_equal(decimal.Decimal("Infinity"), math.inf)
    assert not x225._strict_equal(decimal.Decimal("-Infinity"), -math.inf)


@pytest.mark.parametrize("token", ["1e-9999", "-1e-9999", "9e-3240"])
def test_parser_rejects_nonzero_underflow(token):
    with pytest.raises(x225.StrictJSONError, match="underflows"):
        x225.load_json_strict('{"a": ' + token + "}")


@pytest.mark.parametrize("token", ["0e-9999", "-0e-9999", "0.0", "-0.0"])
def test_parser_preserves_exact_and_signed_zero(token):
    parsed = x225.load_json_strict('{"a": ' + token + "}")
    assert parsed["a"] == decimal.Decimal(token)
    assert parsed["a"].is_signed() == decimal.Decimal(token).is_signed()


def test_parser_rejects_overflow():
    with pytest.raises(x225.StrictJSONError, match="non-finite"):
        x225.load_json_strict('{"a": 1e999}')


def test_markdown_tamper_is_rejected(canonical):
    expected, json_text, markdown = canonical
    with pytest.raises(ValueError, match="Markdown"):
        x225.validate_evidence(json_text, markdown + "\ntampered\n", expected, markdown)


def test_type_mutation_is_rejected(canonical):
    expected, json_text, markdown = canonical
    mutated = json_text.replace('"schema_version": 1', '"schema_version": true', 1)
    with pytest.raises(ValueError, match="JSON evidence"):
        x225.validate_evidence(mutated, markdown, expected, markdown)


def test_cli_check_returns_zero(capsys):
    assert x225.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x220_false_accepts"] == 12
    assert summary["x225_mutation_rejections"] == 12
    committed = json.loads(x225.OUT_JSON.read_text(encoding="utf-8"))
    assert committed["summary"] == summary


def test_markdown_contains_key_numbers(audit_result):
    text = x225._render_markdown(audit_result)
    assert "12/12" in text
    assert "10/10" in text
    assert "Decimal" in text
    assert "precision-loss" in text


def test_result_is_strict_json_serializable(audit_result):
    encoded = json.dumps(audit_result, allow_nan=False)
    assert json.loads(encoded)["lane"] == "X225"


def test_resource_usage_is_static(audit_result):
    summary = audit_result["summary"]
    assert summary["solver_steps"] == 0
    assert summary["remote_jobs"] == 0
    assert summary["gpu_jobs"] == 0
    assert summary["node_hours"] == 0.0


def test_disposition_requests_changes(audit_result):
    assert audit_result["disposition"] == "REQUEST_CHANGES_TO_X220_NUMERIC_CHECKER_BEFORE_REUSE"


def test_pilot_disclosure_is_preserved(audit_result):
    assert any("pilot checks" in item for item in audit_result["independence_limitations"])


def test_mutation_names_are_unique(audit_result):
    names = [row["name"] for row in audit_result["mutations"]]
    assert len(names) == len(set(names)) == 12


def test_each_float_field_has_four_mutations(audit_result):
    rows = audit_result["mutations"]
    for spec in x225.FLOAT_FIELDS:
        assert sum(row["field"] == spec["path"] for row in rows) == 4


def test_legal_control_names_are_preserved(audit_result):
    assert [row["name"] for row in audit_result["legal_controls"]] == [
        "canonical",
        "sorted_keys",
        "compact_json",
        "indent_four",
        "ascii_escapes",
        "extra_trailing_newline",
        "exact_dt_scientific",
        "exact_flow_through_scientific",
        "exact_ci95_trailing_zero",
        "exact_zero_exponent",
    ]


def test_copy_of_canonical_result_is_not_mutated(audit_result, canonical):
    expected, _, _ = canonical
    snapshot = copy.deepcopy(expected)
    assert expected == snapshot
    assert audit_result["canonical_control"]["x225"]["status"] == "accepted"


def test_experimental_design_contract_is_complete(audit_result):
    design = audit_result["experimental_design"]
    assert {
        "decision",
        "alternatives",
        "metrics",
        "baseline_control",
        "predeclared_thresholds",
        "stopping_rule",
        "variables_confounders",
        "repetition_rationale",
        "environment",
        "analysis",
        "safety_resource_limits",
        "interpretation_limits",
    } <= set(design)
    assert design["predeclared_thresholds"]["remote_jobs"] == 0


def test_artifacts_are_within_size_limit():
    for path in (x225.OUT_JSON, x225.OUT_MD, x225.PREREG):
        assert path.stat().st_size <= 5 * 1024 * 1024
        assert isinstance(path, Path)
