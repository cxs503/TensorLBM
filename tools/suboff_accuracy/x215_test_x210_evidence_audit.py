#!/usr/bin/env python3
"""Tests for the X215 adversarial audit of the X210 evidence checker."""

from __future__ import annotations

import json

import pytest

from tools.suboff_accuracy import x215_x210_evidence_audit as x215


@pytest.fixture(scope="module")
def audit_result():
    return x215.run_audit()


@pytest.fixture(scope="module")
def canonical():
    return x215._canonical_artifacts()


@pytest.mark.parametrize("case", x215._mutation_cases(), ids=lambda item: item["name"])
def test_x210_false_accepts_predeclared_evidence_mutation(case):
    assert x215._run_x210_check(case["json_text"], case["markdown_text"]) == 0


@pytest.mark.parametrize("case", x215._mutation_cases(), ids=lambda item: item["name"])
def test_strict_gate_rejects_predeclared_evidence_mutation(case, canonical):
    expected_result, _, expected_markdown = canonical
    with pytest.raises(ValueError):
        x215.validate_evidence(
            case["json_text"], case["markdown_text"], expected_result, expected_markdown
        )


@pytest.mark.parametrize("control", x215._legal_controls(), ids=lambda item: item["name"])
def test_strict_gate_accepts_legal_serialization_controls(control, canonical):
    expected_result, _, expected_markdown = canonical
    parsed = x215.validate_evidence(
        control["json_text"], control["markdown_text"], expected_result, expected_markdown
    )
    assert parsed == expected_result


@pytest.mark.parametrize("case", x215._loader_negatives(), ids=lambda item: item["name"])
def test_strict_json_loader_rejects_ambiguous_or_nonfinite_input(case):
    with pytest.raises(ValueError):
        x215.load_json_strict(case["text"])


def test_canonical_control_is_accepted_by_both_checkers(canonical):
    expected_result, json_text, markdown_text = canonical
    assert x215._run_x210_check(json_text, markdown_text) == 0
    assert (
        x215.validate_evidence(json_text, markdown_text, expected_result, markdown_text)
        == expected_result
    )


def test_audit_summary_matches_preregistered_acceptance(audit_result):
    assert audit_result["summary"] == {
        "n_mutations": 12,
        "x210_false_accepts": 12,
        "x215_strict_rejections": 12,
        "n_legal_controls": 6,
        "legal_control_rejections": 0,
        "n_loader_negatives": 4,
        "loader_rejections": 4,
        "canonical_x210_rc": 0,
        "canonical_strict_accepted": True,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }


def test_audit_binds_target_sources_and_disposition(audit_result):
    assert audit_result["target_commit"] == "cef72cc386bc1776591226d97ddaa81d1729ceb2"
    assert set(audit_result["source_sha256"]) == {
        "tools/suboff_accuracy/x210_stationarity_input_audit.py",
        "tools/suboff_accuracy/x210_test_stationarity_input_audit.py",
        "docs/suboff_accuracy/X210_x201_stationarity_input_audit.json",
        "docs/suboff_accuracy/X210_x201_stationarity_input_audit.md",
    }
    assert all(len(value) == 64 for value in audit_result["source_sha256"].values())
    assert audit_result["disposition"] == "REQUEST_CHANGES_TO_X210_EVIDENCE_CHECKER_BEFORE_REUSE"
    assert audit_result["checks_not_run"]


def test_cli_check_reproduces_committed_evidence(capsys):
    assert x215.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["x210_false_accepts"] == 12
    assert summary["x215_strict_rejections"] == 12
    assert json.loads(x215.OUT_JSON.read_text(encoding="utf-8"))["summary"] == summary


def test_type_strict_comparator_does_not_coerce_bool_int_or_float():
    assert not x215._strict_equal(True, 1)
    assert not x215._strict_equal(False, 0)
    assert not x215._strict_equal(1, 1.0)
    assert not x215._strict_equal(0, 0.0)
    assert x215._strict_equal(1, 1)
    assert x215._strict_equal(1.0, 1.0)


def test_strict_loader_rejects_negative_infinity():
    with pytest.raises(ValueError):
        x215.load_json_strict('{"a": -Infinity}')


def test_markdown_mismatch_is_rejected_even_when_json_is_canonical(canonical):
    expected_result, json_text, markdown_text = canonical
    with pytest.raises(ValueError, match="Markdown"):
        x215.validate_evidence(json_text, markdown_text + "\ntampered\n", expected_result, markdown_text)


def test_semantically_equivalent_json_formatting_is_accepted(canonical):
    expected_result, _, markdown_text = canonical
    compact = json.dumps(expected_result, ensure_ascii=False, separators=(",", ":"))
    assert (
        x215.validate_evidence(compact, markdown_text, expected_result, markdown_text)
        == expected_result
    )
