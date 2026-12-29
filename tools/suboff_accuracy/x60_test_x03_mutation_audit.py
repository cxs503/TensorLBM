"""Tests for the X60 independent X03 mutation-audit harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "src"))

import x60_x03_mutation_audit as x60  # noqa: E402


def _source() -> str:
    return (REPO / x60.TARGET_REL).read_text(encoding="utf-8")


def test_catalog_has_twenty_unique_predeclared_mutations() -> None:
    assert len(x60.MUTATIONS) == 20
    assert len({mutation.id for mutation in x60.MUTATIONS}) == 20
    assert len({mutation.probe for mutation in x60.MUTATIONS}) == 20
    source = _source()
    for mutation in x60.MUTATIONS:
        assert source.count(mutation.old) == 1, mutation.id
        assert mutation.severity in {"low", "medium", "high"}
        assert mutation.remediation


def test_apply_mutation_rejects_missing_or_ambiguous_patterns() -> None:
    mutation = x60.MUTATIONS[0]
    with pytest.raises(ValueError, match="expected one match, found 0"):
        x60.apply_mutation("", mutation)
    with pytest.raises(ValueError, match="expected one match, found 2"):
        x60.apply_mutation(mutation.old + mutation.old, mutation)


def test_all_independent_probes_pass_on_the_unmodified_target() -> None:
    module = x60._load_module(_source(), "x60_test_baseline")
    for mutation in x60.MUTATIONS:
        result = x60.run_probe(module, mutation.probe)
        assert result["passed"], (mutation.id, result)


@pytest.mark.parametrize("mutation", x60.MUTATIONS, ids=lambda mutation: mutation.id)
def test_each_predeclared_mutation_is_killed_by_its_independent_probe(mutation: x60.Mutation) -> None:
    module = x60._load_module(x60.apply_mutation(_source(), mutation), f"x60_test_{mutation.id}")
    result = x60.run_probe(module, mutation.probe)
    assert result["passed"] is False, (mutation.id, result)


def test_probe_failure_is_evidence_not_an_uncaught_exception() -> None:
    module = x60._load_module(x60.apply_mutation(_source(), x60.MUTATIONS[0]), "x60_test_failure")
    result = x60.run_probe(module, "injection_mass")
    assert result["passed"] is False
    assert "AssertionError" in result["detail"]


def test_pytest_summary_parser_handles_pass_fail_skip() -> None:
    assert x60._parse_pytest("2 passed, 1 failed, 3 skipped in 0.4s") == {
        "passed": 2,
        "failed": 1,
        "skipped": 3,
    }


def test_render_markdown_contains_identity_counts_and_disposition() -> None:
    report = {
        "schema": x60.SCHEMA,
        "target": {"path": str(x60.TARGET_REL), "source_commit": "0" * 40, "sha256": "a" * 64},
        "baseline": {"tests": None, "probes": {mutation.id: {"passed": True} for mutation in x60.MUTATIONS}},
        "mutations": [
            {
                "id": mutation.id,
                "title": mutation.title,
                "severity": mutation.severity,
                "existing_tests_killed": False,
                "existing_tests_error": False,
                "probe_killed": True,
                "detected": True,
                "probe_result": {"detail": "killed"},
                "rationale": mutation.rationale,
                "remediation": mutation.remediation,
            }
            for mutation in x60.MUTATIONS
        ],
        "summary": {
            "n_mutants": 20,
            "existing_tests_killed": 0,
            "existing_tests_survived": 20,
            "independent_probes_killed": 20,
            "combined_killed": 20,
            "combined_survivors": [],
            "hypothesis_existing_tests_ge_15": False,
            "acceptance_pass": False,
        },
    }
    text = x60.render_markdown(report)
    assert "Existing tests alone killed **0/20**" in text
    assert "Independent probes killed **20/20**" in text
    assert "Approve with notes" in text
    json.dumps(report, allow_nan=False)
