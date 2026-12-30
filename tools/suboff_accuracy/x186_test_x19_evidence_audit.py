#!/usr/bin/env python3
"""Regression tests for the X186 adversarial audit of the X19 evidence gate."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import x186_x19_evidence_audit as audit  # noqa: E402
import x19_variant_sensitivity as x19  # noqa: E402


@pytest.fixture(scope="module")
def canonical() -> dict:
    return audit.strict_load(audit.X19_EVIDENCE)


@pytest.fixture(scope="module")
def expected() -> dict:
    return x19.build_report(audit.X19_EXTRACT)


@pytest.fixture(scope="module")
def report() -> dict:
    return audit.build_report()


def test_canonical_x19_check_passes(report: dict) -> None:
    assert report["canonical"]["x19_check"]["rc"] == 0
    assert report["canonical"]["stable_sha256"] == audit.strict_load(audit.X19_EVIDENCE)["stable_sha256"]


def test_strict_gate_accepts_canonical(report: dict, canonical: dict, expected: dict) -> None:
    verdict = audit.validate_saved_x19(canonical, expected)
    assert verdict["accepted"] is True
    assert verdict["reasons"] == []
    assert report["canonical"]["strict_accept"] is True


def test_predeclared_mutation_counts(report: dict) -> None:
    assert report["summary"]["mutation_count"] == 16
    assert report["summary"]["x19_false_accepts"] == 16
    assert report["summary"]["strict_rejections"] == 16
    assert report["summary"]["gate_pass"] is True


def test_legal_control_counts(report: dict) -> None:
    assert report["summary"]["legal_control_count"] == 8
    assert report["summary"]["legal_controls_accepted"] == 8
    assert all(item["strict_accept"] for item in report["legal_controls"])


def test_independent_force_row_count(report: dict) -> None:
    assert report["independent_recompute"]["row_count"] == 7
    assert report["summary"]["independent_row_count"] == 7


def test_independent_arithmetic_is_exact_to_threshold(report: dict) -> None:
    assert report["independent_recompute"]["algebraic_max_relative_error"] <= 1.0e-12
    assert report["summary"]["independent_algebraic_max_relative_error"] == 0.0


def test_dense_geometry_cross_check(report: dict) -> None:
    independent = report["independent_recompute"]
    assert independent["geometry_comparison_count"] == 8
    assert independent["geometry_max_relative_error"] <= independent["geometry_tolerance"]


def test_target_and_source_hashes_are_bound(report: dict) -> None:
    assert report["target"]["commit"] == audit.TARGET_COMMIT
    assert report["target"]["tool_sha256"] == audit.TARGET_TOOL_SHA256
    assert report["target"]["evidence_sha256"] == audit.TARGET_EVIDENCE_SHA256
    assert report["target"]["extract_sha256"] == audit.TARGET_EXTRACT_SHA256
    assert report["target"]["source_sha256"] == audit.SOURCE_SHA256


def test_report_stable_hash_authenticates_payload(report: dict) -> None:
    stable = report["stable_sha256"]
    payload = dict(report)
    payload.pop("stable_sha256")
    assert audit.canonical_sha256(payload) == stable


def test_markdown_contains_key_numbers(report: dict) -> None:
    text = audit.render_markdown(report)
    assert "16/16" in text
    assert "8/8" in text
    assert "0.000e+00" in text
    assert "not evaluated" in text


def test_findings_are_severity_ranked(report: dict) -> None:
    severities = [item["severity"] for item in report["findings"]]
    assert severities == ["HIGH", "HIGH", "MEDIUM", "MEDIUM"]
    assert all(item["evidence"] and item["remediation"] for item in report["findings"])


def test_disposition_requests_changes(report: dict) -> None:
    assert report["disposition"] == "REQUEST_CHANGES_TO_X19_EVIDENCE_GATE"
    assert "Flow-solver execution" in " ".join(report["checks_not_run"])


def test_strict_parser_rejects_duplicate_keys() -> None:
    with pytest.raises(audit.StrictJSONError, match="duplicate key"):
        audit.strict_load_bytes(b'{"a": 1, "a": 2}')


@pytest.mark.parametrize("token", [b"NaN", b"Infinity", b"-Infinity"])
def test_strict_parser_rejects_nonfinite_constants(token: bytes) -> None:
    with pytest.raises(audit.StrictJSONError, match="non-finite"):
        audit.strict_load_bytes(b'{"x": ' + token + b"}")


def test_strict_comparison_distinguishes_bool_and_int() -> None:
    assert audit.strict_differences({"x": False}, {"x": 0})


def test_strict_comparison_distinguishes_signed_zero() -> None:
    assert audit.strict_differences({"x": -0.0}, {"x": 0.0})


def test_missing_wall_time_is_rejected(canonical: dict, expected: dict) -> None:
    mutated = copy.deepcopy(canonical)
    mutated.pop("wall_s")
    verdict = audit.validate_saved_x19(mutated, expected)
    assert verdict["accepted"] is False
    assert any("wall_s" in reason for reason in verdict["reasons"])


def test_wrong_stable_hash_is_rejected(canonical: dict, expected: dict) -> None:
    mutated = copy.deepcopy(canonical)
    mutated["stable_sha256"] = "0" * 64
    verdict = audit.validate_saved_x19(mutated, expected)
    assert verdict["accepted"] is False
    assert any("stable_sha256" in reason for reason in verdict["reasons"])


def test_source_path_traversal_is_rejected(canonical: dict, expected: dict) -> None:
    mutated = copy.deepcopy(canonical)
    mutated["x12_recompute"]["source"]["repo_path"] = "../outside.json"
    verdict = audit.validate_saved_x19(mutated, expected)
    assert verdict["accepted"] is False
    assert any("source" in reason for reason in verdict["reasons"])


def test_extract_drift_is_rejected(tmp_path: Path, canonical: dict, expected: dict) -> None:
    for rel in (
        "tools/suboff_accuracy/x19_variant_sensitivity.py",
        "docs/suboff_accuracy/X12_sensitivity.json",
        "docs/suboff_accuracy/X19_x12_raw_extract.json",
    ):
        destination = tmp_path / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((_ROOT / rel).read_bytes())
    extract = tmp_path / "docs/suboff_accuracy/X19_x12_raw_extract.json"
    extract.write_bytes(extract.read_bytes() + b"\n")
    verdict = audit.validate_saved_x19(canonical, expected, root=tmp_path)
    assert verdict["accepted"] is False
    assert any("raw extract SHA-256" in reason for reason in verdict["reasons"])


@pytest.mark.parametrize("mutation", audit._mutation_specs(), ids=lambda item: item["id"])
def test_each_predeclared_mutation_is_strictly_rejected(
    mutation: dict, canonical: dict, expected: dict, report: dict
) -> None:
    mutated = audit.apply_mutation(canonical, mutation)
    verdict = audit.validate_saved_x19(mutated, expected)
    recorded = next(item for item in report["mutations"] if item["id"] == mutation["id"])
    assert recorded["x19_false_accept"] is True
    assert recorded["strict_reject"] is True
    assert verdict["accepted"] is False
    assert verdict["reasons"]


@pytest.mark.parametrize(
    "name,data",
    audit._legal_control_bytes(audit.strict_load(audit.X19_EVIDENCE)),
    ids=lambda value: value if isinstance(value, str) else "control",
)
def test_each_legal_serialization_control_is_accepted(
    name: str, data: bytes, expected: dict
) -> None:
    parsed = audit.strict_load_bytes(data)
    verdict = audit.validate_saved_x19(parsed, expected)
    assert verdict["accepted"] is True, (name, verdict["reasons"])


def test_one_click_check_accepts_saved_audit() -> None:
    assert audit.main(["--check"]) == 0
