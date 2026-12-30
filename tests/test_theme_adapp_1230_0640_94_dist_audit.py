"""Regression tests for the distributed failure/dump evidence audit."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tensorlbm.theme_adapp_1230_0640_94_dist_audit import render_report, strict_gate

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "docs" / "theme_adapp_1230_0640_94" / "evidence.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "name",
    [
        "legal_zero_no_dump",
        "legal_zero_dump",
        "legal_one_no_dump",
        "legal_one_dump",
    ],
)
def test_legal_controls_are_accepted(evidence: dict, name: str) -> None:
    accepted, reasons = strict_gate(evidence["controls"][name])
    assert accepted, reasons


@pytest.mark.parametrize(
    "name",
    [
        "missing_sres",
        "nonzero_returncode",
        "timeout",
        "error_key_present",
        "dead_nonempty",
        "worker_count_mismatch",
        "worker_nonfinite_state",
        "worker_short_tuple",
        "artifact_missing",
        "artifact_stale_mtime",
        "artifact_hash_mismatch",
        "bad_source_commit",
    ],
)
def test_invalid_variants_are_rejected(evidence: dict, name: str) -> None:
    accepted, reasons = strict_gate(evidence["invalid_variants"][name])
    assert not accepted
    assert reasons


@pytest.mark.parametrize(
    "name",
    [
        "stale_dump_survives_failure",
        "partial_dump_without_sres",
        "nonfinite_state_returns_zero",
        "rendezvous_timeout_without_sres",
    ],
)
def test_runtime_findings_are_rejected(evidence: dict, name: str) -> None:
    accepted, reasons = strict_gate(evidence["findings"][name])
    assert not accepted
    assert reasons


@pytest.mark.parametrize(
    "name",
    [
        "stale_dump_survives_failure",
        "partial_dump_without_sres",
        "nonfinite_state_returns_zero",
        "rendezvous_timeout_without_sres",
    ],
)
def test_each_runtime_finding_has_a_naive_false_accept(evidence: dict, name: str) -> None:
    assert evidence["finding_results"][name]["baseline_false_accepts"]


def test_strict_gate_rejects_nan(evidence: dict) -> None:
    observation = copy.deepcopy(evidence["controls"]["legal_zero_dump"])
    observation["sres"]["t_total"] = float("nan")
    accepted, reasons = strict_gate(observation)
    assert not accepted
    assert "nonfinite_sres_value" in reasons


def test_strict_gate_rejects_infinity(evidence: dict) -> None:
    observation = copy.deepcopy(evidence["controls"]["legal_zero_dump"])
    observation["sres"]["t_total"] = float("inf")
    accepted, reasons = strict_gate(observation)
    assert not accepted
    assert "nonfinite_sres_value" in reasons


def test_subject_hashes_are_bound(evidence: dict) -> None:
    assert set(evidence["subject_sha256"]) == {"suboff_fast_cpu.py", "suboff_fast_dist.py"}
    assert all(len(value) == 64 for value in evidence["subject_sha256"].values())
    assert len(evidence["audited_commit"]) == 40


def test_legal_dump_hashes_are_fresh_and_bound(evidence: dict) -> None:
    observation = evidence["controls"]["legal_zero_dump"]
    assert observation["requested_artifacts"] == ["final", "w"]
    for artifact in observation["artifacts"]:
        assert artifact["exists"] is True
        assert artifact["fresh"] is True
        assert artifact["sha256"] == artifact["expected_sha256"]
        assert artifact["size_bytes"] > 0


def test_report_contains_predeclared_counts(evidence: dict) -> None:
    report = render_report(evidence)
    assert "4/4" in report
    assert "12/12" in report
    assert "not applicable" in report
    assert "request changes" in report
