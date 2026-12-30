"""Regression tests for the strict node-class numeric type contract."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import siteadapt_node_class as subject  # noqa: E402

AUDIT_PATH = TOOLS / "theme-siteadapt-1229-2316-99_node_class_type_audit.py"
SPEC = importlib.util.spec_from_file_location("node_class_type_audit", AUDIT_PATH)
assert SPEC and SPEC.loader
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)

EVIDENCE = ROOT / "docs" / "evidence" / "siteadapt"
BEFORE_PATH = EVIDENCE / "theme-siteadapt-1229-2316-99_node_class_type_before.json"
AFTER_PATH = EVIDENCE / "theme-siteadapt-1229-2316-99_node_class_type_after.json"
MARKDOWN_PATH = EVIDENCE / "theme-siteadapt-1229-2316-99_node_class_type_audit.md"


@pytest.fixture(scope="module")
def before() -> dict:
    return json.loads(BEFORE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def after() -> dict:
    return json.loads(AFTER_PATH.read_text(encoding="utf-8"))


def test_before_evidence_reproduces_real_vulnerability(before: dict) -> None:
    assert before["summary"]["invalid_case_count"] == 25
    assert before["summary"]["classify_false_accept_count"] == 15
    assert before["summary"]["record_false_accept_count"] == 7
    assert before["summary"]["valid_controls_passed"] == 7
    assert before["summary"]["cli_fail_closed_count"] == 6


def test_after_evidence_shows_complete_remediation(after: dict) -> None:
    assert after["summary"]["invalid_case_count"] == 25
    assert after["summary"]["classify_false_accept_count"] == 0
    assert after["summary"]["record_false_accept_count"] == 0
    assert after["summary"]["valid_controls_passed"] == 7
    assert after["summary"]["cli_fail_closed_count"] == 6


def test_subject_identity_binds_before_and_after(before: dict, after: dict) -> None:
    assert before["subject"]["file"] == "tools/siteadapt_node_class.py"
    assert after["subject"]["file"] == "tools/siteadapt_node_class.py"
    assert before["subject"]["commit"] != after["subject"]["commit"]
    assert before["subject"]["sha256"] != after["subject"]["sha256"]
    assert len(before["subject"]["commit"]) == 40
    assert len(after["subject"]["commit"]) == 40


@pytest.mark.parametrize("case", AUDIT.INVALID_CASES, ids=lambda case: case["id"])
def test_classify_node_rejects_predeclared_invalid_types(case: dict) -> None:
    expected = {"TypeError": TypeError, "ValueError": ValueError}[case["expected_error"]]
    with pytest.raises(expected):
        subject.classify_node(
            case["value"] if case["kind"] == "mem_total" else 525_000_000,
            threshold_kb=case["value"] if case["kind"] == "threshold" else 560_000_000,
        )


@pytest.mark.parametrize(
    "case",
    [case for case in AUDIT.INVALID_CASES if case["kind"] == "threshold"],
    ids=lambda case: case["id"],
)
def test_node_class_record_rejects_invalid_threshold_types(case: dict) -> None:
    expected = {"TypeError": TypeError, "ValueError": ValueError}[case["expected_error"]]
    with pytest.raises(expected):
        subject.node_class_record(
            meminfo_text=AUDIT.VALID_MEMINFO,
            threshold_kb=case["value"],
            include_affinity=False,
        )


@pytest.mark.parametrize("case", AUDIT.VALID_CASES, ids=lambda case: case["id"])
def test_valid_integer_controls_are_unchanged(case: dict) -> None:
    assert subject.classify_node(case["mem_total"], threshold_kb=case["threshold"]) == case["expected"]


@pytest.mark.parametrize("token", AUDIT.CLI_INVALID_THRESHOLDS)
def test_cli_invalid_thresholds_fail_closed(token: str, tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo.txt"
    meminfo.write_text(AUDIT.VALID_MEMINFO, encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOLS / "siteadapt_node_class.py"),
            "--meminfo-file",
            str(meminfo),
            "--json",
            "--threshold-kb",
            token,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert completed.returncode != 0
    assert completed.stdout == ""


def test_valid_custom_threshold_record_is_unchanged() -> None:
    record = subject.node_class_record(
        meminfo_text="MemTotal: 592000000 kB\n",
        threshold_kb=600_000_000,
        include_affinity=False,
    )
    assert record["node_class"] == "fast"
    assert record["threshold_kb"] == 600_000_000


def test_check_mode_accepts_evidence_and_writes_markdown(tmp_path: Path) -> None:
    markdown = tmp_path / "audit.md"
    completed = subprocess.run(
        [
            sys.executable,
            str(AUDIT_PATH),
            "--check",
            "--before",
            str(BEFORE_PATH),
            "--after",
            str(AFTER_PATH),
            "--markdown",
            str(markdown),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["ok"] is True
    assert result["before_false_accepts"] == 15
    assert result["after_false_accepts"] == 0
    assert "15 | 0" in markdown.read_text(encoding="utf-8")


def test_committed_markdown_matches_check_output(before: dict, after: dict, tmp_path: Path) -> None:
    metrics = AUDIT.validate_evidence(before, after)
    generated = tmp_path / "audit.md"
    AUDIT.write_markdown(generated, before, after, metrics)
    assert generated.read_bytes() == MARKDOWN_PATH.read_bytes()


def test_validate_evidence_rejects_summary_drift(before: dict, after: dict) -> None:
    broken = copy.deepcopy(after)
    broken["summary"]["classify_false_accept_count"] = 1
    with pytest.raises(ValueError, match="summary drift"):
        AUDIT.validate_evidence(before, broken)


def test_validate_evidence_rejects_after_false_accept(before: dict, after: dict) -> None:
    broken = copy.deepcopy(after)
    broken["invalid_cases"][0]["classify"] = {
        "accepted": True,
        "value_repr": "'fast'",
        "error_type": None,
        "error": None,
    }
    broken["summary"] = AUDIT._recompute_summary(broken)
    with pytest.raises(ValueError, match="was accepted"):
        AUDIT.validate_evidence(before, broken)


def test_validate_evidence_rejects_wrong_error_type(before: dict, after: dict) -> None:
    broken = copy.deepcopy(after)
    broken["invalid_cases"][0]["classify"]["error_type"] = "ValueError"
    with pytest.raises(ValueError, match="error type"):
        AUDIT.validate_evidence(before, broken)


def test_validate_evidence_rejects_valid_control_regression(before: dict, after: dict) -> None:
    broken = copy.deepcopy(after)
    broken["valid_controls"][0]["outcome"] = {
        "accepted": False,
        "value_repr": "",
        "error_type": "ValueError",
        "error": "regressed",
    }
    broken["summary"] = AUDIT._recompute_summary(broken)
    with pytest.raises(ValueError, match="valid control was rejected"):
        AUDIT.validate_evidence(before, broken)


def test_validate_evidence_rejects_unchanged_subject(before: dict, after: dict) -> None:
    broken = copy.deepcopy(after)
    broken["subject"]["sha256"] = before["subject"]["sha256"]
    with pytest.raises(ValueError, match="hashes must differ"):
        AUDIT.validate_evidence(before, broken)


def test_validate_evidence_rejects_case_metadata_tamper(before: dict, after: dict) -> None:
    broken = copy.deepcopy(after)
    broken["invalid_cases"][0]["value_repr"] = "False"
    with pytest.raises(ValueError, match="metadata mismatch"):
        AUDIT.validate_evidence(before, broken)


def test_validate_evidence_rejects_valid_control_metadata_tamper(before: dict, after: dict) -> None:
    broken = copy.deepcopy(after)
    broken["valid_controls"][0]["mem_total"] = 1
    with pytest.raises(ValueError, match="metadata mismatch"):
        AUDIT.validate_evidence(before, broken)


def test_validate_evidence_rejects_cli_token_tamper(before: dict, after: dict) -> None:
    broken = copy.deepcopy(after)
    broken["cli_invalid_thresholds"][0]["threshold_token"] = "0.0"
    with pytest.raises(ValueError, match="CLI case order"):
        AUDIT.validate_evidence(before, broken)


def test_validate_evidence_rejects_malformed_summary_with_value_error(before: dict, after: dict) -> None:
    broken = copy.deepcopy(after)
    broken["invalid_cases"][0].pop("classify")
    with pytest.raises(ValueError, match="summary malformed"):
        AUDIT.validate_evidence(before, broken)
