"""Regression tests for T14 retest executor descendant cleanup."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools/theme-siteadapt-1229-1820-70_retest_gate.py"
AUDIT_PATH = ROOT / "tools/theme-siteadapt-1230-0942-96_escape_cleanup.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOL = _load("t14_retest_escape_current", TOOL_PATH)
AUDIT = _load("t14_retest_escape_audit", AUDIT_PATH)


@pytest.fixture(scope="module")
def report() -> dict:
    return AUDIT.run_audit()


def test_report_validator_accepts_reproduced_evidence(report: dict) -> None:
    AUDIT.validate_report(report)
    assert report["summary"] == {"checks_passed": 10, "checks_total": 10, "passed": True}


def test_baseline_reproduces_four_escaped_descendants(report: dict) -> None:
    assert report["baseline_escaped"] == report["n_variants"] == 4
    assert all(row["baseline"]["descendant_alive_after_return"] for row in report["variants"])


@pytest.mark.parametrize("name", AUDIT.VARIANT_NAMES)
def test_each_current_variant_is_bounded_and_reaped(report: dict, name: str) -> None:
    row = next(item for item in report["variants"] if item["variant"] == name)
    assert row["current"]["descendant_alive_after_return"] is False
    assert row["current"]["elapsed_s"] < AUDIT.MAX_ELAPSED_S
    assert row["current"]["subreaper_restored"] is True


@pytest.mark.parametrize("name", ["detached_hold", "doublefork_hold", "detached_close"])
def test_timeout_variants_preserve_timeout_contract(report: dict, name: str) -> None:
    row = next(item for item in report["variants"] if item["variant"] == name)
    assert row["current"]["returncode"] == 124
    assert row["current"]["timed_out"] is True


def test_normal_exit_variant_preserves_success_contract(report: dict) -> None:
    row = next(item for item in report["variants"] if item["variant"] == "normal_exit")
    assert row["current"]["returncode"] == 0
    assert row["current"]["timed_out"] is False


def test_positive_control_is_unchanged(report: dict) -> None:
    assert report["positive_control"] == {
        "returncode": 0,
        "stdout": "retest-ok",
        "receipt_passed": True,
    }


def test_unrelated_preexisting_child_is_not_killed(report: dict) -> None:
    assert report["protected_child_control"] == {
        "returncode": 0,
        "protected_child_alive": True,
        "receipt_passed": True,
    }


def test_four_historical_metrics_files_remain_valid(report: dict) -> None:
    assert len(report["historical_metrics"]) == 4
    assert all(row["passed"] for row in report["historical_metrics"])


def test_run_command_receipt_records_complete_cleanup(tmp_path: Path) -> None:
    receipt, rc = TOOL.run_command(
        [sys.executable, "-c", "print('ok')"], tmp_path / "run", timeout=1.0
    )
    assert rc == 0
    assert receipt["descendant_cleanup"] == {
        "subreaper_enabled": True,
        "remaining_new_children": [],
    }
    assert TOOL.validate_receipt(receipt, tmp_path / "run")["passed"]


def test_run_command_timeout_returns_124_and_records_cleanup(tmp_path: Path) -> None:
    receipt, rc = TOOL.run_command(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        tmp_path / "run",
        timeout=0.05,
    )
    assert rc == 124
    assert receipt["timed_out"] is True
    assert receipt["descendant_cleanup"]["remaining_new_children"] == []


@pytest.mark.parametrize("timeout", [0, -1.0, float("nan"), float("inf")])
def test_invalid_timeout_is_rejected_before_launch(timeout: float, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        TOOL.run_command([sys.executable, "-c", "print('bad')"], tmp_path / "run", timeout=timeout)
    assert not (tmp_path / "run" / "receipt.json").exists()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["descendant_cleanup"].__setitem__("subreaper_enabled", "yes"),
        lambda r: r["descendant_cleanup"].__setitem__("remaining_new_children", None),
        lambda r: r["descendant_cleanup"].__setitem__("remaining_new_children", [123]),
        lambda r: r["descendant_cleanup"].__setitem__("remaining_new_children", [True]),
    ],
)
def test_receipt_validator_rejects_cleanup_tampering(mutation, tmp_path: Path) -> None:
    receipt, rc = TOOL.run_command(
        [sys.executable, "-c", "print('ok')"], tmp_path / "run", timeout=1.0
    )
    assert rc == 0
    mutation(receipt)
    checked = TOOL.validate_receipt(receipt, tmp_path / "run")
    assert checked["passed"] is False
    assert any(f["severity"] == "ERROR" for f in checked["findings"])


MUTATIONS = [
    lambda r: r["variants"][0]["current"].__setitem__("descendant_alive_after_return", True),
    lambda r: r["variants"][0]["current"].__setitem__("returncode", 0),
    lambda r: r["variants"][0]["current"].__setitem__("timed_out", False),
    lambda r: r["variants"][0]["current"].__setitem__("elapsed_s", AUDIT.MAX_ELAPSED_S + 1.0),
    lambda r: r["sources"].__setitem__("current_tool_sha256", "0" * 64),
    lambda r: r["sources"].__setitem__("baseline_tool_sha256", "0" * 64),
    lambda r: r["checks"].__setitem__("all_current_descendants_reaped", False),
    lambda r: r["summary"].__setitem__("passed", False),
    lambda r: r.__setitem__("current_escaped", 1),
    lambda r: r["protected_child_control"].__setitem__("protected_child_alive", False),
    lambda r: r["historical_metrics"][0].__setitem__("passed", False),
    lambda r: r["design"].__setitem__("variants", ["detached_hold"]),
    lambda r: r.__setitem__("design", []),
    lambda r: r.__setitem__("sources", []),
    lambda r: r["variants"].__setitem__(0, []),
]


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_report_validator_rejects_predeclared_mutations(report: dict, mutation) -> None:
    changed = copy.deepcopy(report)
    mutation(changed)
    with pytest.raises(ValueError):
        AUDIT.validate_report(changed)


def test_cli_check_accepts_fresh_evidence(report: dict, tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(AUDIT_PATH), "--check", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["check"] == "PASS"


def test_cli_check_accepts_archived_source_commit_ancestor() -> None:
    path = ROOT / "docs/theme-siteadapt-1230-0942-96/results.json"
    proc = subprocess.run(
        [sys.executable, str(AUDIT_PATH), "--check", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["check"] == "PASS"


def test_cli_check_rejects_tampered_evidence(report: dict, tmp_path: Path) -> None:
    changed = copy.deepcopy(report)
    changed["variants"][0]["current"]["descendant_alive_after_return"] = True
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(AUDIT_PATH), "--check", str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["check"] == "FAIL"
