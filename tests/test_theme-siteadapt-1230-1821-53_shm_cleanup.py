from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-siteadapt-1230-1821-53_shm_cleanup_probe.py"
SPEC = importlib.util.spec_from_file_location("shm_cleanup_probe", PROBE_PATH)
assert SPEC and SPEC.loader
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


@pytest.fixture(scope="module")
def report(tmp_path_factory) -> dict:
    output = tmp_path_factory.mktemp("shm_cleanup") / "evidence.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    completed = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--out", str(output), "--check"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-1000:] + completed.stderr[-1000:]
    result = json.loads(output.read_text(encoding="utf-8"))
    PROBE.validate_report(result)
    return result


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4])
def test_every_allocation_failure_point_is_clean(report: dict, fail_at: int) -> None:
    case = report["cases"][fail_at - 1]
    assert case["fail_at"] == fail_at
    assert case["created_count"] == fail_at - 1
    assert case["expected_created_count"] == fail_at - 1
    assert case["leaked_names"] == []
    assert case["passed"] is True


def test_injected_exception_identity_is_preserved(report: dict) -> None:
    assert all(case["exception_identity"] is True for case in report["cases"])
    assert all(case["error_type"] == "InjectedAllocationFailure" for case in report["cases"])


def test_allocation_failures_start_no_workers(report: dict) -> None:
    assert all(case["workers_started"] == [] for case in report["cases"])


def test_legal_arm_keeps_numerical_contract(report: dict) -> None:
    assert report["legal"] == PROBE.expected_legal()
    assert report["legal"]["finite"] is True
    assert report["legal"]["fallback_calls"] == 80


def test_legal_arm_keeps_schema(report: dict) -> None:
    assert set(report["legal"]) == set(PROBE.expected_legal())
    assert set(report["legal"]["workers"][0]) == {
        "rank",
        "threads",
        "nzl",
        "z0",
        "finite",
        "native_calls",
        "fallback_calls",
    }


def test_validate_report_accepts_real_probe(report: dict) -> None:
    PROBE.validate_report(report)


@pytest.mark.parametrize(
    "mutation",
    ["leak", "count", "identity", "workers", "legal_drift", "all_pass", "missing_case"],
)
def test_validate_report_rejects_semantic_mutations(report: dict, mutation: str) -> None:
    broken = copy.deepcopy(report)
    if mutation == "leak":
        broken["cases"][1]["leaked_names"] = ["leaked-segment"]
    elif mutation == "count":
        broken["cases"][1]["created_count"] += 1
    elif mutation == "identity":
        broken["cases"][1]["exception_identity"] = False
    elif mutation == "workers":
        broken["cases"][1]["workers_started"] = [123]
    elif mutation == "legal_drift":
        broken["legal"]["fallback_calls"] = 79
    elif mutation == "all_pass":
        broken["all_pass"] = False
    else:
        broken["cases"].pop()
    with pytest.raises(ValueError):
        PROBE.validate_report(broken)


def test_cli_check_writes_same_deterministic_evidence(tmp_path: Path, report: dict) -> None:
    output = tmp_path / "evidence.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    completed = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--out", str(output), "--check"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-1000:] + completed.stderr[-1000:]
    assert json.loads(output.read_text(encoding="utf-8")) == report
