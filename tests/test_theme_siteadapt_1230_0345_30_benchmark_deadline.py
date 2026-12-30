"""Regression tests for the single-node SUBOFF benchmark deadline."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0345-30_benchmark_deadline.py"
SPEC = importlib.util.spec_from_file_location("benchmark_deadline_probe", PROBE_PATH)
assert SPEC is not None and SPEC.loader is not None
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


@pytest.fixture(scope="module")
def report() -> dict:
    return PROBE.run_probe()


def test_legacy_unbounded_pattern_is_reproduced(report: dict) -> None:
    assert report["legacy"]["status"] == "still_running_after_1s"
    assert report["legacy"]["returncode"] is None


def test_direct_hang_is_bounded_and_partial_output_survives(report: dict) -> None:
    row = report["direct"]
    record = row["record"]
    assert row["elapsed_s"] < PROBE.MAX_ELAPSED_S
    assert record["returncode"] == 124
    assert record["timed_out"] is True
    assert record["error"] == "wall timeout after 0.100 s"
    assert "started" in record["stdout_tail"]


def test_process_tree_hang_is_bounded_and_child_is_reaped(report: dict) -> None:
    row = report["tree"]
    assert row["elapsed_s"] < PROBE.MAX_ELAPSED_S
    assert row["record"]["returncode"] == 124
    assert row["record"]["timed_out"] is True
    assert row["child_alive"] is False


@pytest.mark.parametrize("value", PROBE.INVALID_VALUES)
def test_invalid_deadline_is_rejected_by_parser(value: str) -> None:
    module = PROBE._load_harness()
    with pytest.raises(SystemExit) as exc:
        module.build_parser().parse_args(["--max-wall", value])
    assert exc.value.code == 2


def test_invalid_deadline_is_rejected_before_solver_command(tmp_path: Path) -> None:
    module = PROBE._load_harness()

    def forbidden(*args, **kwargs):
        raise AssertionError("solver command must not be built")

    module.solver_command = forbidden
    with pytest.raises(ValueError, match="max-wall"):
        module.run_repeat(PROBE._args(max_wall_s=0.0), 0, tmp_path, ROOT)


def test_main_records_timeout_as_failure(report: dict) -> None:
    row = report["main_timeout"]
    assert row["returncode"] == 1
    assert row["complete"] is True
    assert row["summary"]["n_ok"] == 0
    assert row["summary"]["n_repeats"] == 1
    assert row["repeat"]["timed_out"] is True
    assert row["repeat"]["returncode"] == 124


def test_valid_micro_run_is_numerically_unchanged(report: dict) -> None:
    row = report["valid"]
    assert row["returncode_without"] == 0
    assert row["returncode_with"] == 0
    assert row["stable_sres_equal"] is True
    assert row["fx_equal"] is True
    assert row["fx_rows"] == 2
    assert row["max_wall_s"] == 10.0
    assert row["all_finite_with"] is True


def test_report_validator_accepts_reproduced_evidence(report: dict) -> None:
    PROBE.validate_report(report)
    assert report["summary"] == {"checks_passed": 10, "checks_total": 10, "passed": True}


def test_report_validator_rejects_tampered_check(report: dict) -> None:
    changed = copy.deepcopy(report)
    changed["checks"]["direct_timeout_record"] = False
    with pytest.raises(ValueError, match="checks"):
        PROBE.validate_report(changed)


def test_report_validator_rejects_raw_mutation_with_unchanged_checks(report: dict) -> None:
    changed = copy.deepcopy(report)
    changed["direct"]["record"]["timed_out"] = False
    with pytest.raises(ValueError, match="raw evidence"):
        PROBE.validate_report(changed)


def test_report_validator_rejects_tampered_source(report: dict) -> None:
    changed = copy.deepcopy(report)
    changed["sources"]["harness_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source hash"):
        PROBE.validate_report(changed)


def test_report_validator_rejects_live_child(report: dict) -> None:
    changed = copy.deepcopy(report)
    changed["tree"]["child_alive"] = True
    with pytest.raises(ValueError, match="raw evidence"):
        PROBE.validate_report(changed)


def test_cli_check_accepts_evidence(report: dict, tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--check", str(path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["check"] == "PASS"


def test_cli_check_rejects_tampered_evidence(report: dict, tmp_path: Path) -> None:
    changed = copy.deepcopy(report)
    changed["valid"]["fx_equal"] = False
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--check", str(path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode != 0
    assert "checks do not match raw evidence" in completed.stderr
