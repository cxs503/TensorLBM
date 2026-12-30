"""Regression tests for escaped-descendant cleanup in the benchmark deadline."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-siteadapt-1230-0431-43_escape_cleanup.py"
SPEC = importlib.util.spec_from_file_location("benchmark_escape_cleanup", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


@pytest.fixture(scope="module")
def report() -> dict:
    return TOOL.run_probe()


def test_report_validator_accepts_reproduced_evidence(report: dict) -> None:
    TOOL.validate_report(report)
    assert report["summary"] == {"checks_passed": 11, "checks_total": 11, "passed": True}


def test_baseline_reproduces_three_escaped_descendants(report: dict) -> None:
    assert report["baseline"]["summary"] == {"escaped_descendants": 3, "total": 3}


@pytest.mark.parametrize("name", TOOL.VARIANT_NAMES)
def test_each_escape_variant_is_bounded_and_reaped(report: dict, name: str) -> None:
    row = next(item for item in report["variants"] if item["variant"] == name)
    assert row["elapsed_s"] < TOOL.MAX_ELAPSED_S
    assert row["returncode"] == 124
    assert row["timed_out"] is True
    assert "wall timeout" in row["error"]
    assert row["descendant_alive_after_return"] is False
    assert row["subreaper_restored"] is True


def test_normal_completion_is_unchanged(report: dict) -> None:
    normal = report["normal"]
    assert normal["returncode"] == 0
    assert normal["timed_out"] is False
    assert normal["stdout"] == "normal-ok"
    assert normal["stderr"] == ""
    assert normal["subreaper_restored"] is True


def test_normal_exit_also_reaps_escaped_descendant(report: dict) -> None:
    assert report["normal_exit_baseline"]["summary"] == {
        "escaped_descendants": 1,
        "total": 1,
    }
    row = report["normal_exit"]
    assert row["returncode"] == 0
    assert row["timed_out"] is False
    assert row["descendant_alive_after_return"] is False
    assert row["subreaper_restored"] is True


def test_valid_micro_numerics_are_unchanged(report: dict) -> None:
    valid = report["valid"]
    assert valid["returncode_without"] == 0
    assert valid["returncode_with"] == 0
    assert valid["stable_sres_equal"] is True
    assert valid["fx_equal"] is True
    assert valid["all_finite_with"] is True
    assert valid["max_wall_s"] == 10.0


def test_no_new_children_remain(report: dict) -> None:
    assert report["cleanup"]["remaining_new_children"] == []


def _mutate(report: dict, mutation) -> dict:
    changed = copy.deepcopy(report)
    mutation(changed)
    return changed


MUTATIONS = [
    lambda r: r["variants"][0].__setitem__("descendant_alive_after_return", True),
    lambda r: r["variants"][0].__setitem__("returncode", 0),
    lambda r: r["variants"][0].__setitem__("timed_out", False),
    lambda r: r["variants"][0].__setitem__("elapsed_s", TOOL.MAX_ELAPSED_S + 1.0),
    lambda r: r["sources"].__setitem__("harness_sha256", "0" * 64),
    lambda r: r["sources"].__setitem__("baseline_sha256", "0" * 64),
    lambda r: r["checks"].__setitem__("all_descendants_reaped", False),
    lambda r: r["summary"].__setitem__("passed", False),
    lambda r: r["cleanup"].__setitem__("remaining_new_children", [123]),
    lambda r: r["baseline"]["summary"].__setitem__("escaped_descendants", 0),
    lambda r: r["valid"].__setitem__("fx_equal", False),
    lambda r: r["design"].__setitem__("timeout_s", 1.0),
    lambda r: r["normal_exit"].__setitem__("descendant_alive_after_return", True),
    lambda r: r["normal_exit_baseline"]["summary"].__setitem__("escaped_descendants", 0),
    lambda r: r["sources"].__setitem__("normal_exit_baseline_sha256", "0" * 64),
]


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_report_validator_rejects_predeclared_mutations(report: dict, mutation) -> None:
    with pytest.raises(ValueError):
        TOOL.validate_report(_mutate(report, mutation))


def test_cli_check_accepts_evidence(report: dict, tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check", str(path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["check"] == "PASS"


def test_cli_check_rejects_tampered_evidence(report: dict, tmp_path: Path) -> None:
    changed = _mutate(report, MUTATIONS[0])
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check", str(path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode != 0
    assert "checks do not match raw evidence" in completed.stderr
