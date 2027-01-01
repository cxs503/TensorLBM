"""T13-verify: process exit-code contract of the merged T13 wheel smoke suite.

The merged test (test_theme_siteadapt_0101_1820_79_wheel_smoke.py) asserts
the in-process ``overall`` status only.  The suite docstring additionally
promises a *process* exit-code contract (the CI gate interface):

    clean wheel (all pass/skip)  -> exit 0
    any item fail                -> exit 1
    harness error (exception)    -> exit 2

These tests run the exit-code driver as a real subprocess and check the OS
``returncode`` for all three paths.  Container-CPU runnable (grid 8, 3 steps).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DRIVER = REPO / "tools" / "theme-siteadapt-0101-1952-00_exitcode_driver.py"
SUITE = REPO / "benchmarks" / "theme-siteadapt-0101-1820-79_wheel_smoke.py"


def _run_driver(mode: str, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(DRIVER),
            "--mode",
            mode,
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env={
            **__import__("os").environ,
            "PYTHONPATH": str(REPO / "src"),
        },
    )


def test_driver_and_suite_exist():
    assert DRIVER.is_file(), "exit-code driver missing"
    assert SUITE.is_file(), "merged T13 suite missing"


def test_clean_wheel_exit_zero(tmp_path):
    proc = _run_driver("clean", tmp_path / "clean.json")
    assert proc.returncode == 0, (
        f"clean wheel must exit 0, got {proc.returncode}\n"
        f"stdout={proc.stdout[-400:]}\nstderr={proc.stderr[-400:]}"
    )
    result = json.loads((tmp_path / "clean.json").read_text())
    assert result["overall"] == "pass"
    assert result["n_fail"] == 0


def test_injected_failure_exit_one(tmp_path):
    proc = _run_driver("fail", tmp_path / "fail.json")
    assert proc.returncode == 1, (
        f"injected item failure must exit 1, got {proc.returncode}\n"
        f"stdout={proc.stdout[-400:]}\nstderr={proc.stderr[-400:]}"
    )
    result = json.loads((tmp_path / "fail.json").read_text())
    assert result["overall"] == "fail"
    assert result["n_fail"] == 1
    by_name = {it["name"]: it for it in result["items"]}
    assert by_name["linalg.inverse_f64_residual"]["status"] == "fail"
    assert "injected-by-verify-driver" in by_name["linalg.inverse_f64_residual"]["detail"]


def test_harness_error_exit_two(tmp_path):
    proc = _run_driver("harness", tmp_path / "harness.json")
    assert proc.returncode == 2, (
        f"harness error must exit 2, got {proc.returncode}\n"
        f"stdout={proc.stdout[-400:]}\nstderr={proc.stderr[-400:]}"
    )
    assert "harness error" in proc.stderr
