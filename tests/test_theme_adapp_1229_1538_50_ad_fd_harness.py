"""Contract tests for the five-family AD/FD cross-validation harness."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.theme_adapp_1229_1538_50_ad_fd_harness import (
    AD_CROSS_DTYPE_RTOL,
    CASES,
    FP32_RTOL,
    FP64_RTOL,
    SCHEMA,
    run_harness,
)


@pytest.fixture(scope="module")
def result() -> dict:
    return run_harness()


def test_schema_and_five_family_coverage(result: dict) -> None:
    assert result["schema"] == SCHEMA
    assert [row["case"] for row in result["cases"]] == [case.name for case in CASES]
    assert len(result["cases"]) == 5
    assert result["summary"]["comparisons"] == 10
    for row in result["cases"]:
        assert set(row["targets"]) == {"tau", "state"}


def test_fp64_accuracy_gate(result: dict) -> None:
    assert result["summary"]["all_fp64_pass"]
    assert result["summary"]["fp64_pass"] == 10
    assert result["summary"]["fp64_max_relative_error"] <= FP64_RTOL
    for row in result["cases"]:
        for target in ("tau", "state"):
            assert row["targets"][target]["fp64"]["pass"]


def test_fp32_fd_classification(result: dict) -> None:
    # FP32 central differences have measurable subtraction error.  The test
    # locks the predeclared 1e-2 criterion and requires the harness to report
    # every deviation rather than hiding it behind the FP64 gate.
    assert result["summary"]["all_fp32_pass"]
    assert result["summary"]["fp32_pass"] == 10
    assert result["summary"]["fp32_nonzero_relative_errors"] == 10
    assert result["summary"]["fp32_max_relative_error"] <= FP32_RTOL
    for row in result["cases"]:
        for target in ("tau", "state"):
            item = row["targets"][target]["fp32"]
            assert item["relative_error"] > 0.0
            assert item["pass"] == (item["relative_error"] <= FP32_RTOL)


def test_cross_dtype_ad_gate(result: dict) -> None:
    # Both AD evaluations must start from the same FP64-generated base point,
    # rounded to the evaluated dtype.  This catches accidental dtype-dependent
    # random input generation.
    assert result["summary"]["all_cross_dtype_ad_pass"]
    assert result["summary"]["cross_dtype_ad_pass"] == 10
    assert result["summary"]["cross_dtype_ad_max_relative_error"] <= AD_CROSS_DTYPE_RTOL


def test_cli_reproduces_machine_readable_evidence(tmp_path: Path, result: dict) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "results.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "tools" / "theme_adapp_1229_1538_50_ad_fd_harness.py"),
            "--output",
            str(output),
        ],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "FP64 pass 10" in completed.stdout
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"] == result["summary"]
    assert payload["thresholds"]["fp64_relative_error"] == FP64_RTOL
    assert payload["thresholds"]["fp32_relative_error"] == FP32_RTOL
