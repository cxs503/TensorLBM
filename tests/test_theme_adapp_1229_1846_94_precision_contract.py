"""Contract tests for the differentiable GEMM precision selector."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "theme-adapp-1229-1846-94_precision_contract.py"
BASELINE = ROOT / "docs" / "theme-adapp-1229-1846-94" / "baseline.json"

_SPEC = importlib.util.spec_from_file_location("precision_contract_example", EXAMPLE)
assert _SPEC is not None and _SPEC.loader is not None
CONTRACT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(CONTRACT)


@pytest.fixture(scope="module")
def legal_rows():
    return CONTRACT.probe_legal_cases()


def test_committed_baseline_reproduces_silent_acceptance() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert baseline["summary"]["invalid_total"] == 6
    assert baseline["summary"]["invalid_rejected"] == 0
    assert all(row["accepted"] for row in baseline["invalid_cases"])
    assert baseline["summary"]["all_passed"] is False


@pytest.mark.parametrize(("collision", "mode"), CONTRACT.INVALID_CASES)
def test_non_bgk_rejects_ignored_precision(collision: str, mode: str) -> None:
    f0 = CONTRACT.initial_field()
    with pytest.raises(ValueError, match="backward_precision must be 'float64'"):
        differentiable_step_gemm(
            f0, CONTRACT.TAU, collision=collision, backward_precision=mode
        )


@pytest.mark.parametrize("mode", ["magic", None, 7])
def test_bgk_rejects_unknown_precision(mode) -> None:
    f0 = CONTRACT.initial_field()
    with pytest.raises(ValueError, match="backward_precision must be"):
        differentiable_step_gemm(
            f0, CONTRACT.TAU, collision="bgk", backward_precision=mode
        )


@pytest.mark.parametrize("mode", ["float32", "bfloat16"])
def test_mixed_precision_requires_float64_populations(mode: str) -> None:
    f0 = CONTRACT.initial_field().to(torch.float32)
    with pytest.raises(ValueError, match="requires float64 populations"):
        differentiable_step_gemm(
            f0, CONTRACT.TAU, collision="bgk", backward_precision=mode
        )


@pytest.mark.parametrize(("collision", "mode"), CONTRACT.LEGAL_CASES)
def test_legal_precision_paths_match_finite_difference(
    legal_rows, collision: str, mode: str
) -> None:
    row = next(
        row
        for row in legal_rows
        if row["collision"] == collision and row["backward_precision"] == mode
    )
    assert row["finite_forward"]
    assert row["finite_gradient"]
    assert row["gradient_relative_error"] <= CONTRACT.GRADIENT_RTOL


def test_cli_writes_machine_readable_pass_record(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    markdown = tmp_path / "RESULT.md"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["summary"]["all_passed"] is True
    assert result["summary"]["invalid_rejected"] == 6
    assert result["summary"]["legal_passed"] == 4
    assert result["summary"]["max_gradient_relative_error"] <= CONTRACT.GRADIENT_RTOL
    assert "Invalid requests rejected: 6/6" in markdown.read_text(encoding="utf-8")
