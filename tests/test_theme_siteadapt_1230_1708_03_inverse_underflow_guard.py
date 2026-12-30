"""Regression tests for the inverse-equilibration underflow guard."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm import linalg_safe
from tensorlbm.solver3d import _M_D3Q19_DATA
from tools import theme_siteadapt_1230_1708_03_inverse_underflow_guard as guard

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme_siteadapt_1230_1708_03_inverse_underflow_guard.py"


def _disable_lapack(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "inv", unavailable)
    monkeypatch.setattr(np.linalg, "inv", unavailable)


@pytest.mark.parametrize("index", range(12))
def test_underflow_cases_fail_closed(
    monkeypatch: pytest.MonkeyPatch, index: int
) -> None:
    audit = guard._load_module(guard.AUDIT_TOOL, "underflow_test_reference")
    matrix = audit._new_case(index)
    _disable_lapack(monkeypatch)

    with pytest.raises(RuntimeError):
        linalg_safe.inverse_f64(matrix)
    assert np.isinf(linalg_safe._residual(matrix, np.zeros_like(matrix)))


def test_original_103_extreme_scale_cases_remain_accepted() -> None:
    report = guard.evaluate()
    summary = report["summary"]
    assert summary["new_cases"] == 12
    assert summary["new_finite_returns"] == 0
    assert summary["new_false_accepts"] == 0
    assert summary["new_runtime_error_rejections"] == 12
    assert summary["original_counterexamples_accepted"] == 3
    assert summary["original_family_accepted"] == 100
    assert summary["original_max_relative_frobenius_error"] <= 1e-12
    assert summary["original_max_equilibrated_two_sided_residual"] < 1e-10
    assert summary["guarded"] is True


def test_d3q19_fallback_matches_normal_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
    reference = linalg_safe.inverse_f64(matrix)
    _disable_lapack(monkeypatch)
    fallback = linalg_safe.inverse_f64(matrix)
    relative = float(np.linalg.norm(fallback - reference) / np.linalg.norm(reference))
    assert relative <= 1e-12


def test_report_validator_accepts_guarded_report() -> None:
    report = guard.evaluate()
    guard.validate_report(report)


def test_report_validator_rejects_tampered_summary() -> None:
    report = copy.deepcopy(guard.evaluate())
    report["summary"]["guarded"] = False
    with pytest.raises(ValueError, match="guarded"):
        guard.validate_report(report)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_check_accepts_current_source() -> None:
    completed = _run_cli("--check")
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["guarded"] is True


def test_cli_check_rejects_vulnerable_source(tmp_path: Path) -> None:
    source = (ROOT / "src" / "tensorlbm" / "linalg_safe.py").read_text(
        encoding="utf-8"
    )
    residual_guard = '''    if np.any((matrix != 0.0) & (balanced == 0.0)):\n        return float("inf")\n'''
    inverse_guard = '''    if np.any((matrix != 0.0) & (balanced == 0.0)):\n        raise RuntimeError("equilibration underflow lost nonzero matrix entries")\n'''
    assert source.count(residual_guard) == 1
    assert source.count(inverse_guard) == 1
    vulnerable = source.replace(residual_guard, "").replace(inverse_guard, "")
    path = tmp_path / "vulnerable_linalg_safe.py"
    path.write_text(vulnerable, encoding="utf-8")

    completed = _run_cli("--source", str(path), "--check")
    assert completed.returncode == 2, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["new_finite_returns"] == 12
    assert summary["new_false_accepts"] == 12
    assert summary["guarded"] is False
