"""Contract tests for malformed singular-value backend outputs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm import theme_siteadapt_1230_0753_29_rank as rank_module
from tensorlbm.theme_siteadapt_1230_0753_29_rank import (
    _valid_singular_values,
    rank_f64_robust,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_siteadapt_1230_1837_62_svd_output_contract.py"


def _reference_rank(matrix: np.ndarray) -> int:
    scale = float(np.max(np.abs(matrix)))
    work = matrix / scale if scale else matrix
    return int(np.linalg.matrix_rank(work))


@pytest.mark.parametrize(
    ("values", "shape"),
    [
        (torch.tensor([1.0, 0.25, 0.0], dtype=torch.float64), (3, 3)),
        (torch.tensor([1.0], dtype=torch.float64), (1, 3)),
        (torch.tensor([0.0, 0.0], dtype=torch.float64), (2, 2)),
    ],
)
def test_valid_singular_values_accepts_float64_descending_contract(
    values: torch.Tensor, shape: tuple[int, int]
) -> None:
    assert _valid_singular_values(values, shape) is True


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 0.0],
        torch.tensor([1.0, 0.0], dtype=torch.float32),
        torch.tensor([1.0, 0.0], dtype=torch.float16),
        torch.tensor([1, 0], dtype=torch.int64),
        torch.tensor([[1.0, 0.0]], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([1.0, float("nan")], dtype=torch.float64),
        torch.tensor([1.0, float("inf")], dtype=torch.float64),
        torch.tensor([1.0, -0.1], dtype=torch.float64),
        torch.tensor([0.0, 1.0], dtype=torch.float64),
    ],
)
def test_valid_singular_values_rejects_malformed_contract(
    values: object,
) -> None:
    assert _valid_singular_values(values, (2, 2)) is False


def test_float32_backend_false_accept_is_replaced_by_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eps = np.finfo(np.float64).eps
    matrix = np.diag([1.0, 4.0 * eps * (1.0 + 1e-8)])
    original = torch.linalg.svdvals
    fallback_calls = 0
    original_fallback = rank_module._singular_values_f64_pure_torch

    def downcast(values: torch.Tensor) -> torch.Tensor:
        return original(values).to(torch.float32)

    def fallback(matrix: np.ndarray) -> torch.Tensor:
        nonlocal fallback_calls
        fallback_calls += 1
        return original_fallback(matrix)

    monkeypatch.setattr(torch.linalg, "svdvals", downcast)
    monkeypatch.setattr(rank_module, "_singular_values_f64_pure_torch", fallback)
    assert _reference_rank(matrix) == 2
    assert rank_f64_robust(matrix) == 2
    assert fallback_calls == 1


def test_unsorted_backend_false_accept_is_replaced_by_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = np.diag([1.0, 1e-16, 0.0])
    original = torch.linalg.svdvals
    fallback_calls = 0
    original_fallback = rank_module._singular_values_f64_pure_torch

    def unsorted(values: torch.Tensor) -> torch.Tensor:
        return original(values).flip(0)

    def fallback(matrix: np.ndarray) -> torch.Tensor:
        nonlocal fallback_calls
        fallback_calls += 1
        return original_fallback(matrix)

    monkeypatch.setattr(torch.linalg, "svdvals", unsorted)
    monkeypatch.setattr(rank_module, "_singular_values_f64_pure_torch", fallback)
    assert _reference_rank(matrix) == 1
    assert rank_f64_robust(matrix) == 1
    assert fallback_calls == 1


@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([1.0, 1e-10, 0.0]),
        np.diag([1.0, 1e-16, 0.0]),
        np.zeros((3, 3), dtype=np.float64),
        np.array(
            [[1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0, 1.0]]
        ),
    ],
)
def test_valid_float64_backend_keeps_fast_path(
    monkeypatch: pytest.MonkeyPatch, matrix: np.ndarray
) -> None:
    original = torch.linalg.svdvals
    svd_calls = 0
    fallback_calls = 0
    original_fallback = rank_module._singular_values_f64_pure_torch

    def observed(values: torch.Tensor) -> torch.Tensor:
        nonlocal svd_calls
        svd_calls += 1
        return original(values)

    def fallback(matrix: np.ndarray) -> torch.Tensor:
        nonlocal fallback_calls
        fallback_calls += 1
        return original_fallback(matrix)

    monkeypatch.setattr(torch.linalg, "svdvals", observed)
    monkeypatch.setattr(rank_module, "_singular_values_f64_pure_torch", fallback)
    assert rank_f64_robust(matrix) == _reference_rank(matrix)
    assert svd_calls == 1
    assert fallback_calls == 0


def test_invalid_fallback_output_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: object, **kwargs: object) -> torch.Tensor:
        raise RuntimeError("LAPACK unavailable")

    def invalid_fallback(*args: object, **kwargs: object) -> torch.Tensor:
        return torch.tensor([1.0, 0.0], dtype=torch.float32)

    monkeypatch.setattr(torch.linalg, "svdvals", unavailable)
    monkeypatch.setattr(rank_module, "_singular_values_f64_pure_torch", invalid_fallback)
    with pytest.raises(RuntimeError, match="fallback returned invalid"):
        rank_f64_robust(np.eye(2))


def test_explicit_tolerance_is_preserved_after_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = np.diag([1.0, 1e-14, 0.0])
    original = torch.linalg.svdvals
    monkeypatch.setattr(
        torch.linalg, "svdvals", lambda values: original(values).to(torch.float32)
    )
    assert rank_f64_robust(matrix, tol=1e-12) == 1
    assert rank_f64_robust(matrix, tol=1e-16) == 2


def test_production_d3q19_rank_is_unchanged() -> None:
    from tensorlbm.solver3d import _M_D3Q19_DATA

    assert rank_f64_robust(np.asarray(_M_D3Q19_DATA, dtype=np.float64)) == 19


def test_cli_writes_complete_report_and_exits_zero(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"] == {
        "disposition": "PASS",
        "failed": 0,
        "false_accepts": 0,
        "malformed_cases": 2,
        "passed": 6,
        "total": 6,
    }
    assert [case["fallback_calls"] for case in report["cases"][:2]] == [1, 1]
    assert [case["fallback_calls"] for case in report["cases"][2:]] == [0, 0, 0, 0]
