"""Regression tests for the pure-torch LAPACK fallbacks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.linalg_safe import inverse_f64, rank_f64
from tensorlbm.solver3d import _M_D3Q19_DATA


def _relative_frobenius(actual: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


def _disable_lapack(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "inv", unavailable)
    monkeypatch.setattr(np.linalg, "inv", unavailable)


def test_inverse_f64_pure_torch_matches_lapack_on_d3q19(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
    reference = inverse_f64(matrix)

    _disable_lapack(monkeypatch)
    fallback = inverse_f64(matrix)

    relative_error = _relative_frobenius(fallback, reference)
    max_residual = float(np.abs(matrix @ fallback - np.eye(19)).max())
    assert relative_error <= 1e-12
    assert max_residual < 1e-10


@pytest.mark.parametrize("seed", range(8))
def test_inverse_f64_pure_torch_matches_lapack_on_well_conditioned_matrices(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(19, 19)) + 19.0 * np.eye(19)
    reference = inverse_f64(matrix)

    _disable_lapack(monkeypatch)
    fallback = inverse_f64(matrix)

    assert _relative_frobenius(fallback, reference) <= 1e-12


def test_inverse_f64_falls_back_from_untrustworthy_lapack_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
    reference = inverse_f64(matrix)

    monkeypatch.setattr(
        torch.linalg,
        "inv",
        lambda value, **kwargs: torch.zeros_like(value, dtype=torch.float64),
    )
    monkeypatch.setattr(np.linalg, "inv", lambda value, **kwargs: np.zeros_like(value))

    fallback = inverse_f64(matrix)

    assert _relative_frobenius(fallback, reference) <= 1e-12


@pytest.mark.parametrize("expected_rank", [19, 18, 10, 1, 0])
def test_rank_f64_pure_torch_matches_lapack(
    monkeypatch: pytest.MonkeyPatch, expected_rank: int
) -> None:
    rng = np.random.default_rng(1000 + expected_rank)
    matrix = np.zeros((19, 19), dtype=np.float64)
    if expected_rank:
        matrix[:expected_rank] = rng.normal(size=(expected_rank, 19))

    reference = rank_f64(matrix)
    assert reference == expected_rank

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "matrix_rank", unavailable)
    assert rank_f64(matrix) == reference


def test_rank_f64_honors_explicit_tolerance_without_lapack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = np.diag([1.0, 1e-14, 0.0])

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "matrix_rank", unavailable)
    assert rank_f64(matrix, tol=1e-12) == 1


def test_inverse_f64_pure_torch_rejects_singular_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_lapack(monkeypatch)
    with pytest.raises(RuntimeError):
        inverse_f64(np.ones((4, 4), dtype=np.float64))


def test_solver3d_imports_without_lapack() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(repository_root / "src"), environment.get("PYTHONPATH", "")])
    )
    code = """
import numpy as np
import torch

def unavailable(*args, **kwargs):
    raise RuntimeError("LAPACK unavailable")

torch.linalg.inv = unavailable
torch.linalg.matrix_rank = unavailable
np.linalg.inv = unavailable

import tensorlbm.solver3d as solver3d

assert len(solver3d._M_D3Q19_DATA) == 19
assert len(solver3d._M_D3Q19_INV_DATA) == 19
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repository_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
