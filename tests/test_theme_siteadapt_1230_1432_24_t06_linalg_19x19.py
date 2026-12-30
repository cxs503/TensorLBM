"""Pytest suite for T06: 19x19 D3Q19 MRT matrix pure-torch fallback.

Tests that ``inverse_f64`` and ``rank_f64`` produce results consistent with
LAPACK when LAPACK is explicitly disabled, using the actual D3Q19 MRT matrix
from ``tensorlbm.solver3d``.

Run with::

    pytest tests/test_theme_siteadapt_1230_1432_24_t06_linalg_19x19.py -v

Exit code 0 = all checks passed; 1 = any check failed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tensorlbm.linalg_safe import (
    _inverse_f64_pure_torch,
    _rank_f64_pure_torch,
    inverse_f64,
    rank_f64,
)
from tensorlbm.solver3d import _M_D3Q19_DATA

# ---------------------------------------------------------------------------
# Thresholds (pre-declared, not tuned to results)
# ---------------------------------------------------------------------------
RELATIVE_FROBENIUS_TOL = 1e-12
TWO_SIDED_RESIDUAL_TOL = 1e-12
RANK_EXPECTED = 19


# ---------------------------------------------------------------------------
# LAPACK mocking helpers
# ---------------------------------------------------------------------------


class _LapackUnavailable(Exception):
    """Raised when a LAPACK-backed routine is called under mock."""


def _mock_lapack() -> dict[str, object]:
    """Disable torch.linalg.inv and torch.linalg.matrix_rank."""
    orig = {
        "torch_inv": torch.linalg.inv,
        "torch_rank": torch.linalg.matrix_rank,
    }
    torch.linalg.inv = lambda *a, **k: (_ for _ in ()).throw(_LapackUnavailable("LAPACK unavailable"))
    torch.linalg.matrix_rank = lambda *a, **k: (_ for _ in ()).throw(_LapackUnavailable("LAPACK unavailable"))
    return orig


def _restore_lapack(orig: dict[str, object]) -> None:
    torch.linalg.inv = orig["torch_inv"]
    torch.linalg.matrix_rank = orig["torch_rank"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _relative_frobenius(a: np.ndarray, b: np.ndarray) -> float:
    """Relative Frobenius norm of (a - b) / ||b||_F."""
    diff = a - b
    denom = np.linalg.norm(b, "fro")
    if denom == 0.0:
        return float(np.linalg.norm(diff, "fro"))
    return float(np.linalg.norm(diff, "fro") / denom)


def _two_sided_residual(matrix: np.ndarray, inverse: np.ndarray) -> float:
    """Max of ||A·A^-1 - I||_inf and ||A^-1·A - I||_inf."""
    r1 = float(np.max(np.abs(matrix @ inverse - np.eye(matrix.shape[0]))))
    r2 = float(np.max(np.abs(inverse @ matrix - np.eye(matrix.shape[0]))))
    return max(r1, r2)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def d3q19_matrix() -> np.ndarray:
    """The actual 19x19 D3Q19 MRT matrix from solver3d."""
    return np.asarray(_M_D3Q19_DATA, dtype=np.float64)


@pytest.fixture()
def lapack_reference_inverse(d3q19_matrix: np.ndarray) -> np.ndarray:
    """LAPACK-computed inverse (numpy path) as reference."""
    return np.linalg.inv(d3q19_matrix)


@pytest.fixture()
def lapack_reference_rank() -> int:
    """LAPACK-computed rank (torch path) as reference."""
    return int(torch.linalg.matrix_rank(torch.tensor(_M_D3Q19_DATA, dtype=torch.float64)).item())


@pytest.fixture()
def mock_lapack():
    """Context manager that disables LAPACK entry points."""
    orig = _mock_lapack()
    try:
        yield
    finally:
        _restore_lapack(orig)


# ---------------------------------------------------------------------------
# Tests: inverse_f64 pure-torch fallback
# ---------------------------------------------------------------------------


def test_inverse_f64_pure_torch_rel_frob(d3q19_matrix: np.ndarray, lapack_reference_inverse: np.ndarray, mock_lapack):
    """inverse_f64 under mock LAPACK: relative Frobenius error <= 1e-12."""
    actual = inverse_f64(d3q19_matrix)
    rel_frob = _relative_frobenius(actual, lapack_reference_inverse)
    assert rel_frob <= RELATIVE_FROBENIUS_TOL, (
        f"inverse relative Frobenius error {rel_frob:.3e} > {RELATIVE_FROBENIUS_TOL:.1e}"
    )


def test_inverse_f64_pure_torch_residual(d3q19_matrix: np.ndarray, mock_lapack):
    """inverse_f64 under mock LAPACK: two-sided identity residual <= 1e-12."""
    actual = inverse_f64(d3q19_matrix)
    resid = _two_sided_residual(d3q19_matrix, actual)
    assert resid <= TWO_SIDED_RESIDUAL_TOL, (
        f"inverse two-sided residual {resid:.3e} > {TWO_SIDED_RESIDUAL_TOL:.1e}"
    )


def test_inverse_f64_pure_torch_finite(d3q19_matrix: np.ndarray, mock_lapack):
    """inverse_f64 under mock LAPACK: result must be finite."""
    actual = inverse_f64(d3q19_matrix)
    assert np.all(np.isfinite(actual)), "inverse contains non-finite values under pure-torch fallback"


# ---------------------------------------------------------------------------
# Tests: rank_f64 pure-torch fallback
# ---------------------------------------------------------------------------


def test_rank_f64_pure_torch_expected(d3q19_matrix: np.ndarray, mock_lapack):
    """rank_f64 under mock LAPACK: returns expected rank 19."""
    actual = rank_f64(d3q19_matrix)
    assert actual == RANK_EXPECTED, f"rank expected {RANK_EXPECTED}, got {actual}"


def test_rank_f64_pure_torch_matches_lapack(d3q19_matrix: np.ndarray, lapack_reference_rank: int, mock_lapack):
    """rank_f64 under mock LAPACK: matches LAPACK reference rank."""
    actual = rank_f64(d3q19_matrix)
    assert actual == lapack_reference_rank, (
        f"rank expected {lapack_reference_rank} (LAPACK), got {actual}"
    )


# ---------------------------------------------------------------------------
# Tests: direct pure-torch functions
# ---------------------------------------------------------------------------


def test_direct_inverse_pure_torch_rel_frob(d3q19_matrix: np.ndarray, lapack_reference_inverse: np.ndarray):
    """_inverse_f64_pure_torch direct: relative Frobenius error <= 1e-12."""
    actual = _inverse_f64_pure_torch(d3q19_matrix)
    rel_frob = _relative_frobenius(actual, lapack_reference_inverse)
    assert rel_frob <= RELATIVE_FROBENIUS_TOL, (
        f"direct inverse relative Frobenius error {rel_frob:.3e} > {RELATIVE_FROBENIUS_TOL:.1e}"
    )


def test_direct_inverse_pure_torch_residual(d3q19_matrix: np.ndarray):
    """_inverse_f64_pure_torch direct: two-sided identity residual <= 1e-12."""
    actual = _inverse_f64_pure_torch(d3q19_matrix)
    resid = _two_sided_residual(d3q19_matrix, actual)
    assert resid <= TWO_SIDED_RESIDUAL_TOL, (
        f"direct inverse two-sided residual {resid:.3e} > {TWO_SIDED_RESIDUAL_TOL:.1e}"
    )


def test_direct_rank_pure_torch_expected(d3q19_matrix: np.ndarray):
    """_rank_f64_pure_torch direct: returns expected rank 19."""
    actual = _rank_f64_pure_torch(d3q19_matrix)
    assert actual == RANK_EXPECTED, f"rank expected {RANK_EXPECTED}, got {actual}"


def test_direct_rank_pure_torch_matches_lapack(d3q19_matrix: np.ndarray, lapack_reference_rank: int):
    """_rank_f64_pure_torch direct: matches LAPACK reference rank."""
    actual = _rank_f64_pure_torch(d3q19_matrix)
    assert actual == lapack_reference_rank, (
        f"rank expected {lapack_reference_rank} (LAPACK), got {actual}"
    )


# ---------------------------------------------------------------------------
# Tests: benchmark CLI reproducibility
# ---------------------------------------------------------------------------


def test_benchmark_cli_output():
    """Run the standalone benchmark and verify it exits 0 with passed=true."""
    import subprocess
    result = subprocess.run(
        [sys.executable, "benchmarks/theme_siteadapt_1230_1432_24_t06_linalg_19x19.py"],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert result.returncode == 0, f"benchmark exited {result.returncode}: {result.stderr}"
    report = json.loads(result.stdout)
    assert report["passed"] is True
    assert report["inverse_pure_torch"]["rel_frob_pass"] is True
    assert report["inverse_pure_torch"]["residual_pass"] is True
    assert report["rank_pure_torch"]["rank_matches_expected"] is True
    assert report["rank_pure_torch"]["rank_matches_lapack"] is True
    assert report["direct_inverse_pure_torch"]["rel_frob_pass"] is True
    assert report["direct_inverse_pure_torch"]["residual_pass"] is True
    assert report["direct_rank_pure_torch"]["rank_matches_expected"] is True
    assert report["direct_rank_pure_torch"]["rank_matches_lapack"] is True


def test_benchmark_cli_json_output(tmp_path: Path):
    """Run the benchmark with --output and verify the JSON file."""
    import subprocess
    out_path = tmp_path / "t06_report.json"
    result = subprocess.run(
        [sys.executable, "benchmarks/theme_siteadapt_1230_1432_24_t06_linalg_19x19.py", "--output", str(out_path)],
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert result.returncode == 0, f"benchmark exited {result.returncode}: {result.stderr}"
    assert out_path.exists()
    report = json.loads(out_path.read_text())
    assert report["passed"] is True


# ---------------------------------------------------------------------------
# Tests: edge cases
# ---------------------------------------------------------------------------


def test_inverse_f64_empty_matrix():
    """inverse_f64 on empty matrix raises ValueError."""
    with pytest.raises(ValueError, match="non-empty"):
        inverse_f64(np.array([]).reshape(0, 0))


def test_rank_f64_empty_matrix():
    """rank_f64 on empty matrix returns 0."""
    assert rank_f64(np.array([]).reshape(0, 0)) == 0


def test_inverse_f64_non_square():
    """inverse_f64 on non-square matrix raises ValueError."""
    with pytest.raises(ValueError, match="square"):
        inverse_f64(np.eye(3, 4))


def test_inverse_f64_non_finite():
    """inverse_f64 on matrix with inf/nan raises ValueError."""
    with pytest.raises(ValueError, match="finite"):
        inverse_f64(np.array([[1.0, float("inf")], [0.0, 1.0]]))


def test_rank_f64_non_finite():
    """rank_f64 on matrix with inf/nan raises ValueError."""
    with pytest.raises(ValueError, match="finite"):
        rank_f64(np.array([[1.0, float("nan")], [0.0, 1.0]]))
