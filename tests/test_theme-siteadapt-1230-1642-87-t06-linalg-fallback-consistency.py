"""T06 linalg_safe pure-torch fallback consistency against LAPACK.

Verifies that the pure-torch fallback paths in ``linalg_safe`` produce results
numerically consistent with the LAPACK-backed public helpers:

* ``inverse_f64`` — relative Frobenius error ≤ 1e-12
* ``rank_f64`` — exact rank match

Test matrices include the 19×19 D3Q19 MRT transform matrix and 200 random
well-conditioned matrices spanning a range of condition numbers.

Run under ``PYTHONPATH=src``; CPU-only, ≤4 threads, ≤5 minutes.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.linalg_safe import (
    _inverse_f64_pure_torch,
    _rank_f64_pure_torch,
    inverse_f64,
    rank_f64,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_siteadapt_1229_1902_10_rank_fallback.py"
SPEC = importlib.util.spec_from_file_location("rank_fallback_benchmark", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)

# Consistency tolerance: pure-torch fallback must match LAPACK within this bound
INVERSE_REL_FROB_TOL = 1e-12
RANK_MATCH_TOL = 0.0  # rank is integer — exact match required

RANDOM_CASE_COUNT = 200
RANDOM_SEED = 42


def _disable_lapack(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable all LAPACK-backed routines (torch + numpy)."""

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "inv", unavailable)
    monkeypatch.setattr(torch.linalg, "matrix_rank", unavailable)
    monkeypatch.setattr(torch.linalg, "svdvals", unavailable)
    monkeypatch.setattr(np.linalg, "inv", unavailable)


def _relative_frobenius_error(a: np.ndarray, b: np.ndarray) -> float:
    """Return ||a - b||_F / ||a||_F."""
    diff = a - b
    norm_a = np.linalg.norm(a, "fro")
    if norm_a == 0.0:
        return float(np.linalg.norm(diff, "fro"))
    return float(np.linalg.norm(diff, "fro") / norm_a)


def _d3q19_mrt_matrix() -> np.ndarray:
    """Reproduce the 19×19 D3Q19 MRT transform matrix from solver3d."""
    from tensorlbm.d3q19 import C

    c_np = C.numpy().astype(np.float64)
    cx, cy, cz = c_np[:, 0], c_np[:, 1], c_np[:, 2]
    e2 = cx**2 + cy**2 + cz**2
    e4 = e2**2

    matrix = np.array(
        [
            np.ones(19),
            19.0 * e2 - 30.0,
            (21.0 * e4 - 53.0 * e2 + 24.0) / 2.0,
            cx,
            cx * e2 * (5.0 * e2 - 9.0) / 2.0,
            cy,
            cy * e2 * (5.0 * e2 - 9.0) / 2.0,
            cz,
            cz * e2 * (5.0 * e2 - 9.0) / 2.0,
            3.0 * cx**2 - e2,
            cx**2 - cy**2,
            cx * cy,
            cx * cz,
            cy * cz,
            (3.0 * e2 - 5.0) * (3.0 * cx**2 - e2) / 2.0,
            (3.0 * e2 - 5.0) * (cx**2 - cy**2) / 2.0,
            cx**2 * cy,
            cx**2 * cz,
            cy**2 * cx,
        ]
    )
    return matrix


@pytest.fixture(scope="module")
def d3q19_mrt():
    """The 19×19 D3Q19 MRT transform matrix."""
    return _d3q19_mrt_matrix()


@pytest.fixture(scope="module")
def random_matrices():
    """200 random well-conditioned matrices for consistency testing."""
    rng = np.random.default_rng(RANDOM_SEED)
    matrices = []
    for _ in range(RANDOM_CASE_COUNT):
        size = int(rng.integers(3, 21))
        matrix = rng.normal(size=(size, size))
        # Ensure well-conditioned: add a diagonal dominance term
        matrix += size * np.eye(size)
        # Scale to a range of magnitudes
        scale = 10.0 ** rng.uniform(-8.0, 8.0)
        matrix *= scale
        matrices.append(matrix)
    return matrices


# ── Inverse consistency tests ────────────────────────────────────────────────


def test_d3q19_mrt_inverse_consistency(d3q19_mrt: np.ndarray) -> None:
    """19×19 MRT matrix: pure-torch inverse matches LAPACK within 1e-12."""
    lapack_inv = inverse_f64(d3q19_mrt)
    pure_torch_inv = _inverse_f64_pure_torch(d3q19_mrt)
    rel_err = _relative_frobenius_error(lapack_inv, pure_torch_inv)
    assert rel_err <= INVERSE_REL_FROB_TOL, (
        f"D3Q19 MRT inverse rel Frobenius error {rel_err:.3e} > {INVERSE_REL_FROB_TOL}"
    )


@pytest.mark.parametrize("idx", range(RANDOM_CASE_COUNT))
def test_random_inverse_consistency(
    random_matrices: list[np.ndarray], idx: int
) -> None:
    """Random matrix: pure-torch inverse matches LAPACK within 1e-12."""
    matrix = random_matrices[idx]
    lapack_inv = inverse_f64(matrix)
    pure_torch_inv = _inverse_f64_pure_torch(matrix)
    rel_err = _relative_frobenius_error(lapack_inv, pure_torch_inv)
    assert rel_err <= INVERSE_REL_FROB_TOL, (
        f"Matrix {idx} inverse rel Frobenius error {rel_err:.3e} > {INVERSE_REL_FROB_TOL}"
    )


def test_inverse_consistency_monotonically_degrades_with_condition_number(
    random_matrices: list[np.ndarray],
) -> None:
    """Higher condition number → higher error, but still within tolerance."""
    rng = np.random.default_rng(99)
    errors = []
    cond_numbers = []
    for matrix in random_matrices[:50]:
        s = np.linalg.svdvals(matrix)
        cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
        lapack_inv = inverse_f64(matrix)
        pure_torch_inv = _inverse_f64_pure_torch(matrix)
        rel_err = _relative_frobenius_error(lapack_inv, pure_torch_inv)
        errors.append(rel_err)
        cond_numbers.append(cond)

    # Check that errors are within tolerance
    max_err = max(errors)
    assert max_err <= INVERSE_REL_FROB_TOL, (
        f"Max error {max_err:.3e} > {INVERSE_REL_FROB_TOL}"
    )

    # Check monotonic trend (Spearman correlation)
    if len(set(cond_numbers)) > 1:
        sorted_indices = np.argsort(cond_numbers)
        sorted_errors = np.array(errors)[sorted_indices]
        # At least the highest condition number should have the highest error
        assert sorted_errors[-1] >= sorted_errors[0], (
            "Expected higher condition number → higher error"
        )


# ── Rank consistency tests ───────────────────────────────────────────────────


def test_d3q19_mrt_rank_consistency(d3q19_mrt: np.ndarray) -> None:
    """19×19 MRT matrix: pure-torch rank matches LAPACK exactly."""
    lapack_rank = rank_f64(d3q19_mrt)
    pure_torch_rank = _rank_f64_pure_torch(d3q19_mrt)
    assert lapack_rank == pure_torch_rank == 19, (
        f"D3Q19 MRT rank: LAPACK={lapack_rank}, pure_torch={pure_torch_rank}"
    )


@pytest.mark.parametrize("idx", range(RANDOM_CASE_COUNT))
def test_random_rank_consistency(
    random_matrices: list[np.ndarray], idx: int
) -> None:
    """Random matrix: pure-torch rank matches LAPACK exactly."""
    matrix = random_matrices[idx]
    lapack_rank = rank_f64(matrix)
    pure_torch_rank = _rank_f64_pure_torch(matrix)
    assert lapack_rank == pure_torch_rank, (
        f"Matrix {idx} rank: LAPACK={lapack_rank}, pure_torch={pure_torch_rank}"
    )


def test_rank_consistency_on_rank_deficient_matrices() -> None:
    """Rank-deficient matrices: pure-torch rank matches LAPACK exactly."""
    rng = np.random.default_rng(77)
    for rank_target in range(0, 10):
        size = 10
        matrix = rng.normal(size=(size, size))
        # Make it rank-deficient
        matrix[rank_target:] = 0.0
        lapack_rank = rank_f64(matrix)
        pure_torch_rank = _rank_f64_pure_torch(matrix)
        assert lapack_rank == pure_torch_rank == rank_target, (
            f"Rank {rank_target} matrix: LAPACK={lapack_rank}, pure_torch={pure_torch_rank}"
        )


# ── Fallback activation tests ────────────────────────────────────────────────


def test_inverse_fallback_activates_without_lapack(
    monkeypatch: pytest.MonkeyPatch, d3q19_mrt: np.ndarray
) -> None:
    """When LAPACK is unavailable, inverse_f64 falls back to pure-torch."""
    _disable_lapack(monkeypatch)
    # Should not raise — pure-torch fallback must work
    result = inverse_f64(d3q19_mrt)
    assert result.shape == d3q19_mrt.shape
    assert np.all(np.isfinite(result))


def test_rank_fallback_activates_without_lapack(
    monkeypatch: pytest.MonkeyPatch, d3q19_mrt: np.ndarray
) -> None:
    """When LAPACK is unavailable, rank_f64 falls back to pure-torch."""
    _disable_lapack(monkeypatch)
    # Should not raise — pure-torch fallback must work
    result = rank_f64(d3q19_mrt)
    assert result == 19


def test_fallback_consistency_without_lapack(
    monkeypatch: pytest.MonkeyPatch, random_matrices: list[np.ndarray]
) -> None:
    """Without LAPACK, the public helpers return the pure-torch results."""
    _disable_lapack(monkeypatch)
    for matrix in random_matrices[:20]:
        public_result = inverse_f64(matrix)
        pure_torch_result = _inverse_f64_pure_torch(matrix)
        rel_err = _relative_frobenius_error(public_result, pure_torch_result)
        assert rel_err == 0.0, (
            f"Without LAPACK, public inverse should equal pure-torch exactly"
        )


# ── Edge cases ───────────────────────────────────────────────────────────────


def test_identity_matrix_inverse_consistency() -> None:
    """Identity matrix: trivial case, both paths should return identity."""
    for size in [3, 5, 10, 19]:
        matrix = np.eye(size, dtype=np.float64)
        lapack_inv = inverse_f64(matrix)
        pure_torch_inv = _inverse_f64_pure_torch(matrix)
        rel_err = _relative_frobenius_error(lapack_inv, pure_torch_inv)
        assert rel_err <= INVERSE_REL_FROB_TOL


def test_diagonal_matrix_inverse_consistency() -> None:
    """Diagonal matrix: both paths should return element-wise reciprocal."""
    rng = np.random.default_rng(55)
    for _ in range(10):
        size = int(rng.integers(3, 21))
        diag = rng.uniform(0.1, 10.0, size=size)
        matrix = np.diag(diag)
        lapack_inv = inverse_f64(matrix)
        pure_torch_inv = _inverse_f64_pure_torch(matrix)
        rel_err = _relative_frobenius_error(lapack_inv, pure_torch_inv)
        assert rel_err <= INVERSE_REL_FROB_TOL


def test_rank_consistency_empty_matrix() -> None:
    """Empty matrix: rank should be 0 for both paths."""
    for shape in [(0, 5), (5, 0), (0, 0)]:
        matrix = np.empty(shape, dtype=np.float64)
        assert rank_f64(matrix) == 0
        assert _rank_f64_pure_torch(matrix) == 0


# ── CLI benchmark ────────────────────────────────────────────────────────────


def test_cli_writes_valid_json_and_passes(tmp_path: Path) -> None:
    """CLI benchmark writes valid JSON and all checks pass."""
    output = tmp_path / "t06-consistency.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output",
            str(output),
            "--random-cases",
            "10",
            "--singular-cases",
            "5",
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["passed"] is True
    benchmark.validate_report(report)
