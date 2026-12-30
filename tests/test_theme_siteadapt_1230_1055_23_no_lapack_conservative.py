"""Runtime no-LAPACK regression for the conservative mixed-precision GEMM route."""

from __future__ import annotations

import ast
import importlib.util
import inspect
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm import gemm_collision


LATTICES = [("D2Q9", 9, 2), ("D3Q19", 19, 3), ("D3Q27", 27, 3)]
MATRIX_RTOL = 1e-12
OUTPUT_ATOL = 1e-6
CONSERVATION_ATOL = 5e-7


@pytest.fixture(autouse=True)
def clear_conservation_cache():
    gemm_collision._conservation_matrices.cache_clear()
    yield
    gemm_collision._conservation_matrices.cache_clear()


@contextmanager
def without_lapack():
    """Disable both public inverse entry points while keeping real arithmetic."""
    original_torch = torch.linalg.inv
    original_numpy = np.linalg.inv

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK disabled by regression test")

    torch.linalg.inv = unavailable
    np.linalg.inv = unavailable
    try:
        yield
    finally:
        torch.linalg.inv = original_torch
        np.linalg.inv = original_numpy


def _reference_matrix(lattice: str) -> torch.Tensor:
    p, a = gemm_collision._matrices(lattice, "cpu", torch.float64)
    weighted_transpose = a[:, 0, None] * p.T
    return weighted_transpose @ torch.linalg.inv(p @ weighted_transpose)


def _population(lattice_q: int, dimension: int) -> torch.Tensor:
    _, a = gemm_collision._matrices(
        {9: "D2Q9", 19: "D3Q19", 27: "D3Q27"}[lattice_q],
        "cpu",
        torch.float32,
    )
    generator = torch.Generator().manual_seed(1729 + lattice_q)
    shape = (lattice_q,) + (4,) * dimension
    return a[:, 0].reshape((lattice_q,) + (1,) * dimension) * (
        1 + 0.02 * torch.rand(shape, generator=generator)
    )


@pytest.mark.parametrize("lattice,q,d", LATTICES)
def test_no_lapack_matrix_matches_lapack_reference(lattice, q, d):
    reference = _reference_matrix(lattice)
    with without_lapack():
        _, actual = gemm_collision._conservation_matrices(lattice, "cpu", torch.float64)
    relative = float((actual - reference).norm() / reference.norm())
    assert relative <= MATRIX_RTOL


@pytest.mark.parametrize("lattice,q,d", LATTICES)
def test_no_lapack_collision_matches_control_and_preserves_input(lattice, q, d):
    f = _population(q, d)
    original = f.clone()
    control = gemm_collision.collide_bgk_gemm_mixed_conservative(
        f, 0.8, lattice=lattice
    )
    gemm_collision._conservation_matrices.cache_clear()
    with without_lapack():
        actual = gemm_collision.collide_bgk_gemm_mixed_conservative(
            f, 0.8, lattice=lattice
        )
    assert torch.isfinite(actual).all()
    assert float((actual - control).abs().max()) <= OUTPUT_ATOL
    assert torch.equal(f, original)


@pytest.mark.parametrize("lattice,q,d", LATTICES)
def test_no_lapack_route_conserves_mass_and_momentum_for_100_steps(lattice, q, d):
    f = _population(q, d)
    p, _ = gemm_collision._matrices(lattice, "cpu", torch.float32)
    initial = p @ f.reshape(q, -1)
    scale = float(initial.abs().max())
    with without_lapack():
        for _ in range(100):
            before = p @ f.reshape(q, -1)
            f = gemm_collision.collide_bgk_gemm_mixed_conservative(
                f, 0.8, lattice=lattice
            )
            torch.testing.assert_close(
                p @ f.reshape(q, -1), before, rtol=0, atol=CONSERVATION_ATOL
            )
    final = p @ f.reshape(q, -1)
    relative_drift = float((final - initial).abs().max() / scale)
    assert torch.isfinite(f).all()
    assert relative_drift <= CONSERVATION_ATOL


def test_runtime_cache_uses_verified_inverse_helper(monkeypatch):
    calls = []
    original = gemm_collision.inverse_f64

    def recording_inverse(matrix):
        calls.append(matrix.copy())
        return original(matrix)

    monkeypatch.setattr(gemm_collision, "inverse_f64", recording_inverse)
    with without_lapack():
        gemm_collision._conservation_matrices("D2Q9", "cpu", torch.float64)
        gemm_collision._conservation_matrices("D2Q9", "cpu", torch.float32)
    assert len(calls) == 2
    assert all(isinstance(matrix, np.ndarray) for matrix in calls)


def test_conservation_builder_has_no_direct_lapack_inverse_call():
    tree = ast.parse(inspect.getsource(gemm_collision._conservation_matrices))
    calls = {
        ast.unparse(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    assert "torch.linalg.inv" not in calls
    assert "inverse_f64" in calls


def test_unsupported_lattice_still_fails_closed():
    with without_lapack(), pytest.raises(ValueError, match="unsupported lattice"):
        gemm_collision._conservation_matrices("D9Q9", "cpu", torch.float32)


def test_evidence_runner_counts_three_passing_cases():
    path = (
        Path(__file__).resolve().parents[1]
        / "tools"
        / "theme_siteadapt_1230_1055_23_no_lapack_conservative.py"
    )
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1055_evidence", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.run_evidence()
    module.validate(result)
    assert result["summary"] == {"cases": 3, "passed": 3, "failed": 0}
