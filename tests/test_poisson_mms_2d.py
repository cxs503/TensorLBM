"""Tests for the LBM-POISSON-MMS-2D benchmark (benchmarks/LBM-POISSON-MMS-2D).

Covers the manufactured-solution discretization (truncation residual), the
linear solver (discrete residual, boundary data, determinism, input
validation), the second-order convergence ladder, and the committed
artefact bundle (no hand-copy: results.json/verdict.json must agree with a
fresh recomputation and with solver.py's sha256).

Note: ``solver.solve`` returns interior points only (n x n); the Dirichlet
data lives in ``solver._boundary`` on the full (n+2) x (n+2) grid.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

CASE = Path(__file__).resolve().parents[1] / "benchmarks" / "LBM-POISSON-MMS-2D"
SOLVER = CASE / "solver.py"

#: PR #3658 (mission m33768) anchor: sha256 of the verified solver source.
SOLVER_SHA256 = "e7fd8c942bac0a8fa41fc80767de85f6a823d40b97dcd161f8ba89052a1fbf51"

#: Truncation bound for the five-point Laplacian of the manufactured
#: solution: max|discrete residual| ~ (pi^4/6) h^2 (derived from
#: 2(1-cos(pi h))/h^2 vs 2 pi^2).  Predeclared from the analysis, not tuned.
TRUNC_N32 = 0.02
TRUNC_N64 = 0.005


def _load_solver():
    spec = importlib.util.spec_from_file_location("_poisson_mms_solver", SOLVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def solver():
    return _load_solver()


def _full_grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    xi = np.linspace(0.0, 1.0, n + 2)
    return np.meshgrid(xi, xi, indexing="ij")


def _discrete_laplacian(solver, n: int) -> np.ndarray:
    """Five-point -laplacian of the exact manufactured solution minus f, interior."""
    h = 1.0 / (n + 1)
    x, y = _full_grid(n)
    u = solver.analytic(x, y)
    f = solver.rhs(x, y)
    interior = (
        4.0 * u[1:-1, 1:-1] - u[:-2, 1:-1] - u[2:, 1:-1] - u[1:-1, :-2] - u[1:-1, 2:]
    ) / h**2
    return interior - f[1:-1, 1:-1]


def test_manufactured_solution_truncation_residual(solver):
    res32 = _discrete_laplacian(solver, 32)
    res64 = _discrete_laplacian(solver, 64)
    assert float(np.max(np.abs(res32))) <= TRUNC_N32
    assert float(np.max(np.abs(res64))) <= TRUNC_N64
    # second-order truncation: refining 32->64 shrinks the residual ~4x
    assert float(np.max(np.abs(res64))) < 0.3 * float(np.max(np.abs(res32)))


def test_solver_discrete_residual(solver):
    n = 32
    h = 1.0 / (n + 1)
    x, y = _full_grid(n)
    _, _, u_int = solver.solve(n)
    full = np.zeros((n + 2, n + 2))
    full[1:-1, 1:-1] = u_int
    b = solver._boundary(x, y)
    full[0, :] = b[0, :]
    full[-1, :] = b[-1, :]
    full[:, 0] = b[:, 0]
    full[:, -1] = b[:, -1]
    inv_h2 = 1.0 / h**2
    # full carries the Dirichlet data, so the stencil on full already
    # includes the boundary contributions: residual = stencil(full) - f.
    interior = 4.0 * inv_h2 * full[1:-1, 1:-1] - inv_h2 * (
        full[:-2, 1:-1] + full[2:, 1:-1] + full[1:-1, :-2] + full[1:-1, 2:]
    )
    residual = interior - solver.rhs(x, y)[1:-1, 1:-1]
    assert float(np.max(np.abs(residual))) <= 1e-9


def test_boundary_data(solver):
    n = 16
    x, y = _full_grid(n)
    b = solver._boundary(x, y)
    assert b.shape == (n + 2, n + 2)
    assert float(np.max(np.abs(b[0, :]))) == 0.0  # left x=0
    assert float(np.max(np.abs(b[:, 0]))) == 0.0  # bottom y=0
    assert np.allclose(b[-1, :], 0.1 * x[-1, :] * y[-1, :])  # right x=1
    assert np.allclose(b[:, -1], 0.1 * x[:, -1] * y[:, -1])  # top y=1


def test_convergence_second_order(solver):
    errors = []
    for n in (32, 64, 128, 256):
        x, y, u = solver.solve(n)
        exact = solver.analytic(x, y)
        errors.append(float(np.sqrt(np.mean((u - exact) ** 2)) / np.sqrt(np.mean(exact**2))))
    order_32_64 = float(np.log(errors[0] / errors[1]) / np.log(2.0))
    order_64_128 = float(np.log(errors[1] / errors[2]) / np.log(2.0))
    order_128_256 = float(np.log(errors[2] / errors[3]) / np.log(2.0))
    assert order_32_64 >= 1.9
    assert order_64_128 >= 1.9
    assert order_128_256 >= 1.9


def test_error_threshold_n64(solver):
    x, y, u = solver.solve(64)
    exact = solver.analytic(x, y)
    error = float(np.sqrt(np.mean((u - exact) ** 2)) / np.sqrt(np.mean(exact**2)))
    assert error <= 1e-3


def test_determinism(solver):
    x1, y1, u1 = solver.solve(32)
    x2, y2, u2 = solver.solve(32)
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2)
    assert np.array_equal(u1, u2)


def test_invalid_n_raises(solver):
    with pytest.raises(ValueError):
        solver.solve(0)


def test_solver_source_matches_pr3658_anchor():
    assert hashlib.sha256(SOLVER.read_bytes()).hexdigest() == SOLVER_SHA256


def test_results_json_reproducible():
    results = json.loads((CASE / "results.json").read_text())
    solver = _load_solver()
    for n, expected in zip(results["grid_sizes"], results["relative_l2_errors"]):
        x, y, u = solver.solve(n)
        exact = solver.analytic(x, y)
        error = float(np.sqrt(np.mean((u - exact) ** 2)) / np.sqrt(np.mean(exact**2)))
        assert abs(error - expected) <= 1e-12 * max(1.0, abs(expected))
    assert results["source_sha256"] == hashlib.sha256(SOLVER.read_bytes()).hexdigest()


def test_verdict_json_consistent():
    results = json.loads((CASE / "results.json").read_text())
    verdict = json.loads((CASE / "verdict.json").read_text())
    gates = verdict["gates"]
    assert gates["G1_error_n64"]["value"] == results["relative_l2_errors"][1]
    assert gates["G2_order_32_64"]["value"] == results["observed_orders"][0]
    assert gates["G3_order_64_128"]["value"] == results["observed_orders"][1]
    assert gates["G4_order_128_256"]["value"] == results["observed_orders"][2]
    assert all(g["pass"] for g in gates.values())
    assert verdict["verdict"] == "PASS"


def test_artefacts_shipped():
    png = CASE / "convergence.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png.stat().st_size > 5_000
    fields = np.load(CASE / "fields.npz")
    for n in (32, 64, 128, 256):
        for key in (f"x_{n}", f"y_{n}", f"u_{n}"):
            assert key in fields
            assert fields[key].shape == (n, n)
