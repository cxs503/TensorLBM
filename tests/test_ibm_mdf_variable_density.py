"""Frozen-density Guo half-force constraint: independent weighted Gram oracle.

Only the IBM transfer operator is exercised, not a coupled LBM flow. Marker
forces are integrated lattice impulses, with dx = dt = 1.
"""

from itertools import product
from math import sqrt

import pytest
import torch

from tensorlbm.ibm_force_transfer import build_stencil, direct_forcing_mdf

DTYPE = torch.float64


def _phi(distance, kernel):
    r = abs(distance)
    if kernel == "hat":
        return max(0.0, 1.0 - r)
    if r <= 1.0:
        return (3.0 - 2.0 * r + sqrt(1.0 + 4.0 * r * (1.0 - r))) / 8.0
    if r <= 2.0:
        return (5.0 - 2.0 * r - sqrt(1.0 - 4.0 * (r - 1.0) * (r - 2.0))) / 8.0
    return 0.0


def _dense_reference(shape, points, kernel):
    """Enumerate all grid nodes in array order, independently of sparse stencil."""
    rows = []
    for point in points.tolist():
        row = []
        for node in product(*(range(n) for n in shape)):
            weight = 1.0
            for i, (j, length) in enumerate(zip(node, shape)):
                r = j - point[-1 - i]
                r -= length * round(r / length)
                weight *= _phi(r, kernel)
            row.append(weight)
        rows.append(row)
    return torch.tensor(rows, dtype=DTYPE)


def manufactured_case(dimension, kernel, contrast):
    shape = (9, 13) if dimension == 2 else (7, 9, 13)
    positions = [[4.25, 4.35], [6.05, 4.15], [7.85, 4.55]]
    if dimension == 3:
        positions = [p + [3.1 + 0.15 * i] for i, p in enumerate(positions)]
    points = torch.tensor(positions, dtype=DTYPE)
    grid = torch.meshgrid(*(torch.arange(n, dtype=DTYPE) for n in shape), indexing="ij")
    x = grid[-1]
    rho = torch.where(x >= 6, torch.full_like(x, float(contrast)), torch.ones_like(x))
    u = torch.stack([0.003 * torch.sin(0.2 * x + i) for i in range(dimension)])
    exact = torch.tensor(
        [[0.012 * (i + 1) * (-1) ** (i + j) / (j + 1) for j in range(dimension)] for i in range(3)],
        dtype=DTYPE,
    )
    J = _dense_reference(shape, points, kernel)
    A = (J / rho.flatten()) @ J.T
    base = J @ u.reshape(dimension, -1).T
    target = base + 0.5 * A @ exact
    ref = torch.linalg.solve(A, 2 * (target - base))
    stencil = build_stencil(points, shape, kernel)
    f, grid_force, reaction, torque = direct_forcing_mdf(
        stencil, u, target, rho, n_mdf=2000, tol=1e-13
    )
    actual = J @ (u + 0.5 * grid_force / rho).reshape(dimension, -1).T
    pseudo = base + 0.5 * (J @ grid_force.reshape(dimension, -1).T) / (J @ rho.flatten()).unsqueeze(
        1
    )
    scale = torch.linalg.vector_norm(target - base)
    force_error = torch.linalg.vector_norm(f - ref) / torch.linalg.vector_norm(ref)
    return {
        "dimension": dimension,
        "kernel": kernel,
        "contrast": contrast,
        "relative_slip": float(torch.linalg.vector_norm(actual - target) / scale),
        "relative_marker_density_slip": float(torch.linalg.vector_norm(pseudo - target) / scale),
        "relative_force_error": float(force_error),
        "force_balance": float((grid_force.reshape(dimension, -1).sum(1) + reaction).abs().max()),
        "reference_error": float((ref - exact).abs().max()),
        "cond": float(torch.linalg.cond(A)),
    }


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("kernel", ["hat", "4pt"])
@pytest.mark.parametrize("contrast", [1, 4, 25])
def test_mdf_weighted_round_trip(dimension, kernel, contrast):
    result = manufactured_case(dimension, kernel, contrast)
    assert result["reference_error"] < 1e-13
    assert result["force_balance"] < 1e-13
    assert result["relative_slip"] < 1e-8, result
    assert result["relative_force_error"] < 1e-8, result


@pytest.mark.parametrize("invalid", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_density_rejected(invalid):
    shape = (9, 13)
    stencil = build_stencil(torch.tensor([[4.25, 4.35]], dtype=DTYPE), shape, "4pt")
    rho = torch.ones(shape, dtype=DTYPE)
    rho[4, 4] = invalid
    with pytest.raises(ValueError, match="density"):
        direct_forcing_mdf(
            stencil,
            torch.zeros((2, *shape), dtype=DTYPE),
            torch.ones((1, 2), dtype=DTYPE) * 0.01,
            rho,
        )


def test_hat_marker_straddles_density_jump():
    # Two equally weighted nodes, densities 1 and 4: A=(1+1/4)/4.
    shape = (9, 13)
    points = torch.tensor([[5.5, 4.0]], dtype=DTYPE)
    rho = torch.ones(shape, dtype=DTYPE)
    rho[:, 6:] = 4.0
    u = torch.zeros((2, *shape), dtype=DTYPE)
    stencil = build_stencil(points, shape, "hat")
    reference = torch.tensor([[0.02, -0.01]], dtype=DTYPE)
    target = 0.5 * (1.0 + 1.0 / 4.0) / 4.0 * reference
    force, field, reaction, _ = direct_forcing_mdf(stencil, u, target, rho, n_mdf=2000, tol=1e-13)
    actual = 0.25 * (field[:, 4, 5] + field[:, 4, 6] / 4.0)
    torch.testing.assert_close(force, reference, rtol=1e-8, atol=1e-12)
    torch.testing.assert_close(actual, target[0], rtol=1e-8, atol=1e-12)
    torch.testing.assert_close(field.sum(dim=(1, 2)), -reaction, atol=1e-13, rtol=0.0)


def test_unit_density_implicit_and_explicit_paths_agree():
    shape = (9, 13)
    points = torch.tensor([[4.25, 4.35], [7.85, 4.55]], dtype=DTYPE)
    stencil = build_stencil(points, shape, "4pt")
    u = torch.zeros((2, *shape), dtype=DTYPE)
    target = torch.tensor([[0.01, -0.02], [-0.01, 0.01]], dtype=DTYPE)
    a = direct_forcing_mdf(stencil, u, target, n_mdf=10)
    b = direct_forcing_mdf(stencil, u, target, torch.ones(shape, dtype=DTYPE), n_mdf=10)
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right, atol=1e-13, rtol=1e-13)
