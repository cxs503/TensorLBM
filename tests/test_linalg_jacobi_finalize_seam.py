"""Seam regressions for the finalized Jacobi tangent overflow guard."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from tensorlbm.linalg_safe import (
    _jacobi_rotation_tangent,
    _singular_values_f64_pure_torch,
    inverse_f64,
    rank_f64,
)


def _float64_bits(value: float) -> bytes:
    return struct.pack(">d", value)


@pytest.mark.parametrize("tau", [1e200, -1e200])
def test_huge_finite_tau_has_finite_nonzero_tangent(tau: float) -> None:
    tangent = _jacobi_rotation_tangent(tau)
    assert math.isfinite(tangent)
    assert tangent != 0.0
    assert math.copysign(1.0, tangent) == math.copysign(1.0, tau)


@pytest.mark.parametrize("tau", [0.5, -2.0, 1e3])
def test_ordinary_tau_is_bitwise_identical_to_historical_expression(tau: float) -> None:
    historical = math.copysign(1.0, tau) / (
        abs(tau) + math.sqrt(1.0 + tau * tau)
    )
    assert _float64_bits(_jacobi_rotation_tangent(tau)) == _float64_bits(historical)


def test_singular_matrix_is_still_rejected_by_inverse() -> None:
    matrix = np.array([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(RuntimeError, match="two-sided identity residual"):
        inverse_f64(matrix)


@pytest.mark.parametrize("helper", [inverse_f64, rank_f64], ids=["inverse", "rank"])
def test_complex_matrix_is_still_rejected(helper) -> None:
    with pytest.raises(ValueError, match="real"):
        helper(np.array([[1.0j]]))


def test_guarded_singular_values_match_numpy_for_large_condition_number() -> None:
    matrix = np.array([[1.0, 1e-100], [1e-100, 1e100]])
    expected = np.linalg.svd(matrix, compute_uv=False)
    actual = _singular_values_f64_pure_torch(matrix).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)
