"""Roundoff-aware numerical rank for LAPACK and no-LAPACK wheel paths.

The compatibility helper :func:`tensorlbm.linalg_safe.rank_f64` intentionally
mirrors ``torch.linalg.matrix_rank``.  That contract is useful for callers that
need backend parity, but it also means a singular value in the first roundoff
band above the default cutoff can change rank when the SVD backend changes.
Production moment-matrix assertions use the conservative policy in this module:
a singular value must clear the requested cutoff *and* the matrix roundoff scale
before it is counted as resolved.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .linalg_safe import (
    _as_f64_matrix,
    _coerce_tolerance,
    _column_norms_f64_pure_torch,
)

__all__ = ["rank_f64_robust"]

_SWEEP_CAP = 50


def _jacobi_rotation_tangent(tau: float) -> float:
    """Return a stable tangent without squaring a potentially huge value."""
    denominator = abs(tau) + math.hypot(1.0, tau)
    if denominator == 0.0:
        return 0.0
    return math.copysign(1.0, tau) / denominator


def _singular_values_f64_pure_torch(matrix: np.ndarray) -> torch.Tensor:
    """Return singular values using elementary one-sided Jacobi rotations."""
    rows, columns = matrix.shape
    if rows == 0 or columns == 0:
        return torch.empty(0, dtype=torch.float64)

    work = torch.tensor(matrix, dtype=torch.float64, device="cpu")
    scale = float(work.abs().max().item())
    if scale == 0.0:
        return torch.zeros(min(rows, columns), dtype=torch.float64)
    work = work / scale

    eps = torch.finfo(torch.float64).eps
    active = torch.nonzero(
        _column_norms_f64_pure_torch(work) > 0.0, as_tuple=False
    ).flatten().tolist()
    for _ in range(_SWEEP_CAP):
        rotations = 0
        for index, left in enumerate(active[:-1]):
            for right in active[index + 1 :]:
                left_column = work[:, left]
                right_column = work[:, right]
                alpha = float(torch.dot(left_column, left_column).item())
                beta = float(torch.dot(right_column, right_column).item())
                gamma = float(torch.dot(left_column, right_column).item())
                if alpha == 0.0 or beta == 0.0 or gamma == 0.0:
                    pair_scale = max(
                        float(left_column.abs().max().item()),
                        float(right_column.abs().max().item()),
                    )
                    if pair_scale == 0.0:
                        continue
                    left_scaled = left_column / pair_scale
                    right_scaled = right_column / pair_scale
                    alpha = float(torch.dot(left_scaled, left_scaled).item())
                    beta = float(torch.dot(right_scaled, right_scaled).item())
                    gamma = float(torch.dot(left_scaled, right_scaled).item())
                if alpha == 0.0 or beta == 0.0 or gamma == 0.0:
                    continue
                denominator = math.sqrt(alpha) * math.sqrt(beta)
                if denominator == 0.0 or abs(gamma) <= eps * denominator:
                    continue

                tau = (beta - alpha) / (2.0 * gamma)
                tangent = _jacobi_rotation_tangent(tau)
                if tangent == 0.0:
                    continue
                cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
                sine = cosine * tangent
                new_left = cosine * left_column - sine * right_column
                new_right = sine * left_column + cosine * right_column
                work[:, left] = new_left
                work[:, right] = new_right
                rotations += 1
        if rotations == 0:
            break

    values = _column_norms_f64_pure_torch(work) * scale
    return torch.sort(values, descending=True).values[: min(rows, columns)]


def _valid_singular_values(values: object, shape: tuple[int, int]) -> bool:
    """Return whether a backend result satisfies the float64 SVD contract."""
    if not isinstance(values, torch.Tensor):
        return False
    if values.dtype != torch.float64 or values.ndim != 1:
        return False
    if values.numel() != min(shape):
        return False
    if not bool(torch.all(torch.isfinite(values))):
        return False
    if bool(torch.any(values < 0.0)):
        return False
    return values.numel() < 2 or bool(torch.all(values[:-1] >= values[1:]))


def _rank_threshold_f64(
    values: torch.Tensor,
    shape: tuple[int, int],
    tol: float | None,
    *,
    value_scale: float = 1.0,
) -> float:
    """Return the conservative cutoff used by :func:`rank_f64_robust`.

    ``value_scale`` converts singular values computed on a normalized matrix
    back to the caller's units.  Dividing the requested absolute tolerance by
    the same factor keeps the comparison in normalized coordinates and avoids
    overflowing when the original singular value is not representable.
    """
    if values.numel() == 0:
        return 0.0
    sigma_max = float(values[0].item())
    roundoff_band = max(shape) * torch.finfo(torch.float64).eps * sigma_max
    requested = 0.0 if tol is None else float(tol) / value_scale
    return max(requested, roundoff_band) + roundoff_band


def rank_f64_robust(matrix: np.ndarray, tol: float | None = None) -> int:
    """Return numerical rank with a deterministic roundoff-boundary policy.

    The default cutoff is ``max(shape) * eps * sigma_max``.  An explicit ``tol``
    is an absolute minimum cutoff.  In both cases one additional roundoff band
    is added, so values at the numerical boundary are conservatively treated as
    unresolved.  LAPACK and pure-torch singular-value paths share this policy.
    A LAPACK result must be finite, nonnegative, float64, and descending;
    malformed output is rejected in favor of the pure-torch fallback.
    """
    matrix = _as_f64_matrix(matrix, square=False)
    tol = _coerce_tolerance(tol, allow_none=True, positive=False)
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return 0

    scale = float(np.max(np.abs(matrix)))

    # A finite matrix can still have an unrepresentable largest singular value.
    # Subnormal inputs have the opposite problem: SVD backends may flush the
    # smaller singular values and the default roundoff band to zero.  Normalize
    # only those extreme scales; ordinary-scale callers keep the historical
    # execution path and bit-level backend behavior.
    finfo = np.finfo(np.float64)
    norm_bound = math.sqrt(matrix.shape[0] * matrix.shape[1])
    overflow_guard = finfo.max / (2.0 * norm_bound)
    if scale != 0.0 and (scale <= finfo.tiny or scale > overflow_guard):
        work = matrix / scale
        value_scale = scale
    else:
        work = matrix
        value_scale = 1.0

    try:
        values = torch.linalg.svdvals(torch.tensor(work, dtype=torch.float64))
        if not _valid_singular_values(values, matrix.shape):
            raise ValueError("invalid singular values from LAPACK")
    except Exception:  # pragma: no cover - depends on the installed wheel
        values = _singular_values_f64_pure_torch(work)
        if not _valid_singular_values(values, matrix.shape):
            raise RuntimeError("pure-torch fallback returned invalid singular values")

    threshold = _rank_threshold_f64(
        values, matrix.shape, tol, value_scale=value_scale
    )
    return int((values > threshold).sum().item())
