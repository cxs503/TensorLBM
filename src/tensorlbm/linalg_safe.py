"""Numerically verified small-matrix inverse and rank helpers.

Why this module exists
----------------------
On some CPU wheel combinations, numpy's LAPACK returns garbage for the 19x19
D3Q19 MRT matrix while torch's LAPACK remains correct.  ``solver3d`` therefore
uses torch for its MRT transform and verifies the inverse against the identity.

A torch build may also be supplied without LAPACK.  The pure-torch Gaussian
elimination and one-sided Jacobi fallbacks below use only elementary tensor
operations, so importing ``solver3d`` and constructing its MRT matrices does not
require LAPACK-backed ``torch.linalg`` routines or numpy LAPACK to be available.
The public helpers accept real-valued matrices only; complex inputs are rejected
before conversion so imaginary parts cannot be silently discarded.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np
import torch

__all__ = ["inverse_f64", "rank_f64"]

_DEFAULT_TOL = 1e-10


def _as_f64_matrix(matrix: np.ndarray, *, square: bool) -> np.ndarray:
    raw = np.asarray(matrix)
    if np.iscomplexobj(raw):
        raise ValueError("matrix must contain only real values")
    if raw.dtype.kind == "O" and any(np.iscomplexobj(value) for value in raw.flat):
        raise ValueError("matrix must contain only real values")
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if square and array.shape[0] != array.shape[1]:
        raise ValueError("matrix must be square")
    if not np.all(np.isfinite(array)):
        raise ValueError("matrix must contain only finite values")
    return array


def _coerce_tolerance(
    tol: object, *, allow_none: bool, positive: bool
) -> float | None:
    """Validate and normalize a public tolerance without silent coercion.

    ``float()`` alone accepts booleans, numeric strings, zero-dimensional
    arrays, tensor scalars, and arbitrary ``__float__`` objects.  Those values
    can turn a configuration mistake into a much looser numerical gate, so the
    public helpers accept only non-boolean real scalars.
    """
    if tol is None:
        if allow_none:
            return None
        raise ValueError("tol must be a finite real scalar")
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, Real):
        raise ValueError("tol must be a finite real scalar")
    try:
        value = float(tol)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("tol must be a finite real scalar") from exc
    if not math.isfinite(value):
        raise ValueError("tol must be finite")
    if positive and value <= 0.0:
        raise ValueError("tol must be finite and positive")
    if not positive and value < 0.0:
        raise ValueError("tol must be finite and non-negative")
    return value


def _equilibration_scales(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return positive row and column scales with entries bounded by one."""
    row_scale = np.max(np.abs(matrix), axis=1)
    row_scale = np.where(row_scale > 0.0, row_scale, 1.0)
    row_normalized = matrix / row_scale[:, None]
    column_scale = np.max(np.abs(row_normalized), axis=0)
    column_scale = np.where(column_scale > 0.0, column_scale, 1.0)
    return row_scale, column_scale


def _rescale_matrix(
    matrix: np.ndarray,
    column_scale: np.ndarray,
    row_scale: np.ndarray,
    *,
    divide: bool,
) -> np.ndarray:
    """Apply positive diagonal scales without intermediate overflow.

    Sequential multiplication or division can overflow even when the final
    float64 result is representable.  Decomposing every factor into a binary
    mantissa and exponent lets ``ldexp`` apply the combined exponent once.
    """
    mantissa, exponent = np.frexp(matrix)
    column_mantissa, column_exponent = np.frexp(column_scale)
    row_mantissa, row_exponent = np.frexp(row_scale)
    if divide:
        mantissa = mantissa / column_mantissa[:, None] / row_mantissa[None, :]
        exponent = exponent - column_exponent[:, None] - row_exponent[None, :]
    else:
        mantissa = mantissa * column_mantissa[:, None] * row_mantissa[None, :]
        exponent = exponent + column_exponent[:, None] + row_exponent[None, :]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.ldexp(mantissa, exponent)


def _residual(matrix: np.ndarray, inverse: np.ndarray) -> float:
    """Return the larger left/right identity residual after equilibration.

    An absolute residual is not invariant to diagonal row and column scaling:
    a correct inverse can have large intermediate products that cancel only
    after multiplication.  Evaluating both identity residuals in the
    equilibrated space keeps the check sensitive to singular or garbage
    inverses while avoiding those false rejections.
    """
    row_scale, column_scale = _equilibration_scales(matrix)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        balanced = matrix / row_scale[:, None] / column_scale[None, :]
    if np.any((matrix != 0.0) & (balanced == 0.0)):
        return float("inf")
    balanced_inverse = _rescale_matrix(
        inverse, column_scale, row_scale, divide=False
    )
    if not np.all(np.isfinite(balanced_inverse)):
        return float("inf")
    identity = np.eye(matrix.shape[0])
    with np.errstate(over="ignore", invalid="ignore"):
        left = balanced @ balanced_inverse - identity
        right = balanced_inverse @ balanced - identity
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        return float("inf")
    return max(float(np.abs(left).max()), float(np.abs(right).max()))


def _inverse_f64_pure_torch(matrix: np.ndarray) -> np.ndarray:
    """Equilibrate, then invert with partial-pivoting Gaussian elimination."""
    n = matrix.shape[0]
    if n == 0:
        raise ValueError("matrix must be non-empty")

    row_scale, column_scale = _equilibration_scales(matrix)
    balanced = matrix / row_scale[:, None] / column_scale[None, :]
    if np.any((matrix != 0.0) & (balanced == 0.0)):
        raise RuntimeError("equilibration underflow lost nonzero matrix entries")
    augmented = torch.tensor(balanced, dtype=torch.float64, device="cpu")
    augmented = torch.cat((augmented, torch.eye(n, dtype=torch.float64, device="cpu")), dim=1)

    for column in range(n):
        pivot_row = column + int(torch.argmax(torch.abs(augmented[column:, column])).item())
        if pivot_row != column:
            augmented[[column, pivot_row]] = augmented[[pivot_row, column]]

        pivot = augmented[column, column]
        if float(pivot.abs().item()) == 0.0:
            raise RuntimeError("matrix is singular")

        if column + 1 < n:
            factors = augmented[column + 1 :, column] / pivot
            augmented[column + 1 :, column:] -= factors[:, None] * augmented[column, column:]
            augmented[column + 1 :, column] = 0.0

    inverse = augmented[:, n:]
    for row in range(n - 1, -1, -1):
        if row + 1 < n:
            inverse[row] -= augmented[row, row + 1 : n] @ inverse[row + 1 :]
        inverse[row] /= augmented[row, row]

    result = _rescale_matrix(
        inverse.numpy(), column_scale, row_scale, divide=True
    )
    if not np.all(np.isfinite(result)):
        raise RuntimeError("pure-torch inverse produced non-finite values")
    return result


def _jacobi_rotation_tangent(tau: float) -> float:
    """Return the stable Jacobi rotation tangent without squaring overflow.

    The historical expression ``tau * tau`` becomes infinity for large but
    finite ``tau``.  That makes the tangent zero while the caller still counts
    a rotation, so the sweep loop can hit its cap without converging.  Keep the
    original arithmetic on the ordinary path and use ``hypot`` only when the
    square would overflow.
    """
    tau_squared = tau * tau
    if math.isfinite(tau_squared):
        denominator = abs(tau) + math.sqrt(1.0 + tau_squared)
    else:
        denominator = abs(tau) + math.hypot(1.0, tau)
    if denominator == 0.0:
        return 0.0
    return math.copysign(1.0, tau) / denominator


def _column_norms_f64_pure_torch(matrix: torch.Tensor) -> torch.Tensor:
    """Return Euclidean column norms without flushing tiny columns to zero.

    Keep the historical arithmetic whenever its result is nonzero so ordinary
    matrices remain bitwise unchanged.  Only columns whose squared norm
    underflows to zero use the max-scaled evaluation.
    """
    if matrix.shape[0] == 0:
        return torch.zeros(matrix.shape[1], dtype=matrix.dtype, device=matrix.device)
    norms = torch.sqrt(torch.sum(matrix ** 2, dim=0))
    nonzero = torch.any(matrix != 0.0, dim=0)
    needs_scaling = (norms == 0.0) & nonzero
    if bool(torch.any(needs_scaling)):
        scale = torch.max(torch.abs(matrix), dim=0).values
        safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
        normalized = matrix / safe_scale
        scaled = scale * torch.sqrt(torch.sum(normalized * normalized, dim=0))
        norms = torch.where(needs_scaling, scaled, norms)
    return norms


def _singular_values_f64_pure_torch(matrix: np.ndarray) -> torch.Tensor:
    """Return singular values using one-sided Jacobi rotations.

    The implementation uses only elementary tensor operations and therefore
    remains available when the wheel has no LAPACK-backed ``torch.linalg``
    routines.  All nonzero columns participate in the rotations so the result
    follows singular-value threshold semantics rather than elimination-pivot
    semantics.
    """
    rows, columns = matrix.shape
    if rows == 0 or columns == 0:
        return torch.empty(0, dtype=torch.float64)

    work = torch.tensor(matrix, dtype=torch.float64, device="cpu")
    scale = float(work.abs().max().item())
    if scale == 0.0:
        return torch.zeros(min(rows, columns), dtype=torch.float64)
    work = work / scale

    eps = torch.finfo(torch.float64).eps
    norms = _column_norms_f64_pure_torch(work)
    active = torch.nonzero(norms > 0.0, as_tuple=False).flatten().tolist()

    for _ in range(50):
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
                    # The rotation is below representable precision; do not
                    # count a no-op as progress toward the sweep cap.
                    continue
                cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
                sine = cosine * tangent
                # Compute both replacements before writing either column: the
                # slices are views, so an in-place write would alias the second.
                new_left = cosine * left_column - sine * right_column
                new_right = sine * left_column + cosine * right_column
                work[:, left] = new_left
                work[:, right] = new_right
                rotations += 1
        if rotations == 0:
            break

    values = _column_norms_f64_pure_torch(work) * scale
    return torch.sort(values, descending=True).values[: min(rows, columns)]


def _rank_f64_pure_torch(matrix: np.ndarray, tol: float | None = None) -> int:
    """Compute matrix rank with a pure-torch singular-value threshold."""
    rows, columns = matrix.shape
    if rows == 0 or columns == 0:
        return 0
    values = _singular_values_f64_pure_torch(matrix)
    if values.numel() == 0:
        return 0
    threshold = (
        max(rows, columns) * torch.finfo(torch.float64).eps * float(values[0].item())
        if tol is None
        else float(tol)
    )
    return int((values > threshold).sum().item())


def inverse_f64(matrix: np.ndarray, tol: float = _DEFAULT_TOL) -> np.ndarray:
    """Return ``matrix^-1`` in float64, verified to ``tol`` in the max norm.

    Both left and right identity residuals are checked after diagonal row and
    column equilibration.  A one-sided check can accept a singular matrix when
    a broken backend returns huge entries whose products cancel only in one
    multiplication order.

    Torch and numpy LAPACK are tried first.  If neither is available or neither
    passes the residual check, a pure-torch Gaussian elimination fallback is
    attempted.  A broken LAPACK can therefore never be silently used.
    """
    matrix = _as_f64_matrix(matrix, square=True)
    if matrix.shape[0] == 0:
        raise ValueError("matrix must be non-empty")
    tol = _coerce_tolerance(tol, allow_none=False, positive=True)
    assert tol is not None

    candidates: list[tuple[str, np.ndarray]] = []
    try:
        torch_inverse = torch.linalg.inv(torch.tensor(matrix, dtype=torch.float64))
        candidates.append(("torch.linalg.inv", torch_inverse.numpy()))
    except Exception:  # pragma: no cover - depends on the installed wheel
        pass
    try:
        candidates.append(("np.linalg.inv", np.linalg.inv(matrix)))
    except Exception:  # pragma: no cover - depends on the installed wheel
        pass

    best: tuple[str, float, np.ndarray] | None = None
    for name, inverse in candidates:
        if not np.all(np.isfinite(inverse)):
            continue
        residual = _residual(matrix, inverse)
        if best is None or residual < best[1]:
            best = (name, residual, inverse)
        if residual < tol:
            return inverse

    try:
        inverse = _inverse_f64_pure_torch(matrix)
    except RuntimeError:
        inverse = None
    if inverse is not None:
        residual = _residual(matrix, inverse)
        if best is None or residual < best[1]:
            best = ("torch.gaussian_elimination", residual, inverse)
        if residual < tol:
            return inverse

    if best is None:
        raise RuntimeError(
            "no finite inverse could be computed; two-sided identity residual check failed"
        )
    name, residual, _ = best
    raise RuntimeError(
        f"inverse could not be verified: best backend {name} gives "
        f"two-sided identity residual (equilibrated) {residual:.3e} > {tol:.1e}"
    )


def rank_f64(matrix: np.ndarray, tol: float | None = None) -> int:
    """Return matrix rank, falling back to pure torch without LAPACK.

    The default fallback tolerance mirrors ``torch.linalg.matrix_rank``:
    ``max(shape) * eps * largest_singular_value``.  An explicit ``tol`` is an
    absolute singular-value cutoff forwarded to the fallback.
    """
    matrix = _as_f64_matrix(matrix, square=False)
    tol = _coerce_tolerance(tol, allow_none=True, positive=False)
    try:
        return int(torch.linalg.matrix_rank(torch.tensor(matrix, dtype=torch.float64), tol=tol))
    except Exception:  # pragma: no cover - depends on the installed wheel
        return _rank_f64_pure_torch(matrix, tol=tol)
