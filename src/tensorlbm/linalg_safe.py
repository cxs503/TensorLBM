"""Numerically verified small-matrix inverse and rank helpers.

Why this module exists
----------------------
On some CPU wheel combinations, numpy's LAPACK returns garbage for the 19x19
D3Q19 MRT matrix while torch's LAPACK remains correct.  ``solver3d`` therefore
uses torch for its MRT transform and verifies the inverse against the identity.

A torch build may also be supplied without LAPACK.  The pure-torch Gaussian
elimination fallbacks below use only elementary tensor operations, so importing
``solver3d`` and constructing its MRT matrices does not require ``torch.linalg``
or numpy LAPACK to be available.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["inverse_f64", "rank_f64"]

_DEFAULT_TOL = 1e-10


def _as_f64_matrix(matrix: np.ndarray, *, square: bool) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if square and array.shape[0] != array.shape[1]:
        raise ValueError("matrix must be square")
    if not np.all(np.isfinite(array)):
        raise ValueError("matrix must contain only finite values")
    return array


def _residual(matrix: np.ndarray, inverse: np.ndarray) -> float:
    n = matrix.shape[0]
    return float(np.abs(matrix @ inverse - np.eye(n)).max())


def _inverse_f64_pure_torch(matrix: np.ndarray) -> np.ndarray:
    """Invert a square matrix with partial-pivoting Gaussian elimination."""
    n = matrix.shape[0]
    if n == 0:
        raise ValueError("matrix must be non-empty")

    augmented = torch.tensor(matrix, dtype=torch.float64, device="cpu")
    augmented = torch.cat(
        (augmented, torch.eye(n, dtype=torch.float64, device="cpu")), dim=1
    )

    for column in range(n):
        pivot_row = column + int(
            torch.argmax(torch.abs(augmented[column:, column])).item()
        )
        if pivot_row != column:
            augmented[[column, pivot_row]] = augmented[[pivot_row, column]]

        pivot = augmented[column, column]
        if float(pivot.abs().item()) == 0.0:
            raise RuntimeError("matrix is singular")

        if column + 1 < n:
            factors = augmented[column + 1 :, column] / pivot
            augmented[column + 1 :, column:] -= factors[:, None] * augmented[
                column, column:
            ]
            augmented[column + 1 :, column] = 0.0

    inverse = augmented[:, n:]
    for row in range(n - 1, -1, -1):
        if row + 1 < n:
            inverse[row] -= augmented[row, row + 1 : n] @ inverse[row + 1 :]
        inverse[row] /= augmented[row, row]

    result = inverse.numpy()
    if not np.all(np.isfinite(result)):
        raise RuntimeError("pure-torch inverse produced non-finite values")
    return result


def _rank_f64_pure_torch(matrix: np.ndarray, tol: float | None = None) -> int:
    """Compute matrix rank with partial-pivoting Gaussian elimination."""
    rows, columns = matrix.shape
    if rows == 0 or columns == 0:
        return 0

    work = torch.tensor(matrix, dtype=torch.float64, device="cpu")
    scale = float(work.abs().max().item())
    if scale == 0.0:
        return 0
    if tol is None:
        tolerance = max(rows, columns) * torch.finfo(torch.float64).eps * scale
    else:
        tolerance = float(tol)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("tol must be finite and non-negative")

    rank = 0
    for column in range(columns):
        if rank == rows:
            break
        pivot_row = rank + int(torch.argmax(torch.abs(work[rank:, column])).item())
        if abs(float(work[pivot_row, column].item())) <= tolerance:
            continue
        if pivot_row != rank:
            work[[rank, pivot_row]] = work[[pivot_row, rank]]

        if rank + 1 < rows:
            factors = work[rank + 1 :, column] / work[rank, column]
            work[rank + 1 :, column:] -= factors[:, None] * work[rank, column:]
            work[rank + 1 :, column] = 0.0
        rank += 1
    return rank


def inverse_f64(matrix: np.ndarray, tol: float = _DEFAULT_TOL) -> np.ndarray:
    """Return ``matrix^-1`` in float64, verified to ``tol`` in the max norm.

    Torch and numpy LAPACK are tried first.  If neither is available or neither
    passes the residual check, a pure-torch Gaussian elimination fallback is
    attempted.  A broken LAPACK can therefore never be silently used.
    """
    matrix = _as_f64_matrix(matrix, square=True)
    if matrix.shape[0] == 0:
        raise ValueError("matrix must be non-empty")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be finite and positive")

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
        raise RuntimeError("no finite inverse could be computed")
    name, residual, _ = best
    raise RuntimeError(
        f"inverse could not be verified: best backend {name} gives "
        f"||M M^-1 - I|| = {residual:.3e} > {tol:.1e}"
    )


def rank_f64(matrix: np.ndarray, tol: float | None = None) -> int:
    """Return matrix rank, falling back to pure torch without LAPACK.

    The default fallback tolerance mirrors the usual scale-aware matrix-rank
    tolerance: ``max(shape) * eps * max(abs(matrix))``.  An explicit ``tol`` is
    forwarded to the fallback for callers that need a different rank cutoff.
    """
    matrix = _as_f64_matrix(matrix, square=False)
    if tol is not None:
        tol = float(tol)
        if not np.isfinite(tol) or tol < 0.0:
            raise ValueError("tol must be finite and non-negative")
    try:
        return int(
            torch.linalg.matrix_rank(
                torch.tensor(matrix, dtype=torch.float64), tol=tol
            )
        )
    except Exception:  # pragma: no cover - depends on the installed wheel
        return _rank_f64_pure_torch(matrix, tol=tol)
