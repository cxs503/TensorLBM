"""Exact candidate functions extracted for an independent audit.

Source commit: d71f5d542
Source SHA256: 369a5b5d091fc17f62d39d8a5450796de5b5e4e1f26985f46ef3c547d5793806
This fixture is audit input, not production code.
"""

from __future__ import annotations

import math

import numpy as np
import torch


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
    norms = torch.linalg.vector_norm(work, dim=0)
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
                    continue
                denominator = math.sqrt(alpha) * math.sqrt(beta)
                if denominator == 0.0 or abs(gamma) <= eps * denominator:
                    continue

                tau = (beta - alpha) / (2.0 * gamma)
                tangent = math.copysign(1.0, tau) / (
                    abs(tau) + math.sqrt(1.0 + tau * tau)
                )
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

    values = torch.linalg.vector_norm(work, dim=0) * scale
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
