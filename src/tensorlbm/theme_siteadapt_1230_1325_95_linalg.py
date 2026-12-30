"""Small pure-torch linear-algebra fallbacks for post-processing.

The public wrappers prefer the system LAPACK-backed torch routines.  When a
wheel does not provide those routines, the fallbacks use only elementary
tensor operations.  The fallbacks are deliberately small: symmetric 3×3
eigenvalues and a two-column least-squares solve cover the post-processing
paths that otherwise fail on a no-LAPACK wheel.
"""

from __future__ import annotations

import math

import torch

__all__ = ["eigvalsh3", "lstsq_two_column"]

_LAPACK_ERRORS = (AttributeError, RuntimeError, NotImplementedError)


def _validate_eigvalsh_input(matrix: torch.Tensor) -> None:
    if matrix.ndim < 2 or matrix.shape[-2:] != (3, 3):
        raise ValueError("eigvalsh3 requires matrices with trailing shape 3×3")
    if not matrix.is_floating_point():
        raise TypeError("eigvalsh3 requires a floating-point dtype")
    if not bool(torch.all(torch.isfinite(matrix))):
        raise ValueError("eigvalsh3 requires finite values")


def _eigvalsh3_pure_torch(matrix: torch.Tensor) -> torch.Tensor:
    """Return ascending eigenvalues of symmetric 3×3 matrices without LAPACK."""
    _validate_eigvalsh_input(matrix)

    # Match torch.linalg.eigvalsh's default UPLO='L' contract by rebuilding a
    # symmetric matrix from the lower triangle.
    lower = torch.tril(matrix)
    symmetric = lower + torch.tril(matrix, diagonal=-1).transpose(-1, -2)
    scale = symmetric.abs().amax(dim=(-2, -1), keepdim=True)
    scale = torch.where(scale == 0.0, torch.ones_like(scale), scale)
    work = symmetric / scale

    for _ in range(12):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            app = work[..., p, p]
            aqq = work[..., q, q]
            apq = work[..., p, q]
            safe_apq = torch.where(apq == 0.0, torch.ones_like(apq), apq)
            tau = (aqq - app) / (2.0 * safe_apq)
            sign = torch.where(tau >= 0.0, torch.ones_like(tau), -torch.ones_like(tau))
            tangent = sign / (torch.abs(tau) + torch.hypot(tau, torch.ones_like(tau)))
            tangent = torch.where(apq == 0.0, torch.zeros_like(tangent), tangent)
            cosine = 1.0 / torch.sqrt(1.0 + tangent * tangent)
            sine = tangent * cosine

            updated = work.clone()
            updated[..., p, p] = app - tangent * apq
            updated[..., q, q] = aqq + tangent * apq
            updated[..., p, q] = 0.0
            updated[..., q, p] = 0.0
            for r in range(3):
                if r == p or r == q:
                    continue
                arp = work[..., r, p]
                arq = work[..., r, q]
                updated[..., r, p] = cosine * arp - sine * arq
                updated[..., p, r] = updated[..., r, p]
                updated[..., r, q] = sine * arp + cosine * arq
                updated[..., q, r] = updated[..., r, q]
            work = updated

    values = torch.sort(torch.diagonal(work, dim1=-2, dim2=-1), dim=-1).values
    return values * scale.squeeze(-1)


def eigvalsh3(matrix: torch.Tensor) -> torch.Tensor:
    """Return 3×3 symmetric eigenvalues, with a pure-torch fallback."""
    _validate_eigvalsh_input(matrix)
    try:
        values = torch.linalg.eigvalsh(matrix)
    except _LAPACK_ERRORS:
        return _eigvalsh3_pure_torch(matrix)
    expected_shape = matrix.shape[:-1]
    if values.shape != expected_shape or not bool(torch.all(torch.isfinite(values))):
        return _eigvalsh3_pure_torch(matrix)
    return values


def _validate_lstsq_input(
    design: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, bool]:
    if design.ndim != 2 or design.shape[1] != 2:
        raise ValueError("lstsq_two_column requires a design with shape (m, 2)")
    if not design.is_floating_point() or not target.is_floating_point():
        raise TypeError("lstsq_two_column requires floating-point inputs")
    if design.dtype != target.dtype or design.device != target.device:
        raise ValueError("design and target must have the same dtype and device")
    vector_target = target.ndim == 1
    rhs = target.unsqueeze(1) if vector_target else target
    if rhs.ndim != 2 or rhs.shape != (design.shape[0], 1):
        raise ValueError("target must have shape (m,) or (m, 1)")
    if not bool(torch.all(torch.isfinite(design))) or not bool(torch.all(torch.isfinite(rhs))):
        raise ValueError("lstsq_two_column requires finite values")
    return rhs, vector_target


def _lstsq_two_column_pure_torch(
    design: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Solve a two-column least-squares problem with one-sided Jacobi SVD."""
    rhs, vector_target = _validate_lstsq_input(design, target)
    rows = design.shape[0]
    if rows == 0:
        solution = torch.zeros((2, 1), dtype=design.dtype, device=design.device)
        return solution.squeeze(1) if vector_target else solution

    # Float64 internal arithmetic keeps the fallback accurate even when the
    # public post-processing path uses float32 tensors.  Independent design and
    # target normalization also prevents dot products from overflowing or
    # underflowing on finite extreme-scale inputs.
    design_scale = design.abs().max().to(dtype=torch.float64)
    target_scale = rhs.abs().max().to(dtype=torch.float64)
    if float(design_scale.item()) == 0.0 or float(target_scale.item()) == 0.0:
        solution = torch.zeros((2, 1), dtype=design.dtype, device=design.device)
        return solution.squeeze(1) if vector_target else solution
    work = design.to(dtype=torch.float64) / design_scale
    rhs64 = rhs.to(dtype=torch.float64) / target_scale
    right = torch.eye(2, dtype=torch.float64, device=design.device)
    eps = torch.finfo(torch.float64).eps

    for _ in range(50):
        left_column = work[:, 0]
        right_column = work[:, 1]
        alpha = float(torch.dot(left_column, left_column).item())
        beta = float(torch.dot(right_column, right_column).item())
        gamma = float(torch.dot(left_column, right_column).item())
        if alpha == 0.0 or beta == 0.0 or gamma == 0.0:
            break
        denominator = math.sqrt(alpha) * math.sqrt(beta)
        if denominator == 0.0 or abs(gamma) <= eps * denominator:
            break
        tau = (beta - alpha) / (2.0 * gamma)
        denominator_t = abs(tau) + math.hypot(1.0, tau)
        if denominator_t == 0.0:
            break
        tangent = math.copysign(1.0, tau) / denominator_t
        cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
        sine = tangent * cosine

        old_left = left_column.clone()
        old_right = right_column.clone()
        work[:, 0] = cosine * old_left - sine * old_right
        work[:, 1] = sine * old_left + cosine * old_right
        old_v0 = right[:, 0].clone()
        old_v1 = right[:, 1].clone()
        right[:, 0] = cosine * old_v0 - sine * old_v1
        right[:, 1] = sine * old_v0 + cosine * old_v1

    singular_values = torch.sqrt((work * work).sum(dim=0))
    order = torch.argsort(singular_values, descending=True)
    singular_values = singular_values[order]
    work = work[:, order]
    right = right[:, order]

    sigma_max = float(singular_values[0].item())
    input_eps = torch.finfo(design.dtype).eps
    cutoff = input_eps * max(rows, 2) * sigma_max
    resolved = singular_values > cutoff
    if not bool(torch.any(resolved)):
        solution = torch.zeros((2, 1), dtype=torch.float64, device=design.device)
    else:
        sigma = singular_values[resolved]
        left = work[:, resolved] / sigma.unsqueeze(0)
        projected = left.transpose(0, 1) @ rhs64
        solution = right[:, resolved] @ (projected / sigma.unsqueeze(1))

    # If A = design_scale * A_normalized and b = target_scale * b_normalized,
    # then x = (target_scale / design_scale) * x_normalized.  Apply the ratio
    # through mantissas and exponents so the intermediate ratio cannot overflow.
    solution_mantissa, solution_exponent = torch.frexp(solution)
    target_mantissa, target_exponent = torch.frexp(target_scale)
    design_mantissa, design_exponent = torch.frexp(design_scale)
    solution = torch.ldexp(
        solution_mantissa * (target_mantissa / design_mantissa),
        solution_exponent + target_exponent - design_exponent,
    )
    solution = solution.to(dtype=design.dtype)
    return solution.squeeze(1) if vector_target else solution


def lstsq_two_column(design: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return a two-column least-squares solution, with a pure-torch fallback."""
    rhs, vector_target = _validate_lstsq_input(design, target)
    try:
        solution = torch.linalg.lstsq(design, rhs).solution
    except _LAPACK_ERRORS:
        return _lstsq_two_column_pure_torch(design, rhs)
    if solution.shape != (2, 1) or not bool(torch.all(torch.isfinite(solution))):
        return _lstsq_two_column_pure_torch(design, rhs)
    return solution.squeeze(1) if vector_target else solution
