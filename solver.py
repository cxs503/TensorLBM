"""Two-dimensional Poisson manufactured-solution solver.

Solves -laplacian(u) = f on (0, 1)^2 with
  u = 0                    on x = 0 and y = 0,
  u = 0.1 * x * y          on x = 1 and y = 1.

Manufactured solution:
  u(x, y) = sin(pi*x) * sin(pi*y) + 0.1 * x * y
  f(x, y) = 2 * pi^2 * sin(pi*x) * sin(pi*y)

Discretisation: second-order five-point finite differences on the interior
points x_i = (i + 1) / (N + 1), y_j = (j + 1) / (N + 1), i, j = 0..N-1.
The linear system is solved matrix-free with conjugate gradients.
"""
from __future__ import annotations

import numpy as np


def _interior_coords(n: int) -> np.ndarray:
    h = 1.0 / (n + 1)
    return h * np.arange(1, n + 1, dtype=np.float64)


def analytic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Manufactured solution u(x, y), evaluated on a tensor grid (indexing='ij')."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sx = np.sin(np.pi * x).reshape(-1, 1)
    sy = np.sin(np.pi * y).reshape(1, -1)
    xy = np.outer(x, y)
    return sx * sy + 0.1 * xy


def rhs(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Analytic right-hand side f = -laplacian(u) = 2*pi^2*sin(pi*x)*sin(pi*y)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sx = np.sin(np.pi * x).reshape(-1, 1)
    sy = np.sin(np.pi * y).reshape(1, -1)
    return 2.0 * np.pi**2 * sx * sy


def _laplacian_5pt(u: np.ndarray, inv_h2: float) -> np.ndarray:
    """Apply the interior 5-point Dirichlet Laplacian (zero outside the interior)."""
    out = 4.0 * u
    out[1:, :] -= u[:-1, :]
    out[:-1, :] -= u[1:, :]
    out[:, 1:] -= u[:, :-1]
    out[:, :-1] -= u[:, 1:]
    return out * inv_h2


def solve(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the discrete problem on an N x N interior grid.

    Returns (x, y, u) with x, y the 1-D interior coordinates and u of shape
    (N, N) (indexing='ij').
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    x = _interior_coords(n)
    y = _interior_coords(n)
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)

    # Interior RHS.
    b = rhs(x, y)

    # Fold the non-homogeneous top (y = 1) and right (x = 1) boundary data
    # into the right-hand side.
    b[:, -1] += 0.1 * x * inv_h2          # u(x_i, 1) = 0.1 * x_i
    b[-1, :] += 0.1 * y * inv_h2          # u(1, y_j) = 0.1 * y_j
    # Left (x = 0) and bottom (y = 0) boundary data vanish.

    # Matrix-free conjugate gradients (Jacobi / identity preconditioning).
    u = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rs = float(np.dot(r.ravel(), r.ravel()))
    b_norm = np.sqrt(float(np.dot(b.ravel(), b.ravel())))
    tol = 1e-13 * max(b_norm, 1.0)
    max_iter = 50 * n * n

    for _ in range(max_iter):
        if np.sqrt(rs) <= tol:
            break
        ap = _laplacian_5pt(p, inv_h2)
        denom = float(np.dot(p.ravel(), ap.ravel()))
        if denom <= 0.0:
            break
        alpha = rs / denom
        u += alpha * p
        r -= alpha * ap
        rs_new = float(np.dot(r.ravel(), r.ravel()))
        if np.sqrt(rs_new) <= tol:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new

    return x, y, u
