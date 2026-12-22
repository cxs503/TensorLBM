from __future__ import annotations

import numpy as np


def analytic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Manufactured solution u(x, y) = sin(pi x) sin(pi y) + 0.1 x y."""
    return np.sin(np.pi * x) * np.sin(np.pi * y) + 0.1 * x * y


def rhs(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Right-hand side f = -laplacian(u) = 2 pi^2 sin(pi x) sin(pi y)."""
    return 2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)


def _boundary(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Dirichlet data: 0 on left/bottom, 0.1 x y on top/right."""
    b = np.zeros_like(x, dtype=float)
    # top (y = 1) and right (x = 1) boundaries carry 0.1*x*y
    top = np.isclose(y, 1.0)
    right = np.isclose(x, 1.0)
    b[top | right] = 0.1 * x[top | right] * y[top | right]
    return b


def _rhs_with_boundary(x: np.ndarray, y: np.ndarray, h: float) -> np.ndarray:
    """Discrete right-hand side for the interior five-point system.

    Unknowns are ordered row-major over the interior points (x along axis 0,
    y along axis 1).  Boundary contributions are moved to the right-hand side.
    """
    n = x.shape[0] - 2
    f = rhs(x[1:-1, 1:-1], y[1:-1, 1:-1])
    b = _boundary(x, y)
    g = np.zeros_like(f)
    # neighbours in x (axis 0) and y (axis 1)
    g[0, :] += b[0, 1:-1]        # left boundary x = 0
    g[-1, :] += b[-1, 1:-1]      # right boundary x = 1
    g[:, 0] += b[1:-1, 0]        # bottom boundary y = 0
    g[:, -1] += b[1:-1, -1]      # top boundary y = 1
    return (f + g / h**2).reshape(-1)


def solve(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve -laplacian(u) = f on (0,1)^2 with N=n interior points per axis.

    Second-order five-point finite differences; the resulting symmetric
    positive-definite sparse system is solved with Jacobi-preconditioned
    conjugate gradients to a tight relative tolerance.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    h = 1.0 / (n + 1)
    xi = np.linspace(0.0, 1.0, n + 2)
    x, y = np.meshgrid(xi, xi, indexing="ij")
    b = _rhs_with_boundary(x, y, h)
    inv_h2 = 1.0 / h**2
    m = n * n

    def matvec(v: np.ndarray) -> np.ndarray:
        u = v.reshape(n, n)
        out = 4.0 * inv_h2 * u
        out[1:, :] -= inv_h2 * u[:-1, :]
        out[:-1, :] -= inv_h2 * u[1:, :]
        out[:, 1:] -= inv_h2 * u[:, :-1]
        out[:, :-1] -= inv_h2 * u[:, 1:]
        return out.reshape(-1)

    diag = 4.0 * inv_h2
    # Jacobi-preconditioned conjugate gradients
    v = np.zeros(m)
    r = b - matvec(v)
    z = r / diag
    p = z.copy()
    rz = float(r @ z)
    bnorm = float(np.linalg.norm(b))
    tol = 1e-13 * bnorm
    for _ in range(2000):
        if float(np.linalg.norm(r)) <= tol:
            break
        Ap = matvec(p)
        pAp = float(p @ Ap)
        if pAp <= 0.0:
            break
        alpha = rz / pAp
        v = v + alpha * p
        r = r - alpha * Ap
        z = r / diag
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new

    u = np.zeros((n + 2, n + 2), dtype=float)
    u[1:-1, 1:-1] = v.reshape(n, n)
    bfull = _boundary(x, y)
    u[0, :] = bfull[0, :]
    u[-1, :] = bfull[-1, :]
    u[:, 0] = bfull[:, 0]
    u[:, -1] = bfull[:, -1]
    return x[1:-1, 1:-1].copy(), y[1:-1, 1:-1].copy(), u[1:-1, 1:-1].copy()
