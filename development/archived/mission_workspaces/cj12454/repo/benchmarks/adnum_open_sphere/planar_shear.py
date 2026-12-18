"""Independent steady reduced D3Q19 TRT shear solve, unit slope above the sheet."""

import numpy as np


def solve(t, nu, epsilon=1e-5, N=18):
    """Solve for projected velocity, shear mode and sheet reaction."""
    if N < 5 or not (0 <= t <= 1 and 0 < nu < np.inf and 0 < epsilon <= 0.1):
        raise ValueError("invalid shear parameters")
    y = np.arange(-N, N + 1, dtype=float)
    size = len(y)
    x = abs(y - t)
    p = np.where(
        x < 1,
        1 - 2.5 * x**2 + 1.5 * x**3,
        np.where(x < 2, 2 - 4 * x + 2.5 * x**2 - 0.5 * x**3, 0.0),
    )
    # Each coordinate below is a basis vector of unknown [u, s, reaction].
    basis = np.eye(2 * size + 1)
    u = basis[:size]
    s = basis[size : 2 * size]
    lam = basis[-1]
    plus = u[:-2] / 6 + s[:-2] / 2
    minus = u[2:] / 6 - s[2:] / 2
    alpha = 1 - 1 / (0.5 + 3 * nu)
    eq_u = u[1:-1] / 3 - plus - minus + p[1:-1, None] * lam
    eq_s = s[1:-1] - alpha * (plus - minus)
    A = np.vstack(
        [eq_u, eq_s, u[1] - u[0], s[1] - s[0], s[-1] - s[-2], p @ u - epsilon * lam, u[-1] - u[-2]]
    )
    b = np.zeros(len(A))
    b[-1] = 1.0
    coeff = np.linalg.solve(A, b)
    residual = max(abs(A @ coeff - b))
    U = coeff[:size]
    return dict(
        wall=y[-1] - U[-1] - t,
        impulse=coeff[-1],
        residual=residual,
        slope_error=max(abs(np.diff(U[y > 3]) - 1)),
    )


if __name__ == "__main__":
    from wall_alignment import phase

    for v in (0.0064, 0.0096, 0.0128, 0.064, 0.128):
        for t in [0, 0.25, 0.5, 0.81]:
            s = solve(t, v)
            print(v, t, s["wall"], phase(t, v)[0], s["impulse"], s["residual"])
