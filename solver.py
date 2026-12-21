"""2-D lid-driven square cavity at Re=100: staggered MAC + projection method.

Formulation
-----------
The incompressible steady Navier-Stokes solution is reached as the long-time
limit of the unsteady equations marched in pseudo-time: an explicit
forward-Euler advection/diffusion step followed by an exact discrete pressure
projection (Chorin / Kim-Moin).

Grid (n cells per direction, h = 1/n):
  * pressure p[i, j] at cell centres (x, y) = ((i+0.5)h, (j+0.5)h)
  * u[i, j] on vertical faces x = i*h,     y = (j+0.5)h, i = 0..n
  * v[i, j] on horizontal faces x = (i+0.5)h, y = j*h,   j = 0..n

Boundary conditions:
  * lid at y = 1: u = 1, v = 0
  * all other walls: u = v = 0 (no-slip, no penetration)
  * wall shear is imposed through mirror ghost values:
    u_ghost = -u_0 at a stationary wall, u_ghost = 2*U_lid - u_{n-1} at the lid.

Projection:
  div(u*) = dt * laplacian(p) with homogeneous Neumann BC, solved exactly by a
  DCT-II diagonalisation (scipy.fft.dctn); boundary faces are Dirichlet and are
  not corrected.

solve(n) returns the delivered cell-centred fields (x, y, u, v) with
x = y = (i+0.5)/n and u[i, j], v[i, j] indexed by (x index, y index).
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn

REYNOLDS = 100.0
LID_VELOCITY = 1.0


def _neumann_laplacian_eigenvalues(n: int, h: float) -> np.ndarray:
    """Eigenvalues of the cell-centred Neumann Laplacian (DCT-II basis)."""
    k = np.arange(n)
    lam1 = -4.0 * np.sin(np.pi * k / (2.0 * n)) ** 2 / (h * h)
    return lam1[:, None] + lam1[None, :]


def _poisson_neumann(src: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Solve laplacian(p) = src with Neumann BC, zero-mean p, via DCT-II."""
    src_hat = dctn(src, type=2, norm="ortho")
    out_hat = np.zeros_like(src_hat)
    mask = lam != 0.0
    out_hat[mask] = src_hat[mask] / lam[mask]
    return idctn(out_hat, type=2, norm="ortho")


def _solve(n: int, tol: float = 1e-7, t_max: float = 400.0):
    if n < 4:
        raise ValueError("n must be >= 4")
    h = 1.0 / n
    nu = LID_VELOCITY * 1.0 / REYNOLDS  # Re = U L / nu, U = L = 1

    u = np.zeros((n + 1, n), dtype=np.float64)   # vertical faces
    v = np.zeros((n, n + 1), dtype=np.float64)   # horizontal faces

    # Explicit diffusion stability limit (2-D): dt < h^2 / (4 nu).
    dt = 0.5 * h * h / (4.0 * nu)
    n_steps = int(np.ceil(t_max / dt))
    inv_h = 1.0 / h
    inv_h2 = inv_h * inv_h
    inv_2h = 0.5 * inv_h
    two_u = 2.0 * LID_VELOCITY
    lam = _neumann_laplacian_eigenvalues(n, h)

    du_dy_full = np.empty((n - 1, n))
    lap_u_int = np.empty((n - 1, n))
    dv_dx_full = np.empty((n, n - 1))
    lap_v = np.empty((n, n - 1))

    for step in range(n_steps):
        # ---- advection at u faces (interior faces i = 1..n-1) --------------
        du_dx = (u[2:, :] - u[:-2, :]) * inv_2h
        du_dy_full[:, 1:-1] = (u[1:-1, 2:] - u[1:-1, :-2]) * inv_2h
        du_dy_full[:, 0] = (u[1:-1, 1] + u[1:-1, 0]) * inv_2h
        du_dy_full[:, -1] = (two_u - u[1:-1, -1] - u[1:-1, -2]) * inv_2h
        v_at_u = 0.25 * (v[:-1, :-1] + v[:-1, 1:] + v[1:, :-1] + v[1:, 1:])
        adv_u = u[1:-1, :] * du_dx + v_at_u * du_dy_full

        # ---- advection at v faces (interior faces j = 1..n-1) --------------
        dv_dy = (v[:, 2:] - v[:, :-2]) * inv_2h
        dv_dx_full[1:-1, :] = (v[2:, 1:-1] - v[:-2, 1:-1]) * inv_2h
        dv_dx_full[0, :] = (v[1, 1:-1] + v[0, 1:-1]) * inv_2h
        dv_dx_full[-1, :] = -(v[-1, 1:-1] + v[-2, 1:-1]) * inv_2h
        u_at_v = 0.25 * (u[:-1, :-1] + u[1:, :-1] + u[:-1, 1:] + u[1:, 1:])
        adv_v = u_at_v * dv_dx_full + v[:, 1:-1] * dv_dy

        # ---- diffusion at u faces -----------------------------------------
        lap_u_int[:, :] = (
            u[2:, :] - 2.0 * u[1:-1, :] + u[:-2, :]
        ) * inv_h2
        lap_u_int[:, 1:-1] += (
            u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]
        ) * inv_h2
        lap_u_int[:, 0] += (u[1:-1, 1] - 3.0 * u[1:-1, 0]) * inv_h2
        lap_u_int[:, -1] += (
            u[1:-1, -2] - 3.0 * u[1:-1, -1] + two_u
        ) * inv_h2

        # ---- diffusion at v faces -----------------------------------------
        lap_v[:, :] = (
            v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
        ) * inv_h2
        lap_v[1:-1, :] += (
            v[2:, 1:-1] - 2.0 * v[1:-1, 1:-1] + v[:-2, 1:-1]
        ) * inv_h2
        lap_v[0, :] += (v[1, 1:-1] - 3.0 * v[0, 1:-1]) * inv_h2
        lap_v[-1, :] += (v[-2, 1:-1] - 3.0 * v[-1, 1:-1]) * inv_h2

        # ---- tentative velocity (boundary faces remain Dirichlet) ----------
        u_star = u.copy()
        v_star = v.copy()
        u_star[1:-1, :] += dt * (-adv_u + nu * lap_u_int)
        v_star[:, 1:-1] += dt * (-adv_v + nu * lap_v)

        # ---- pressure projection -------------------------------------------
        div = (
            (u_star[1:, :] - u_star[:-1, :]) + (v_star[:, 1:] - v_star[:, :-1])
        ) * inv_h
        p = _poisson_neumann(div / dt, lam)
        u_new = u_star
        v_new = v_star
        u_new[1:-1, :] -= dt * (p[1:, :] - p[:-1, :]) * inv_h
        v_new[:, 1:-1] -= dt * (p[:, 1:] - p[:, :-1]) * inv_h

        if step % 20 == 0:
            res = max(
                float(np.max(np.abs(u_new - u))), float(np.max(np.abs(v_new - v)))
            ) / dt
            if res < tol:
                u, v = u_new, v_new
                break
        u, v = u_new, v_new
    return u, v


def solve(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cell-centred cavity fields on an n x n grid (Re = 100).

    Returns x, y (1-D cell-centre coordinates) and u, v of shape (n, n),
    indexed as [x index, y index].  Lid velocity 1 on y = 1, no-slip elsewhere.
    """
    u_face, v_face = _solve(int(n))
    coords = (np.arange(n, dtype=np.float64) + 0.5) / n
    u = 0.5 * (u_face[:-1, :] + u_face[1:, :])
    v = 0.5 * (v_face[:, :-1] + v_face[:, 1:])
    return coords, coords.copy(), u, v
