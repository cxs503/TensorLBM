"""Direct solvers for the stream function on a rectangular block.

Both solvers are one transform each: the discrete Laplacian on a rectangle with
Dirichlet data is diagonalised by the sine transform, and periodicity in ``x``
by the complex exponential.  Two variants are needed because the coarse grid is
a periodic channel (walls in ``y``, wrap-around in ``x``) while every finer block
is an interior rectangle whose four sides are interpolated from the level above.

The Dirichlet data on an interior block is never homogeneous, so the usual
trick is applied: subtract a bilinear blending function that reproduces the four
edge arrays exactly and leaves a correction with homogeneous boundary data.  The
blend is exact on the boundary by construction, so the correction carries the
whole discrete solution and the transform stays exact.

Sign convention: ``lap(psi) = -omega`` with ``u = dpsi/dy``, ``v = -dpsi/dx``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.fft import dstn, idstn, dst, idst


def _lap_eig_dirichlet(n: int, h: float) -> np.ndarray:
    m = np.arange(n)
    return -4.0 * np.sin(np.pi * (m + 1) / (2.0 * (n + 1))) ** 2 / h ** 2


def _lap_eig_periodic(n: int, h: float) -> np.ndarray:
    k = np.arange(n)
    k = np.minimum(k, n - k)
    return -4.0 * np.sin(np.pi * k / n) ** 2 / h ** 2


def psi_channel(omega: np.ndarray, h: float,
                psi_bottom: float = 0.0,
                psi_top: float = 1.0) -> np.ndarray:
    """Periodic in ``x``, Dirichlet at the two ``y`` walls (constant values)."""
    ny, nx = omega.shape
    j = (np.arange(ny) + 0.5) / ny
    ramp = psi_bottom + (psi_top - psi_bottom) * j
    rhs = -omega
    # periodic in x
    fh = np.fft.fft(rhs, axis=1)
    # Dirichlet in y
    sh = dst(fh, type=1, norm="ortho", axis=0)
    lx = _lap_eig_periodic(nx, h)[None, :]
    ly = _lap_eig_dirichlet(ny, h)[:, None]
    c = idst(sh / (lx + ly), type=1, norm="ortho", axis=0)
    c = np.fft.ifft(c, axis=1).real
    return c + ramp[:, None]


def psi_rect(omega: np.ndarray, h: float,
             bottom: np.ndarray, top: np.ndarray,
             left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Dirichlet data on all four edges of an interior block."""
    ny, nx = omega.shape
    xi = (np.arange(nx) + 0.5) / nx
    eta = (np.arange(ny) + 0.5) / ny

    bl = np.asarray(bottom, dtype=float)[None, :]
    tr = np.asarray(top, dtype=float)[None, :]
    lf = np.asarray(left, dtype=float)[:, None]
    rt = np.asarray(right, dtype=float)[:, None]
    # corners: the two edges that meet there
    c00 = 0.5 * (bottom[0] + left[0])
    c01 = 0.5 * (bottom[-1] + right[0])
    c10 = 0.5 * (top[0] + left[-1])
    c11 = 0.5 * (top[-1] + right[-1])

    X = xi[None, :]
    Y = eta[:, None]
    blend = ((1 - X) * (1 - Y) * c00 + X * (1 - Y) * c01
             + (1 - X) * Y * c10 + X * Y * c11)
    # edge contributions, weighted so that the blend equals the edge data there
    blend = blend + (1 - Y) * (bl - ((1 - X) * c00 + X * c01))
    blend = blend + Y * (tr - ((1 - X) * c10 + X * c11))
    blend = blend + (1 - X) * (lf - ((1 - Y) * c00 + Y * c10))
    blend = blend + X * (rt - ((1 - Y) * c01 + Y * c11))

    # discrete Laplacian of the blend, with its own edge values as ghosts
    ext = np.empty((ny + 2, nx + 2))
    ext[1:-1, 1:-1] = blend
    ext[0, 1:-1] = bottom
    ext[-1, 1:-1] = top
    ext[1:-1, 0] = left
    ext[1:-1, -1] = right
    ext[0, 0], ext[0, -1] = c00, c01
    ext[-1, 0], ext[-1, -1] = c10, c11
    lap_b = ((ext[1:-1, :-2] + ext[1:-1, 2:] + ext[:-2, 1:-1] + ext[2:, 1:-1]
              - 4.0 * blend) / h ** 2)

    rhs = -omega - lap_b
    sh = dst(dst(rhs, type=1, norm="ortho", axis=0), type=1, norm="ortho", axis=1)
    lx = _lap_eig_dirichlet(nx, h)[None, :]
    ly = _lap_eig_dirichlet(ny, h)[:, None]
    c = idst(idst(sh / (lx + ly), type=1, norm="ortho", axis=0),
             type=1, norm="ortho", axis=1)
    return blend + c


def psi_periodic(omega: np.ndarray, h: float) -> np.ndarray:
    """Fully periodic block; the mean of ``psi`` is set to zero."""
    ny, nx = omega.shape
    fh = np.fft.fft2(-omega)
    lam = (_lap_eig_periodic(nx, h)[None, :] + _lap_eig_periodic(ny, h)[:, None])
    lam = np.where(np.abs(lam) < 1e-12, 1.0, lam)
    fh[0, 0] = 0.0
    return np.fft.ifft2(fh / lam).real


def velocity_from_psi(psi_ext: np.ndarray, h: float) -> Tuple[np.ndarray, np.ndarray]:
    """Central-difference velocity on the interior of a field with one halo layer."""
    u = (psi_ext[2:, 1:-1] - psi_ext[:-2, 1:-1]) / (2.0 * h)
    v = -(psi_ext[1:-1, 2:] - psi_ext[1:-1, :-2]) / (2.0 * h)
    return u, v
