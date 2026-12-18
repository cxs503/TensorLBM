"""Planar TRT shear alignment for the interpolating Keys immersed wall."""

import numpy as np
from numpy.polynomial.legendre import leggauss

EPS = 1.0e-5


def stencil(t):
    """Four Keys samples at integer nodes -1 to 2, for a wall at t."""
    if not 0 <= t <= 1:
        raise ValueError("phase outside cell")
    x = abs(np.arange(-1, 3) - t)
    return np.where(x < 1, 1 + x * x * (1.5 * x - 2.5), -0.5 * (x - 1) * (x - 2) ** 2)


def phase(t, nu, eps=EPS):
    """Return effective displacement (cells) and its viscosity derivative."""
    if not (0 < nu < np.inf and 0 < eps <= 0.1):
        raise ValueError("invalid viscosity or IBM1 penalty")
    p = stencil(t)
    k = np.arange(4)
    width = p @ abs(k[:, None] - k) @ p
    norm = p @ p
    return np.array([0.5 * (width + (0.5 - 3 * nu) * norm) - nu * eps, -1.5 * norm - eps])


def offset(nu, eps=EPS):
    """Uniform phase average. Gauss order 4 is exact through degree 7."""
    grid, weights = leggauss(4)
    return sum(w * phase(t, nu, eps) for t, w in zip(0.5 * (grid + 1), 0.5 * weights, strict=True))


def aligned_rays(directions, radii, rates, nu, dnu, eps=EPS):
    """IBM1 rows along fixed unit rays. Rates and dnu use the same tangent seed.

    This only moves markers. The caller keeps the nominal radius for Cd
    normalization. It is a radial approximation for near spheres.
    """
    u, r, dr = (np.asarray(x, dtype=float) for x in (directions, radii, rates))
    if (
        r.ndim != 1
        or not 1 <= len(r) <= 512
        or dr.shape != r.shape
        or u.shape != (len(r), 3)
        or not np.isfinite(u).all()
        or not np.isfinite(r).all()
        or not np.isfinite(dr).all()
        or not np.isfinite(dnu)
        or np.any(r <= 0)
        or not np.allclose(np.linalg.norm(u, axis=1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("expected positive radii, finite rates and unit vectors")
    b, db = offset(nu, eps)
    v = r - b
    t = dr - db * dnu
    if (v <= 0).any() or not np.isfinite(v).all() or not np.isfinite(t).all():
        raise ValueError("invalid shifted radius or tangent")
    return np.stack([u * v[:, None], u * t[:, None]], axis=-1).reshape(len(v), 6)
