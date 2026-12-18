"""Continuum comparator for a simple cubic Stokes cell with a unit box.

Hasimoto splitting. Sum the smooth periodic modes and add the exact free-space
surface self block minus its smooth part. Exponentially small image corrections
are neglected, so compare splitting parameters. No D3Q19 or torch AD is used
in the calculation of this reference.
"""

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from physical import harmonic, quadrature
from scipy.special import spherical_jn
from surface import basis


@lru_cache(maxsize=8)
def moments(degree):
    cols = basis(degree)
    n, w = quadrature(max(18, degree + 4))
    Y = np.column_stack([harmonic(n, l, m, i) for i, l, m in cols])
    a = np.array([i for i, _, _ in cols])
    T = Y * n[:, a]
    # n_x times (n dot t) is the streamwise normal resultant.
    normal = T.T @ (n[:, 0] * w)
    G = Y.T @ (w[:, None] * Y) * (a[:, None] == a[None, :]) - T.T @ (w[:, None] * T)
    return normal, G


@lru_cache(maxsize=2)
def periodic(degree, width):
    cols = basis(degree)
    limit = int(math.ceil(7 / (2 * np.pi * width)))
    n = np.indices((limit + 1,) * 3).reshape(3, -1).T
    n = n[((n * n).sum(1) > 0) & ((n * n).sum(1) <= limit**2)]
    k = 2 * np.pi * n
    z = np.linalg.norm(k, axis=1)
    unit = k / z[:, None]
    q = (width * z) ** 2
    scale = np.sqrt(6 * np.pi * 2 ** np.count_nonzero(n, axis=1) * (1 + q) * np.exp(-q)) / z
    Y = np.column_stack([harmonic(unit, l, m, i) for i, l, m in cols])
    return z, unit, scale[:, None] * Y


def matrix(ratio, degree=8, width=0.05):
    if not (0.0 < ratio <= 0.17 and 0.035 <= width <= 0.06):
        raise ValueError("outside tested Ewald range")
    cols = basis(degree)
    order = np.array([l for _, l, _ in cols])
    axis = np.array([i for i, _, _ in cols])
    phase = (-1.0) ** (order // 2)
    sign = phase[:, None] * phase[None, :]
    _, G = moments(degree)
    # Free-space radial integral of j_l j_m over [0,infinity) for even l,m.
    complete = np.diag(np.pi / (2 * (2 * np.arange(0, degree + 1, 2) + 1)))
    # y = |k| width. Smooth radial integrand is negligible at y=9.
    x, w = np.polynomial.legendre.leggauss(96)
    y = (x + 1) * 4.5
    t = y * ratio / width
    weight = w * 4.5 * ratio / width * (1 + y * y) * np.exp(-y * y)
    J = spherical_jn(np.arange(0, degree + 1, 2)[:, None], t[None, :])
    diff = complete - (J * weight[None, :]) @ J.T
    near = 3 / np.pi * G * diff[np.ix_(order // 2, order // 2)]
    z, unit, Y = periodic(degree, width)
    radial = spherical_jn(np.arange(0, degree + 1, 2)[:, None], ratio * z[None, :])
    V = Y * radial[order // 2].T
    normal = V * unit[:, axis]
    far = ratio * ((V.T @ V) * (axis[:, None] == axis[None, :]) - normal.T @ normal)
    return sign * (near + far)


def force(ratio, degree, width):
    A = matrix(ratio, degree, width)
    rhs = np.eye(len(A))[0]
    t = np.linalg.solve(A, rhs)
    n = moments(degree)[0] @ t
    return np.array([t[0], n, t[0] - n])


def reference(ratio, degree=8, width=0.05):
    h = 1.0e-5
    vals = [force(ratio + j * h, degree, width) for j in [0, -2, -1, 1, 2]]
    coarse = (vals[4] - vals[1]) * ratio / (4 * h)
    fine = (vals[3] - vals[2]) * ratio / (2 * h)
    return dict(
        ratio=ratio,
        degree=degree,
        width=width,
        step=h,
        forces=[v.tolist() for v in vals],
        slope=((4 * fine - coarse) / 3).tolist(),
    )


def run(out):
    for degree, width in [(8, 0.05), (8, 0.04), (10, 0.05)]:
        for ratio in [
            0.0875,
            0.1,
            0.10625,
            0.1125,
            0.125,
            0.13125,
            0.1375,
            0.14375,
            0.15,
            0.15625,
            0.1625,
        ]:
            print(json.dumps(reference(ratio, degree, width)), file=out, flush=True)


if __name__ == "__main__":
    with (Path(sys.argv[1]) / "continuum.jsonl").open("x") as fp:
        run(fp)
