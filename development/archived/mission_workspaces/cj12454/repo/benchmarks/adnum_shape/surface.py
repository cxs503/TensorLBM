"""Steady, linearized D3Q19 sphere. Spectral surface coupling, no force calibration."""

import math
from functools import lru_cache

import numpy as np
import torch
from scipy.special import sph_harm_y

FP = torch.float64
PI = math.pi


def lattice():
    c = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    c = c[(c * c).sum(1) <= 2]
    weights = np.array([1 / 3, 1 / 18, 1 / 36])[(c * c).sum(1)]
    return c, weights


def response(k):
    """Map a steady force to midpoint velocity on all nonzero modes at tau=1."""
    c, w = lattice()
    phase = k @ c.T
    co = np.cos(phase) * w
    d = (np.sin(phase) * w) @ c
    cc = (co @ (c[:, :, None] * c[:, None, :]).reshape(19, 9)).reshape(-1, 3, 3)
    mass = 1 - co.sum(axis=1)
    if np.any(mass <= 1.0e-12):
        raise ValueError("remove mean mode")
    schur = np.eye(3) - 3 * cc + 3 * (d[:, :, None] * d[:, None, :]) / mass[:, None, None]
    return np.linalg.inv(schur) - 0.5 * np.eye(3), d, mass


def basis(max_order):
    # Reflection symmetries of the x-driven sphere. Real harmonics normalized
    # using solid angle / (4 pi), so Y00=1. Components are in Cartesian axes.
    if max_order < 0 or max_order % 2:
        raise ValueError("use even nonnegative degree")
    cols = []
    for axis in range(3):
        for l in range(0, max_order + 1, 2):
            for m in range([0, 2, 1][axis], l + 1, 2):
                cols.append((axis, l, m))
    return cols


def real_harmonics(unit, cols):
    theta = np.arccos(np.clip(unit[:, 2], -1.0, 1.0))
    phi = np.arctan2(unit[:, 1], unit[:, 0])
    arrays = []
    for axis, l, m in cols:
        y = sph_harm_y(l, m, theta, phi)
        arrays.append((y.imag if axis == 1 else y.real) * math.sqrt((8 if m else 4) * PI))
    return np.column_stack(arrays)


def bessel(x, degree):
    """Even spherical Bessel functions. Keep the geometry in the AD graph."""
    # Upward recurrence is inaccurate near zero. Use a power series there.
    small = x < 4
    z = torch.where(small, torch.ones_like(x) * 4, x)
    a = torch.sin(z) / z
    b = (a - torch.cos(z)) / z
    t = torch.where(small, x, torch.zeros_like(x))
    out = []
    for l in range(degree + 1):
        if l % 2 == 0:
            v = t**l / math.prod(range(1, 2 * l + 2, 2))
            s = v
            for n in range(1, 18):
                v = v * (-t * t) / (2 * n * (2 * l + 2 * n + 1))
                s = s + v
            out.append(torch.where(small, s, a))
        a, b = b, (2 * l + 3) * b / z - a
    return torch.stack(out, dim=1)


def wavevectors(L, full=False):
    if L < 8 or L > 160 or L % 2:
        raise ValueError("use even L in [8,160]")
    h = L // 2
    seq = np.arange(-h + 1, h) if full else np.arange(h)
    n = np.stack(np.meshgrid(seq, seq, seq, indexing="ij"), axis=-1).reshape(-1, 3)
    d = (n * n).sum(axis=1)
    n = n[(d > 0) & (d < h * h)]
    count = np.ones(len(n)) if full else 2.0 ** np.count_nonzero(n, axis=1)
    return (2 * PI / L) * n, count


@lru_cache(maxsize=3)
def fixed(L, degree):
    k, count = wavevectors(L)
    nu = np.linalg.norm(k, axis=1)
    H, _, _ = response(k)
    cols = basis(degree)
    harmonics = real_harmonics(k / nu[:, None], cols) * np.array(
        [(-1) ** (l // 2) for _, l, _ in cols]
    )
    return tuple(torch.as_tensor(v, dtype=FP) for v in (nu, count, H, harmonics))


def mobility(L, ratio, degree=4, power=2):
    """Dimensionless traction-to-velocity matrix at a/L=ratio.

    The taper is a product of a source and receiver window. The center phase
    cancels in the same product. Every octant has the same projected integrand.
    """
    if power < 0 or power % 2 or degree > 10:
        raise ValueError("even nonnegative power and degree <= 10")
    nu, count, H, Y = fixed(L, degree)
    cols = basis(degree)
    order = [l // 2 for _, l, _ in cols]
    radial = bessel(nu * (ratio * L), degree)
    window = torch.cos(0.5 * nu) ** (power // 2)
    modes = Y * radial[:, order] * (count.sqrt() * window)[:, None]
    parts = [modes[:, [i for i, (axis, _, _) in enumerate(cols) if axis == c]] for c in range(3)]
    rows = [
        torch.cat([parts[i].T @ (H[:, i, j, None] * parts[j]) for j in range(3)], 1)
        for i in range(3)
    ]
    return torch.cat(rows, 0) * (PI * ratio / L**2)


def operator(L, ratio, degree, power, levels):
    # Differentiate along a fixed physical shape ratio on both grids.
    if levels not in (1, 2, 3):
        raise ValueError("invalid number of grids")
    coefs = {1: [1], 2: [2, -1], 3: [8 / 3, -2, 1 / 3]}[levels]
    if L % 2**levels:
        raise ValueError("grid hierarchy")
    return sum(c * mobility(L // (2**i), ratio, degree, power) for i, c in enumerate(coefs))


def solve(L, ratio_value=0.125, degree=4, power=2, levels=1, ad=True):
    if not (0 < ratio_value < 0.5):
        raise ValueError("sphere must be inside the periodic box")
    ratio = torch.tensor(float(ratio_value), dtype=FP, requires_grad=ad)
    M = operator(L, ratio, degree, power, levels)
    rhs = torch.zeros(len(M), dtype=FP)
    rhs[0] = 1
    f = torch.linalg.solve(M, rhs)
    K = f[0]
    da = torch.autograd.grad(K, ratio)[0].item() * ratio_value if ad else None
    B = M.detach()
    eig = torch.linalg.eigvalsh(B)
    return dict(
        K=K.detach().item(),
        slope=da,
        traction=f.detach().tolist(),
        residual=float((B @ f.detach() - rhs).abs().max()),
        smallest=eig[0].item(),
        condition=(eig[-1] / eig[0]).item(),
        symmetry=(B - B.T).abs().max().item(),
    )
