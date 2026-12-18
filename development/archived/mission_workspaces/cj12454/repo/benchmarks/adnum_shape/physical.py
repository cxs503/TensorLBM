"""Independent all-octant assembly, explicit center phases and physical-space replay.

This module uses SciPy j_l, associated Legendre functions, a complex four-moment
solve and an independent population streaming step. The reduced Schur symbol and
the torch Bessel recurrence are not used here.
"""

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from phase import SHIFTS
from scipy.special import lpmv, spherical_jn
from surface import basis


def harmonic(unit, l, m, component):
    phi = np.arctan2(unit[:, 1], unit[:, 0])
    factor = np.sin(m * phi) if component == 1 else np.cos(m * phi)
    size = (2 * l + 1) * math.factorial(l - m) / math.factorial(l + m) * (2 if m else 1)
    return math.sqrt(size) * lpmv(m, l, np.clip(unit[:, 2], -1, 1)) * factor


def quadrature(order=24):
    z, w = np.polynomial.legendre.leggauss(order)
    t = np.arange(2 * order) * (np.pi / order)
    nx = np.sqrt(1 - z * z)[:, None] * np.cos(t)
    ny = np.sqrt(1 - z * z)[:, None] * np.sin(t)
    normals = np.stack([nx, ny, np.broadcast_to(z[:, None], nx.shape)], axis=-1).reshape(-1, 3)
    return normals, np.repeat(w / (4 * order), 2 * order)


def directions():
    for c in itertools.product([-1, 0, 1], repeat=3):
        norm = sum(abs(i) for i in c)
        if norm < 3:
            yield np.array(c), [1 / 3, 1 / 18, 1 / 36][norm]


def explicit(L, ratio, shift, degree=4):
    modes = np.indices((L, L, L)).reshape(3, -1).T
    modes[modes >= L // 2] -= L
    d2 = (modes * modes).sum(1)
    modes = modes[(d2 > 0) & (4 * d2 < L**2)]
    k = modes * (2 * np.pi / L)
    z = np.linalg.norm(k, axis=1)
    center = np.array(shift) + L / 2 - 0.5
    phi = np.exp(-1j * (k @ center))
    A = np.zeros((len(k), 4, 4), complex)
    for c, w in directions():
        t = np.r_[1.0, c]
        A += (w * np.exp(-1j * (k @ c)))[:, None, None] * np.outer(t, np.r_[1.0, 3 * c])
    # Invert the original density/momentum system without eliminating pressure.
    G = np.linalg.inv(np.eye(4) - A)
    H = G[:, 1:, 1:] - 0.5 * np.eye(3)
    cols = basis(degree)
    Y = np.column_stack(
        [
            harmonic(k / z[:, None], l, m, axis) * (-1j) ** l * spherical_jn(l, z * L * ratio)
            for axis, l, m in cols
        ]
    )
    B = phi[:, None] * Y * np.cos(z[:, None] / 2)
    M = np.zeros((len(cols), len(cols)), complex)
    for i in range(3):
        rows = [a for a, col in enumerate(cols) if col[0] == i]
        for j in range(3):
            ids = [a for a, col in enumerate(cols) if col[0] == j]
            M[np.ix_(rows, ids)] = B[:, rows].conj().T @ (H[:, i, j, None] * B[:, ids])
    M *= np.pi * ratio / L**2
    if abs(M.imag).max() > 1e-12:
        raise ValueError("complex projected response")
    return M.real, (G, B, modes, k, center, cols)


def residual(L, r, pre, f, order=24):
    """One complete collision/streaming balance and an oversampled surface."""
    G, B, n, k, x, cols = pre
    N = L**3
    F = np.zeros((L, L, L, 3), complex)
    ids = tuple(n.T)
    source = np.zeros((len(n), 3), complex)
    for j, (axis, _, _) in enumerate(cols):
        source[:, axis] -= np.pi * L * r * f[j] * B[:, j]
    F[ids] = source
    state = np.zeros((L, L, L, 4), complex)
    state[ids] = np.einsum("kab,kb->ka", G[:, :, 1:], source)
    state[0, 0, 0, 1] = N

    def real_space(v):
        a = np.fft.ifftn(v, axes=(0, 1, 2))
        if np.max(abs(a.imag)) > 1e-11:
            raise ValueError("failed Hermitian check")
        return a.real

    s = real_space(state)
    drive = real_space(F)
    streamed = np.zeros_like(s)
    for c, w in directions():
        eq = w * (s[..., 0] + 3 * (s[..., 1:] @ c))
        streamed += np.roll(eq, tuple(c), axis=(0, 1, 2))[..., None] * np.r_[1.0, c]
    streamed[..., 1:] += drive
    speed = s[..., 1:] - 0.5 * drive
    # Add the uniform drive back out of the net force to isolate the sphere.
    imposed = np.zeros(3)
    imposed[0] = np.pi * L * r * f[0]
    wall = (drive - imposed / N).sum((0, 1, 2))
    balance = np.linalg.norm(imposed + wall) / np.linalg.norm(imposed)
    norm, w = quadrature(order)
    loc = x + r * L * norm
    # Fourier interpolation, including the same receiving window as spreading.
    vel = (state[ids][:, 1:] - 0.5 * F[ids]) * np.cos(np.linalg.norm(k, axis=1)[:, None] / 2) / N
    sample = np.zeros((len(w), 3))
    sample[:, 0] = 1
    for j in range(0, len(w), 48):
        sample[j : j + 48] += (np.exp(1j * (loc[j : j + 48] @ k.T)) @ vel).real
    proj = [float(np.sum(sample[:, axis] * harmonic(norm, l, m, axis) * w)) for axis, l, m in cols]
    return dict(
        step=float(np.max(abs(streamed - s))),
        force=float(balance),
        mean=float(np.max(abs(speed.mean((0, 1, 2)) - [1, 0, 0]))),
        pressure_gauge=float(s[..., 0].mean()),
        projected=proj,
        rms=float(np.sqrt(((sample**2).sum(1) * w).sum())),
    ), sample


def check_case(L, r, key, field=False):
    shift = SHIFTS[key]
    # Same sub-cell displacement in fine-grid units, halved on coarse grid.
    Mf, pf = explicit(L, r, shift)
    Mc, pc = explicit(L // 2, r, np.array(shift) / 2)
    A = 2 * Mf - Mc
    rhs = np.eye(len(A))[0]
    f = np.linalg.solve(A, rhs)
    rec = dict(L=L, ratio=r, key=key, traction=f.tolist())
    if field:
        u, a = residual(L, r, pf, f)
        v, b = residual(L // 2, r, pc, f)
        _, w = quadrature()
        surface = 2 * a - b
        proj = 2 * np.array(u["projected"]) - np.array(v["projected"])
        rec.update(
            fine=u,
            coarse=v,
            projected_max=float(abs(proj).max()),
            rms=float(np.sqrt(np.sum(w * np.sum(surface**2, axis=1)))),
            peak=float(np.linalg.norm(surface, axis=1).max()),
        )
    return rec


def run(out):
    with (out / "physical.jsonl").open("x") as f:
        for L in (24, 48):
            for key in SHIFTS:
                result = check_case(L, 0.125, key, key in ["center", "oblique"])
                print(json.dumps(result), file=f, flush=True)
                print(
                    L,
                    key,
                    result["traction"][0],
                    result.get("projected_max"),
                    result.get("rms"),
                    flush=True,
                )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
