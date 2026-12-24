"""Regression tests for the amr2d prototype.

Only the parts that are verified are pinned here: the direct Poisson convergence
rate, the interpolation algebra, and the hierarchy guards.  The wall vorticity
and the level-to-level coupling are known-bad (see docs/amr2d.md) and are
deliberately not asserted, so that this file never turns a defect into a
"passing" baseline.
"""

import numpy as np
import pytest

from tensorlbm.amr2d.grid import Block, Hierarchy, make_block
from tensorlbm.amr2d.poisson import psi_channel, psi_rect, velocity_from_psi


def _channel_error(n, kmode=2):
    """Periodic in x with period n*h, Dirichlet walls one cell outside the ends."""
    h = 1.0 / (n + 1)
    xl = n * h
    x = np.arange(n) * h
    y = (np.arange(n) + 1) * h
    X, Y = np.meshgrid(x, y)
    kx = kmode * 2 * np.pi / xl
    om = np.sin(kx * X) * np.sin(np.pi * Y)
    psi = psi_channel(om, h, 0.0, 0.0)
    exact = np.sin(kx * X) * np.sin(np.pi * Y) / (kx ** 2 + np.pi ** 2)
    return np.abs(psi - exact).max()


def test_poisson_channel_second_order():
    e = [_channel_error(n) for n in (16, 32, 64)]
    r1, r2 = e[0] / e[1], e[1] / e[2]
    assert 3.4 < r1 < 4.2 and 3.4 < r2 < 4.2, e


def test_poisson_rect_second_order():
    def err(n):
        h = 1.0 / (n + 1)
        x = (np.arange(n) + 1) * h
        X, Y = np.meshgrid(x, x)
        om = np.sin(np.pi * X) * np.sin(np.pi * Y)
        z = np.zeros(n)
        psi = psi_rect(om, h, z, z, z, z)
        return np.abs(psi - om / (2 * np.pi ** 2)).max()

    e = [err(n) for n in (16, 32, 64)]
    assert 3.4 < e[0] / e[1] < 4.2 and 3.4 < e[1] / e[2] < 4.2, e


def test_prolong_is_exact_on_linear_data():
    dx0 = 1.0
    blocks = [Block(0, 0, 0, 64, 64), make_block(1, 32, 32, 32 * dx0 / 2,
                                                 32 * dx0 / 2, dx0 / 2)]
    hier = Hierarchy(blocks, dx0=dx0, domain=(0, 0, 64, 64))
    xc, yc = hier.coords(0)
    coarse = 2.0 + 0.5 * xc[None, :] - 0.25 * yc[:, None]
    fine = hier.prolong(1, coarse, pad=1)
    xf, yf = hier.halo_coords(1)
    exact = 2.0 + 0.5 * xf[None, :] - 0.25 * yf[:, None]
    assert np.abs(fine - exact).max() < 1e-12


def test_restrict_is_conservative_on_constant():
    dx0 = 1.0
    blocks = [Block(0, 0, 0, 64, 64), make_block(1, 32, 32, 16.0, 16.0, 0.5)]
    hier = Hierarchy(blocks, dx0=dx0, domain=(0, 0, 64, 64))
    b1 = hier.block(1)
    fine = np.full((b1.ny + 2, b1.nx + 2), 3.5)
    coarse = np.zeros(hier.shape(0))
    out, (ys, xs) = hier.restrict(1, fine, coarse)
    assert np.abs(out[ys, xs] - 3.5).max() < 1e-12


def test_nesting_guard_rejects_block_outside_parent():
    dx0 = 1.0
    with pytest.raises(ValueError):
        Hierarchy([Block(0, 0, 0, 32, 32), Block(1, 2, 2, 32, 32)],
                  dx0=dx0, domain=(0, 0, 32, 32))


def test_alignment_guard_rejects_odd_origin():
    with pytest.raises(ValueError):
        Hierarchy([Block(0, 0, 0, 32, 32), Block(1, 9, 4, 8, 8)],
                  dx0=1.0, domain=(0, 0, 32, 32))


def test_velocity_from_psi_matches_uv():
    h = 0.5
    ny = nx = 8
    psi = np.zeros((ny + 2, nx + 2))
    psi[1:-1, 1:-1] = 1.0
    u, v = velocity_from_psi(psi, h)
    assert np.abs(u[1:-1, 1:-1]).max() < 1e-12
    assert np.abs(v[1:-1, 1:-1]).max() < 1e-12
