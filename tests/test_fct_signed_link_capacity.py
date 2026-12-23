"""Production regression for shared signed-link FCT (issue #3706)."""

import math

import pytest
import torch

from tensorlbm.free_surface_zalesak_lbm import (
    _limit_signed_links,
    _shifts,
    equilibrium_fill,
    fill_transport_step,
    lattice,
    stream_sum,
)


def test_competing_negative_links():
    low = torch.tensor([0.1, 0.4, 0.4], dtype=torch.float64)
    shifts = [(0,), (-1,), (1,)]
    a = torch.tensor([[0.0, 0.1, 0.1], [0.0, -0.1, 0.0], [0.0, 0.0, -0.1]], dtype=low.dtype)
    b = _limit_signed_links(a, low, shifts, 1)
    q = low - b.sum(0) + stream_sum(b, shifts)
    torch.testing.assert_close(
        q, torch.tensor([0.0, 0.45, 0.45], dtype=low.dtype), atol=1e-14, rtol=0
    )


@pytest.mark.parametrize("dim", [2, 3])
def test_random_signed_capacity(dim):
    _, c, w, _ = lattice(dim)
    shifts = _shifts(c, dim)
    rng = torch.Generator().manual_seed(3706)
    shape = (8,) * dim
    for k in range(100):
        phi = torch.rand(shape, generator=rng, dtype=w.dtype)
        if k % 2 == 0:
            phi = (phi > 0.5).to(w.dtype)
        g = torch.rand((len(w),) + shape, generator=rng, dtype=w.dtype)
        g = g / g.sum(0) * phi
        u = [torch.zeros_like(phi)] * dim
        q, gn, _ = fill_transport_step(
            phi, g, u, dim=dim, C=c, w=w, shifts=shifts, scheme="fct", tau=0.5
        )
        assert q.min() >= -1e-12 and q.max() <= 1 + 1e-12
        assert (q.sum() - phi.sum()).abs() <= 1e-10
        torch.testing.assert_close(gn.sum(0), q, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dim,n", [(2, 16), (2, 32), (2, 64), (3, 8), (3, 16), (3, 24)])
@pytest.mark.parametrize("kind", ["smooth", "jump"])
def test_periodic_translation(dim, n, kind):
    _, c, w, _ = lattice(dim)
    shifts = _shifts(c, dim)
    x = (torch.arange(n, dtype=w.dtype) + 0.5) / n
    x = torch.meshgrid(*([x] * dim), indexing="ij")[-1]
    phi0 = (
        0.5 + 0.3 * torch.sin(2 * math.pi * x)
        if kind == "smooth"
        else ((x > 0.25) & (x < 0.5)).to(w.dtype)
    )
    u = [torch.zeros_like(x) for _ in range(dim)]
    u[-1] = torch.full_like(x, 0.1)
    phi = phi0.clone()
    g = equilibrium_fill(phi, u, c, w)
    for _ in range(10 * n):
        phi, g, _ = fill_transport_step(
            phi, g, u, dim=dim, C=c, w=w, shifts=shifts, scheme="fct", tau=0.5
        )
        assert phi.min() >= -1e-12 and phi.max() <= 1 + 1e-12
        assert (phi.sum() - phi0.sum()).abs() / phi0.sum() <= 1e-10
        torch.testing.assert_close(g.sum(0), phi, rtol=0, atol=1e-12)
    # Full period is exact translation back to phi0. Keep accuracy separate
    # from boundedness: these are regression envelopes, not convergence claims.
    err = (phi - phi0).abs().mean()
    assert err < (0.025 if kind == "smooth" else 0.18)


def test_invalid_low_order_state_rejected():
    low = torch.tensor([1.01, 0.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="bounded low-order"):
        _limit_signed_links(torch.zeros((2, 2), dtype=low.dtype), low, [(0,), (1,)], 1)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_link_rejected(bad):
    low = torch.tensor([0.1, 0.4, 0.4], dtype=torch.float64)
    a = torch.zeros((2, 3), dtype=low.dtype)
    a[0, 0] = bad
    with pytest.raises(ValueError, match="bounded low-order"):
        _limit_signed_links(a, low, [(0,), (1,)], 1)


def test_periodic_self_link_does_not_consume_capacity():
    low = torch.tensor([0.1, 0.4, 0.4], dtype=torch.float64)
    shifts = [(0,), (-1,), (1,), (3,)]
    a = torch.tensor(
        [[10.0, -8.0, 7.0], [0.0, -0.1, 0.0], [0.0, 0.0, -0.1], [-9.0, 8.0, 10.0]],
        dtype=low.dtype,
    )
    b = _limit_signed_links(a, low, shifts, 1)
    torch.testing.assert_close(b[0], a[0], rtol=0, atol=0)
    torch.testing.assert_close(b[3], a[3], rtol=0, atol=0)
    q = low - b.sum(0) + stream_sum(b, shifts)
    torch.testing.assert_close(
        q, torch.tensor([0.0, 0.45, 0.45], dtype=low.dtype), atol=1e-14, rtol=0
    )


def test_slotted_disk_one_rotation():
    n = 32
    _, c, w, _ = lattice(2)
    shifts = _shifts(c, 2)
    axis = (torch.arange(n, dtype=w.dtype) + 0.5) / n
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    phi0 = torch.zeros_like(x)
    for i in range(8):
        for j in range(8):
            xx = x + ((i + 0.5) / 8 - 0.5) / n
            yy = y + ((j + 0.5) / 8 - 0.5) / n
            disk = (xx - 0.5) ** 2 + (yy - 0.75) ** 2 <= 0.15**2
            slot = ((xx - 0.5).abs() < 0.025) & (yy < 0.85)
            phi0 += (disk & ~slot).to(w.dtype) / 64
    steps = 32 * n
    omega = 2 * math.pi * n / steps
    u = [omega * (x - 0.5), -omega * (y - 0.5)]
    phi = phi0.clone()
    g = equilibrium_fill(phi, u, c, w)
    for _ in range(steps):
        phi, g, _ = fill_transport_step(
            phi, g, u, dim=2, C=c, w=w, shifts=shifts, scheme="fct", tau=0.5
        )
        assert phi.min() >= -1e-12 and phi.max() <= 1 + 1e-12
        assert (phi.sum() - phi0.sum()).abs() / phi0.sum() <= 1e-10
        torch.testing.assert_close(g.sum(0), phi, rtol=0, atol=1e-12)
    # Regression envelope for this discontinuous shape, not an order claim.
    assert (phi - phi0).abs().mean() < 0.04

@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("n", [16, 32, 64])
@pytest.mark.parametrize("compatible", [False, True])
def test_lattice_divergence_admission(dim, n, compatible):
    """A divergence-free axial stencil is not necessarily lattice-compatible."""
    _, c, w, _ = lattice(dim)
    shifts = _shifts(c, dim)
    axes = tuple(range(dim))
    axis = 2 * math.pi * (torch.arange(n, dtype=w.dtype) + 0.5) / n
    grid = torch.meshgrid(*([axis] * dim), indexing="ij")
    psi = torch.sin(grid[-1]) * torch.sin(2 * grid[-2])

    def central(field, d):
        return (torch.roll(field, -1, d) - torch.roll(field, 1, d)) / 2

    def lattice_grad(field, d):
        return sum(
            -3 * w[q] * c[q, dim - 1 - d] * torch.roll(field, s, axes)
            for q, s in enumerate(shifts)
        )

    derivative = lattice_grad if compatible else central
    u = [torch.zeros_like(psi) for _ in axes]
    u[-1] = derivative(psi, dim - 2)
    u[-2] = -derivative(psi, dim - 1)
    scale = 0.1 / sum(v.square() for v in u).sqrt().max()
    u = [v * scale for v in u]
    phi = torch.ones_like(psi)
    g = equilibrium_fill(phi, u, c, w)
    low = stream_sum(g, shifts)
    assert g.min() > 0
    assert abs(float(low.sum() - phi.sum())) < 1e-9
    if not compatible:
        assert sum(central(v, d) for d, v in enumerate(u)).abs().max() < 1e-14
        assert low.max() > 1 + 1e-6
        with pytest.raises(ValueError, match="bounded low-order"):
            fill_transport_step(
                phi, g, u, dim=dim, C=c, w=w, shifts=shifts, scheme="fct", tau=0.5
            )
    else:
        assert sum(lattice_grad(v, d) for d, v in enumerate(u)).abs().max() < 1e-14
        q, gn, _ = fill_transport_step(
            phi, g, u, dim=dim, C=c, w=w, shifts=shifts, scheme="fct", tau=0.5
        )
        torch.testing.assert_close(q, phi, atol=1e-12, rtol=0)
        torch.testing.assert_close(gn.sum(0), q, atol=1e-12, rtol=0)
