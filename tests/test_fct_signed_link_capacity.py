"""Production regression for shared signed-link FCT (issue #3706)."""
import itertools
import math

import pytest
import torch

from tensorlbm.free_surface_zalesak_lbm import (
    _limit_signed_links, _shifts, equilibrium_fill, fill_transport_step,
    lattice, stream_sum,
)


def test_competing_negative_links():
    low = torch.tensor([.1, .4, .4], dtype=torch.float64)
    shifts = [(0,), (-1,), (1,)]
    a = torch.tensor([[0., .1, .1], [0., -.1, 0.], [0., 0., -.1]], dtype=low.dtype)
    b = _limit_signed_links(a, low, shifts, 1)
    q = low - b.sum(0) + stream_sum(b, shifts)
    torch.testing.assert_close(q, torch.tensor([0., .45, .45], dtype=low.dtype), atol=1e-14, rtol=0)


@pytest.mark.parametrize("dim", [2, 3])
def test_random_signed_capacity(dim):
    _, c, w, _ = lattice(dim)
    shifts = _shifts(c, dim)
    rng = torch.Generator().manual_seed(3706)
    shape = (8,) * dim
    for k in range(100):
        phi = torch.rand(shape, generator=rng, dtype=w.dtype)
        if k % 2 == 0:
            phi = (phi > .5).to(w.dtype)
        g = torch.rand((len(w),) + shape, generator=rng, dtype=w.dtype)
        g = g / g.sum(0) * phi
        u = [torch.zeros_like(phi)] * dim
        q, gn, _ = fill_transport_step(phi, g, u, dim=dim, C=c, w=w, shifts=shifts, scheme="fct", tau=.5)
        assert q.min() >= -1e-12 and q.max() <= 1 + 1e-12
        assert (q.sum() - phi.sum()).abs() <= 1e-10
        torch.testing.assert_close(gn.sum(0), q, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dim,n", [(2, 16), (2, 32), (2, 64), (3, 8), (3, 16), (3, 24)])
@pytest.mark.parametrize("kind", ["smooth", "jump"])
def test_periodic_translation(dim, n, kind):
    _, c, w, _ = lattice(dim)
    shifts = _shifts(c, dim)
    x = (torch.arange(n, dtype=w.dtype) + .5) / n
    x = torch.meshgrid(*([x] * dim), indexing="ij")[-1]
    phi0 = .5 + .3 * torch.sin(2 * math.pi * x) if kind == "smooth" else ((x > .25) & (x < .5)).to(w.dtype)
    u = [torch.zeros_like(x) for _ in range(dim)]
    u[-1] = torch.full_like(x, .1)
    phi = phi0.clone()
    g = equilibrium_fill(phi, u, c, w)
    for _ in range(10*n):
        phi, g, _ = fill_transport_step(phi, g, u, dim=dim, C=c, w=w, shifts=shifts, scheme="fct", tau=.5)
        assert phi.min() >= -1e-12 and phi.max() <= 1 + 1e-12
        assert (phi.sum() - phi0.sum()).abs() / phi0.sum() <= 1e-10
        torch.testing.assert_close(g.sum(0), phi, rtol=0, atol=1e-12)
    # Full period is exact translation back to phi0. Keep accuracy separate
    # from boundedness: these are regression envelopes, not convergence claims.
    err = (phi - phi0).abs().mean()
    assert err < (.025 if kind == "smooth" else .18)


def test_invalid_low_order_state_rejected():
    low = torch.tensor([1.01, 0.], dtype=torch.float64)
    with pytest.raises(ValueError, match="bounded low-order"):
        _limit_signed_links(torch.zeros((2, 2), dtype=low.dtype), low, [(0,), (1,)], 1)
