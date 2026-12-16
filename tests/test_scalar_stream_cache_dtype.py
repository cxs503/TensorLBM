"""Independent scatter reference for D2Q5 cache dtype isolation."""

import itertools

import pytest
import torch

from tensorlbm.scalar_transport import _STREAM_CACHE, stream_scalar


def scatter_reference(g, x_mode, y_mode):
    ny, nx = g.shape[1:]
    out = torch.zeros_like(g)
    flux = 0.0
    for q, (dx, dy) in enumerate(((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1))):
        for y in range(ny):
            for x in range(nx):
                xx, yy = x + dx, y + dy
                if x_mode == "periodic":
                    xx %= nx
                if y_mode == "periodic":
                    yy %= ny
                if 0 <= xx < nx and 0 <= yy < ny:
                    out[q, yy, xx] = g[q, y, x]
                else:
                    flux += float(g[q, y, x])
    return out, flux


@pytest.mark.parametrize("modes", list(itertools.product(("periodic", "open"), repeat=2)))
@pytest.mark.parametrize("order", [(torch.float64, torch.float32), (torch.float32, torch.float64)])
def test_stream_dtype_independent_of_cache_history(modes, order):
    _STREAM_CACHE.clear()
    try:
        for dtype in order:
            g = (torch.arange(1, 61, dtype=dtype) / 64).reshape(5, 3, 4)
            out, flux = stream_scalar(g, *modes)
            ref, expected_flux = scatter_reference(g, *modes)
            assert out.dtype == g.dtype
            assert flux.dtype == g.dtype
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            assert float(flux) == expected_flux
            assert float(out.sum()) + float(flux) == float(g.sum())
    finally:
        _STREAM_CACHE.clear()
