"""Independent D3Q19 source moment contract (not a full MRT collision test)."""

import itertools

import pytest
import torch

from tensorlbm.d3q19 import C
from tensorlbm.multiphase3d import _guo_correction_3d


@pytest.mark.parametrize(
    "tau,uv,fv",
    list(
        itertools.product(
            [0.6, 1.0, 1.8],
            [(0.03, -0.02, 0.01), (-0.04, 0.015, 0.025)],
            [(0.0002, -0.0003, 0.0001), (-0.0001, 0.00025, 0.0004)],
        )
    ),
)
def test_d3q19_guo_source_fp64_moments(tau, uv, fv):
    u = torch.tensor(uv, dtype=torch.float64).reshape(3, 1, 1, 1)
    force = torch.tensor(fv, dtype=torch.float64).reshape(3, 1, 1, 1)
    rate = torch.full((1, 1, 1), 1 / tau, dtype=torch.float64)
    source = _guo_correction_3d(*u, *force, rate, u.device).reshape(19)
    c = C.to(dtype=torch.float64)
    k = 1 - 0.5 / tau
    expected_first = k * force.flatten()
    expected_second = k * (
        torch.outer(u.flatten(), force.flatten())
        + torch.outer(force.flatten(), u.flatten())
    )
    assert source.dtype == torch.float64
    assert source.sum().abs().item() < 1e-16
    torch.testing.assert_close(c.T @ source, expected_first, rtol=0, atol=1e-16)
    torch.testing.assert_close(
        torch.einsum("ia,ib,i->ab", c, c, source),
        expected_second,
        rtol=0,
        atol=1e-16,
    )
