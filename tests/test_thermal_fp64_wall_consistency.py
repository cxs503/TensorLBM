"""Independent FP64 D2Q5 equilibrium, conduction and wall flux contracts."""

import math

import pytest
import torch

from tensorlbm.thermal import (
    W5,
    W_D2Q5,
    apply_temperature_boundaries,
    temperature_collision,
    temperature_equilibrium,
    temperature_stream,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_thermal_moments(dtype):
    t = torch.tensor([[0.7, 1.25, 2.1]], dtype=dtype)
    ux = torch.tensor([[0.0, 0.0625, -0.125]], dtype=dtype)
    uy = torch.tensor([[0.0, -0.03125, 0.0625]], dtype=dtype)
    g = temperature_equilibrium(t, ux, uy)
    assert g.dtype == dtype
    if dtype == torch.float32:
        cu = torch.stack((torch.zeros_like(ux), ux, -ux, uy, -uy))
        assert torch.equal(g, W5.view(5, 1, 1) * t * (1 + 3 * cu))
        assert W_D2Q5 is W5
    else:
        torch.testing.assert_close(g.sum(0), t, atol=1e-14, rtol=0)
        torch.testing.assert_close(g[1] - g[2], t * ux, atol=1e-14, rtol=0)
        torch.testing.assert_close(g[3] - g[4], t * uy, atol=1e-14, rtol=0)


@pytest.mark.parametrize("tau", [0.7, 1.0, 1.4])
@pytest.mark.parametrize("nx", [9, 17])
def test_analytic_steady_conduction_flux(tau, nx):
    t = torch.linspace(1.0, 0.0, nx, dtype=torch.float64).repeat(4, 1)
    u = torch.zeros_like(t)
    slope = -1.0 / (nx - 1)
    w = torch.tensor([1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6], dtype=t.dtype).view(5, 1, 1)
    cx = torch.tensor([0, 1, -1, 0, 0], dtype=t.dtype).view(5, 1, 1)
    g = w * (t - tau * cx * slope)
    g[:, :, 0] = w[:, :, 0] * t[:, 0]
    g[:, :, -1] = w[:, :, 0] * t[:, -1]
    g[1, :, 0] -= tau * slope / 6
    g[0, :, 0] += tau * slope / 6
    g[2, :, -1] += tau * slope / 6
    g[0, :, -1] -= tau * slope / 6
    initial = g.clone()
    for _ in range(200):
        post = temperature_collision(g, tau, u, u)
        flux = post[1, :, :-1] - post[2, :, 1:]
        g = apply_temperature_boundaries(temperature_stream(post), 1.0, 0.0)
        torch.testing.assert_close(
            flux, torch.full_like(flux, -(tau - 0.5) * slope / 3), atol=1e-13, rtol=0
        )
    torch.testing.assert_close(g, initial, atol=1e-12, rtol=0)
    torch.testing.assert_close(g.sum(0), t, atol=1e-12, rtol=0)
    for nu in (
        (g.sum(0)[:, 0] - g.sum(0)[:, 1]) * (nx - 1),
        (g.sum(0)[:, -2] - g.sum(0)[:, -1]) * (nx - 1),
    ):
        torch.testing.assert_close(nu, torch.ones_like(nu), atol=1e-11, rtol=0)


def test_periodic_diffusion_second_order():
    errors = []
    tau = 0.7
    for nx in (16, 32, 64):
        k = 2 * math.pi / nx
        steps = nx * nx // 2
        t = torch.cos(k * torch.arange(nx, dtype=torch.float64)).repeat(3, 1)
        u = torch.zeros_like(t)
        g = temperature_equilibrium(t, u, u)
        for _ in range(steps):
            g = temperature_stream(temperature_collision(g, tau, u, u))
        ref = t * math.exp(-(tau - 0.5) / 3 * k * k * steps)
        errors.append(float((g.sum(0) - ref).abs().max()))
        assert abs(float(g.sum() - t.sum())) < 1e-11
    assert errors[-1] < 5e-4
    assert all(3.8 < a / b < 4.2 for a, b in zip(errors[:-1], errors[1:], strict=True))
