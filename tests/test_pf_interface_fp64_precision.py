"""Pressure-interface source: independent directional forward and VJP reference."""

import pytest
import torch

from tensorlbm.phasefield.cac_h_population import get_stencil
from tensorlbm.phasefield.pf_pressure_evolution import (
    interface_term,
    interface_term_from_velocity,
    maxwellian,
)


@pytest.mark.parametrize("density", [1.0, 10.0, 100.0, 1000.0])
@pytest.mark.parametrize("speed", [0.0, 1e-18, 1e-12, 1e-4, 0.03])
@pytest.mark.parametrize("chemical", [0.0, 1e-18, 1e-4])
def test_interface_source_vjp(density, speed, chemical):
    st = get_stencil("d2q9")
    scale = torch.linspace(0.8, 1.2, 15, dtype=torch.float64).reshape(3, 5)
    ux = (speed * scale).requires_grad_()
    uy = (-2 * speed * scale).requires_grad_()
    mu = (chemical * scale).requires_grad_()
    gx = (0.03 * scale).requires_grad_()
    gy = (-0.02 * scale).requires_grad_()
    dphi = torch.stack(
        [scale * (0.03 * x - 0.02 * y + 0.001 * x**3 - 0.002 * y**3)
         for x, y in st.C.tolist()]
    ).requires_grad_()
    out = interface_term_from_velocity(st, dphi, mu, (ux, uy), (gx, gy), density, 1.0)
    v = torch.cos(torch.arange(out.numel(), dtype=out.dtype).reshape(out.shape) * 0.37)
    inputs = (ux, uy, mu, gx, gy, dphi)
    got = torch.autograd.grad((v * out).sum(), inputs)
    with torch.no_grad():
        ref = [torch.zeros_like(t) for t in inputs]
        expected = torch.zeros_like(out)
        k = (density - 1.0) / 3.0
        for i, (x, y) in enumerate(st.C.tolist()):
            w = st.W[i]
            d = x * ux + y * uy
            a = 3 * d + 4.5 * d**2 - 1.5 * (ux**2 + uy**2)
            b = dphi[i] - ux * gx - uy * gy
            coef = w * (k * a + mu * (1 + a))
            expected[i] = coef * b
            ref[0] += v[i] * (w * (k + mu) * ((3 + 9 * d) * x - 3 * ux) * b - coef * gx)
            ref[1] += v[i] * (w * (k + mu) * ((3 + 9 * d) * y - 3 * uy) * b - coef * gy)
            ref[2] += v[i] * w * (1 + a) * b
            ref[3] -= v[i] * coef * ux
            ref[4] -= v[i] * coef * uy
            ref[5][i] = v[i] * coef

        def error(actual, target):
            denom = target.abs().max().item()
            return (actual - target).abs().max().item() / (denom if denom else 1.0)

        assert error(out, expected) < 1e-12
        for actual, target in zip(got, ref, strict=True):
            assert error(actual, target) < 1e-12
        if density == 1000 and speed == 1e-18 and chemical == 0:
            gamma = maxwellian(st, (ux, uy), 2, dtype=ux.dtype, device=ux.device)
            old = interface_term(gamma, dphi, mu, (ux, uy), (gx, gy), density, 1.0, st)
            assert expected.abs().max() > 0
            assert error(old, expected) > 0.99
