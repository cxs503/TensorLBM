"""FP64 pressure equilibrium: six moments, small pressure and analytic VJP."""

import pytest
import torch

from tensorlbm.phasefield.cac_h_population import get_stencil
from tensorlbm.phasefield.pf_pressure_evolution import (
    gbar_equilibrium_from_velocity,
)


@pytest.mark.parametrize("density", [1.0, 10.0, 100.0, 1000.0])
@pytest.mark.parametrize("pressure", [0.0, 1e-12, 1.0 / 3.0])
@pytest.mark.parametrize("speed", [0.0, 1e-8, 0.03])
def test_pressure_equilibrium_moments_and_vjp(density, pressure, speed):
    st = get_stencil("d2q9")
    scale = torch.linspace(0.8, 1.2, 15, dtype=torch.float64).reshape(3, 5)
    rho = (density * scale).requires_grad_()
    p = (pressure * scale).requires_grad_()
    ux = (speed * scale).requires_grad_()
    uy = (-0.7 * speed * scale).requires_grad_()
    f = gbar_equilibrium_from_velocity(st, (ux, uy), p, rho)
    cx, cy = st.C.to(torch.float64).T
    a = torch.stack((torch.ones_like(cx), cx, cy, cx**2, cx * cy, cy**2))
    target = torch.stack(
        (
            p,
            rho * ux / 3,
            rho * uy / 3,
            (p + rho * ux**2) / 3,
            rho * ux * uy / 3,
            (p + rho * uy**2) / 3,
        )
    )
    torch.testing.assert_close(torch.einsum("mq,qyx->myx", a, f), target, atol=1e-12, rtol=0)
    if speed == 0:
        torch.testing.assert_close(f.sum(0), p, atol=1e-30, rtol=1e-14)
    v = torch.cos(torch.arange(f.numel(), dtype=f.dtype).reshape(f.shape) * 0.37)
    grads = torch.autograd.grad((v * f).sum(), (p, rho, ux, uy))
    ref = [torch.zeros_like(rho) for _ in grads]
    with torch.no_grad():
        for i, (x, y) in enumerate(st.C.tolist()):
            d = x * ux + y * uy
            vw = v[i] * st.W[i]
            ref[0] += vw
            ref[1] += vw * (d + 1.5 * d * d - 0.5 * (ux**2 + uy**2))
            ref[2] += vw * rho * (x + 3 * d * x - ux)
            ref[3] += vw * rho * (y + 3 * d * y - uy)
    for actual, expected in zip(grads, ref, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
