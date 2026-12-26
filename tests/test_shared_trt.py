import pytest
import torch

from tensorlbm import d2q9, d3q19, d3q27, solver, solver3d


@pytest.mark.parametrize(
    "lat,macro,eq,collide,shape",
    [
        (d2q9, d2q9.macroscopic, d2q9.equilibrium, solver.collide_trt, (3, 5)),
        (d3q19, d3q19.macroscopic3d, d3q19.equilibrium3d, solver3d.collide_trt3d, (2, 3, 5)),
        (d3q27, d3q27.macroscopic27, d3q27.equilibrium27, d3q27.collide_trt27, (2, 3, 5)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_trt(lat, macro, eq, collide, shape, dtype):
    f = (
        torch.rand((len(lat.C), *shape), generator=torch.Generator().manual_seed(37), dtype=dtype)
        + 0.1
    ).requires_grad_()
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    magic = 3 / 16
    feq = eq(*macro(f))
    opp = lat.OPPOSITE
    minus = 0.5 + magic / (tau - 0.5)
    expected = (
        f
        - (0.5 * (f + f[opp]) - 0.5 * (feq + feq[opp])) / tau
        - (0.5 * (f - f[opp]) - 0.5 * (feq - feq[opp])) / minus
    )
    actual = collide(f, tau, magic)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a = torch.autograd.grad(actual.square().sum(), (f, tau))
    b = torch.autograd.grad(expected.square().sum(), (f, tau))
    for got, want in zip(a, b):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
