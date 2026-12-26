import pytest
import torch

from tensorlbm import d3q19, d3q27


@pytest.mark.parametrize(
    "module,eq,macro",
    [
        (d3q19, d3q19.equilibrium3d, d3q19.macroscopic3d),
        (d3q27, d3q27.equilibrium27, d3q27.macroscopic27),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_3d(module, eq, macro, dtype):
    q = len(module.C)
    f = (
        torch.rand((q, 3, 4, 5), generator=torch.Generator().manual_seed(31), dtype=dtype) + 0.1
    ).requires_grad_()
    c = module.C.to(dtype=dtype) if q == 27 else module.C
    rho = f.sum(0)
    cx, cy, cz = (c[:, i].view(q, 1, 1, 1) for i in range(3))
    ux, uy, uz = ((f * v).sum(0) / rho.clamp_min(1e-12) for v in (cx, cy, cz))
    cu = cx * ux + cy * uy + cz * uz
    expected = (
        module.W_EXACT64.to(dtype).view(q, 1, 1, 1)
        * rho.unsqueeze(0)
        * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * (ux * ux + uy * uy + uz * uz).unsqueeze(0))
    )
    actual = eq(*macro(f))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a = torch.autograd.grad(actual.square().sum(), f)[0]
    b = torch.autograd.grad(expected.square().sum(), f)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    out = torch.empty_like(actual)
    assert eq(rho.detach(), ux.detach(), uy.detach(), uz.detach(), out=out) is out
    torch.testing.assert_close(out, expected.detach(), rtol=0, atol=0)
