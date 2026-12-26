import pytest
import torch

from tensorlbm import d3q19, d3q27, solver3d


@pytest.mark.parametrize(
    "lat,eq,macro,collide,stream",
    [
        (
            d3q19,
            d3q19.equilibrium3d,
            d3q19.macroscopic3d,
            solver3d.collide_bgk3d,
            solver3d.stream3d_roll,
        ),
        (d3q27, d3q27.equilibrium27, d3q27.macroscopic27, d3q27.collide_bgk27, d3q27.stream27_roll),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_step(lat, eq, macro, collide, stream, dtype):
    f = (
        torch.rand((len(lat.C), 2, 3, 5), generator=torch.Generator().manual_seed(19), dtype=dtype)
        + 0.1
    ).requires_grad_()
    tau = 0.9
    post = f - (f - eq(*macro(f))) / tau
    expected = torch.stack(
        [torch.roll(post[q], (z, y, x), (0, 1, 2)) for q, (x, y, z) in enumerate(lat.C.tolist())]
    )
    actual = stream(collide(f, tau))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a = torch.autograd.grad(actual.square().sum(), f)[0]
    b = torch.autograd.grad(expected.square().sum(), f)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
