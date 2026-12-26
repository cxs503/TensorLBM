import pytest
import torch

from tensorlbm import les_bptt as les


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_les_shared_tables(dtype):
    c = torch.tensor(
        [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)], dtype=dtype
    )
    assert les.D2Q9_OPP.tolist() == [0, 3, 4, 1, 2, 7, 8, 5, 6]
    torch.testing.assert_close(les.D2Q9_C.to(dtype), c, rtol=0, atol=0)
    torch.testing.assert_close(
        les.D2Q9_W.to(dtype),
        torch.tensor([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=dtype),
        rtol=0,
        atol=0,
    )
    f = (
        torch.rand((2, 9, 4, 5), generator=torch.Generator().manual_seed(7), dtype=dtype) + 0.1
    ).requires_grad_()
    rho = f.sum(1, keepdim=True)
    vel = (f.unsqueeze(2) * c.view(1, 9, 2, 1, 1)).sum(1) / rho
    _, actual_rho, actual_vel = les.collide_les(f, les=False)
    torch.testing.assert_close(actual_rho, rho, rtol=0, atol=0)
    torch.testing.assert_close(actual_vel, vel, rtol=0, atol=0)
    a = torch.autograd.grad(actual_vel.square().sum(), f)[0]
    b = torch.autograd.grad(vel.square().sum(), f)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
