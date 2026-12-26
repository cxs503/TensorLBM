import pytest
import torch

from tensorlbm.d3q27 import collide_mrt27
from tensorlbm.solver import collide_mrt
from tensorlbm.solver3d import collide_mrt3d_fused


@pytest.mark.parametrize(
    "q,shape,collision", [(9, (4, 5), collide_mrt), (27, (3, 4, 5), collide_mrt27)]
)
def test_dispatch(q, shape, collision):
    torch.manual_seed(8)
    f = (torch.rand(q, *shape, dtype=torch.float64) * 0.01 + 0.03).requires_grad_()
    tau = torch.tensor(0.8, dtype=f.dtype, requires_grad=True)
    a = collision(f, tau)
    b = collision(f, tau, fused=True)
    torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)
    probe = torch.randn_like(f)
    for x, y in zip(
        torch.autograd.grad((a * probe).sum(), (f, tau)),
        torch.autograd.grad((b * probe).sum(), (f, tau)),
    ):
        torch.testing.assert_close(x, y, rtol=1e-9, atol=1e-9)


def test_repeated_tensor_tau_graph():
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    f = torch.rand(19, 3, 4, 5, dtype=torch.float64) * 0.01 + 0.03
    probe = torch.randn_like(f)
    for _ in range(2):
        out = collide_mrt3d_fused(f, tau)
        (grad,) = torch.autograd.grad((out * probe).sum(), tau)
        assert torch.isfinite(grad)
