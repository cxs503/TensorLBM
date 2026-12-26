import pytest
import torch

from tensorlbm import d2q9, d3q19, d3q27, solver, solver3d


@pytest.mark.parametrize("q", [9, 19, 27])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_mrt(q, dtype):
    shape = (3, 5) if q == 9 else (2, 3, 5)
    f = (
        torch.rand((q, *shape), generator=torch.Generator().manual_seed(41), dtype=dtype) + 0.1
    ).requires_grad_()
    tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    nu = 1 / tau
    if q == 9:
        m, mi = solver._get_d2q9_mrt_matrices(f.device, dtype)
        feq = d2q9.equilibrium(*d2q9.macroscopic(f))
        rates = [0, 1.64, 1.54, 0, 1.7, 0, 1.7, nu, nu]
        actual = solver.collide_mrt(f, tau)
    elif q == 19:
        m, mi = solver3d._get_d3q19_mrt_matrices(f.device, dtype)
        feq = d3q19.equilibrium3d(*d3q19.macroscopic3d(f))
        rates = solver3d._mrt3d_s_vec(1.19, 1.4, 1.2, 1.19, nu, dtype=dtype, device=f.device)
        actual = solver3d.collide_mrt3d(f, tau)
    else:
        m, mi = d3q27._get_d3q27_mrt_matrices(f.device, dtype)
        feq = d3q27.equilibrium27(*d3q27.macroscopic27(f))
        rates = [0] * 4 + [1.19] + [nu] * 5 + [1.2] * 9 + [1.4] + [1.19] * 7
        actual = d3q27.collide_mrt27(f, tau)
    rates = torch.stack([torch.as_tensor(v, dtype=dtype) for v in rates])
    moments = m @ f.reshape(q, -1)
    expected = (mi @ (moments - rates[:, None] * (moments - m @ feq.reshape(q, -1)))).reshape_as(f)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a = torch.autograd.grad(actual.square().sum(), (f, tau))
    b = torch.autograd.grad(expected.square().sum(), (f, tau))
    tol = 3e-6 if dtype == torch.float32 else 1e-12
    for got, want in zip(a, b):
        torch.testing.assert_close(got, want, rtol=tol, atol=tol)


def test_mrt_field():
    f = torch.rand(9, 3, 5, dtype=torch.float64) + 0.1
    tau = torch.full((3, 5), 0.8, dtype=f.dtype, requires_grad=True)
    actual = solver.collide_mrt(f, 0.8, tau_field=tau)
    expected = solver.collide_mrt(f, 0.8)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.isfinite(torch.autograd.grad(actual.square().sum(), tau)[0]).all()
