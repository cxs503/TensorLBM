import pytest
import torch

from tensorlbm._collision_primitives import mrt_relax, mrt_relax_fused, mrt_relaxation_matrix


@pytest.mark.parametrize("q", [9, 19, 27])
def test_fused_mrt(q):
    if q == 9:
        from tensorlbm.solver import _get_d2q9_mrt_matrices as matrices
    elif q == 19:
        from tensorlbm.solver3d import _get_d3q19_mrt_matrices as matrices
    else:
        from tensorlbm.d3q27 import _get_d3q27_mrt_matrices as matrices
    m, mi = matrices(torch.device("cpu"), torch.float64)
    torch.manual_seed(3)
    f = torch.rand(q, 4, 5, dtype=torch.float64, requires_grad=True)
    eq = torch.rand_like(f)
    rates = torch.linspace(0.1, 1.8, q, dtype=f.dtype, requires_grad=True)
    ref = mrt_relax(f, eq, m, mi, rates[:, None])
    got = mrt_relax_fused(f, eq, mrt_relaxation_matrix(m, mi, rates))
    torch.testing.assert_close(got, ref, rtol=1e-10, atol=1e-10)
    probe = torch.randn_like(f)
    for a, b in zip(
        torch.autograd.grad((got * probe).sum(), (f, rates)),
        torch.autograd.grad((ref * probe).sum(), (f, rates)),
    ):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError):
        mrt_relaxation_matrix(m, mi, rates[:, None].expand(q, 20))
