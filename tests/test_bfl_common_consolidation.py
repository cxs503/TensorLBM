import pytest
import torch

from tensorlbm import d3q19, d3q27
from tensorlbm.bfl_common import (
    bfl_bounce_back_common,
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
    compute_q_sphere_common,
)
from tensorlbm.interpolated_bc_common import bouzidi_bounce_back_3d_common


@pytest.mark.parametrize("lattice,lat", [("D3Q19", d3q19), ("D3Q27", d3q27)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bfl_real_sphere(lattice, lat, dtype):
    mask, q = compute_q_sphere_common(
        9, 9, 9, 4.1, 4.2, 4.3, 2.3, torch.device("cpu"), lattice=lattice
    )
    q = q.to(dtype)
    f = torch.rand((len(lat.C), 9, 9, 9), generator=torch.Generator().manual_seed(9), dtype=dtype)
    post = f.clone().requires_grad_()
    dense = bfl_bounce_back_common(f, post, mask, q, lattice=lattice)
    directional = f
    for d in range(1, len(lat.C)):
        directional = bouzidi_bounce_back_3d_common(
            directional, post, mask[d], q[d], d, lattice=lattice
        )
    tol = 2e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(dense, directional, rtol=tol, atol=tol)
    a = torch.autograd.grad(dense.square().sum(), post)[0]
    b = torch.autograd.grad(directional.square().sum(), post)[0]
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)


@pytest.mark.parametrize("lattice,lat", [("D3Q19", d3q19), ("D3Q27", d3q27)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sparse_reflection_and_ledger(lattice, lat, dtype):
    mask, q = compute_q_sphere_common(
        9, 9, 9, 4.1, 4.2, 4.3, 2.3, torch.device("cpu"), lattice=lattice
    )
    links = bfl_boundary_link_indices(mask, q, lattice=lattice)
    f = torch.rand((len(lat.C), 9, 9, 9), generator=torch.Generator().manual_seed(13), dtype=dtype)
    post = f.clone().requires_grad_()
    corr = torch.full_like(f, 0.001)
    dense = bfl_bounce_back_common(f, post, mask, q, lattice=lattice, wall_correction=corr)
    sparse = bfl_bounce_back_sparse(f, post, links, wall_correction=corr)
    torch.testing.assert_close(sparse, dense, rtol=0, atol=0)
    force, n = bfl_force_ledger_sparse(f, post, links, wall_correction=corr)
    assert n == int(mask.sum())
    expected = torch.zeros(3, dtype=dtype)
    for d in range(1, len(lat.C)):
        active = mask[d]
        reflected = dense[lat.OPPOSITE[d]][active]
        expected += lat.C[d].to(dtype) * (post[d][active] + reflected).sum()
    tol = 1e-4 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(torch.stack(force), expected, rtol=tol, atol=tol)
