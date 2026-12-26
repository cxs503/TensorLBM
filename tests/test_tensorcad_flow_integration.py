"""Short real flow integration regression, not a converged drag benchmark."""

import pytest
import torch

from tensorlbm.boundaries import far_field_bc_2d
from tensorlbm.d2q9 import C, equilibrium
from tensorlbm.external_geometry import apply_external_bfl
from tensorlbm.interpolated_bc import compute_q_circle
from tensorlbm.solver import collide_bgk, stream

circle = pytest.importorskip("tensorcad.neural.circle_lattice")


def test_short_circle_flow_equivalence():
    nx, ny = 48, 32
    dtype = torch.float64
    center = torch.tensor([12.2, 16.1], dtype=dtype)
    radius = torch.tensor(4.35, dtype=dtype)
    mask, q = circle.circle_links(nx, ny, C, center, radius)
    native_mask, native_q = compute_q_circle(nx, ny, 12.2, 16.1, 4.35, torch.device("cpu"))
    assert torch.equal(mask, native_mask)
    torch.testing.assert_close(q[mask], native_q[mask].to(dtype), atol=1e-7, rtol=1e-7)
    y, x = torch.meshgrid(
        torch.arange(ny, dtype=dtype), torch.arange(nx, dtype=dtype), indexing="ij"
    )
    solid = (x - center[0]).square() + (y - center[1]).square() <= radius.square()
    rho = torch.ones_like(x)
    zero = torch.zeros_like(x)
    rest = equilibrium(rho, zero, zero)
    initial = equilibrium(rho, torch.where(solid, zero, torch.full_like(x, 0.04)), zero)

    def run(link_q):
        f = initial.clone()
        for _ in range(20):
            f = torch.where(solid[None], rest, f)
            post = collide_bgk(f, 0.56)
            streamed = far_field_bc_2d(stream(post), u_in=0.04)
            f = apply_external_bfl(streamed, post, mask, link_q)
        return f

    external = run(q)
    native = run(native_q.to(dtype))
    assert torch.isfinite(external).all()
    assert not torch.equal(external, initial)
    torch.testing.assert_close(external, native, atol=2e-7, rtol=2e-6)
