import math

import numpy as np
import pytest
import torch

from tensorlbm.stability import von_neumann as vn
from tensorlbm.stability.collision_linearization import collision_jacobian_batch, collision_map


@pytest.mark.parametrize("kind", ["bgk", "mrt"])
@pytest.mark.parametrize("tau", [0.55, 0.8, 1.2])
def test_matched_jacobians(kind, tau):
    c = vn.Collision(kind, tau)
    rng = np.random.default_rng(42)
    f = torch.tensor(
        vn.equilibrium(
            np.ones(12), rng.uniform(-0.09, 0.09, 12), rng.uniform(-0.09, 0.09, 12)
        ).T.copy(),
        dtype=torch.float64,
    )
    f += 0.001 * torch.randn(f.shape, generator=torch.Generator().manual_seed(1), dtype=f.dtype)
    op = torch.tensor(c.operator_matrix(), dtype=f.dtype)
    a = collision_jacobian_batch(f, op)
    b = collision_jacobian_batch(f, op, backend="ad")
    d = collision_jacobian_batch(f, op, backend="finite_difference")
    torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(a, d, atol=1e-8, rtol=1e-8)
    moments = f.new_tensor(np.vstack((np.ones(9), vn.CX, vn.CY)))
    torch.testing.assert_close(moments @ a, moments.expand(12, -1, -1), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        collision_map(f, op) @ moments.T, f @ moments.T, atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(collision_jacobian_batch(f, op, backend="ad", chunk_size=5), b)


@pytest.mark.parametrize("kind", ["bgk", "mrt"])
def test_spectrum_backend(kind):
    c = vn.Collision(kind, 0.8)
    u = (0.11, 0.0)
    k = np.linspace(0, math.pi, 9)
    ref = vn.lambda_max_grid(c, k, k, u)
    for backend in ("ad", "finite_difference"):
        got = vn.lambda_max_grid(c, k, k, u, derivative_backend=backend)
        np.testing.assert_allclose(got, ref, atol=1e-8, rtol=1e-8)
        r = vn.spectral_radius(c, u, n_theta=9, derivative_backend=backend)
        assert abs(r["lambda_max"] - ref.max()) < 1e-8


def test_invalid_inputs_and_no_ad(monkeypatch):
    import tensorlbm.stability.collision_linearization as lin

    def forbidden(*args, **kwargs):
        raise AssertionError("AD unexpectedly called")

    monkeypatch.setattr(lin, "jacrev", forbidden)
    monkeypatch.setattr(lin, "vmap", forbidden)
    op = torch.eye(9, dtype=torch.float64)
    f = torch.full((9,), 1 / 9, dtype=op.dtype)
    for backend in ("analytic", "finite_difference"):
        assert collision_jacobian_batch(f, op, backend=backend).shape == (9, 9)
    with pytest.raises(ValueError, match="density clamp"):
        collision_jacobian_batch(torch.zeros_like(f), op, backend="ad")
    with pytest.raises(ValueError, match="unknown"):
        collision_jacobian_batch(f, op, backend="other")
    with pytest.raises(ValueError, match="crosses"):
        collision_jacobian_batch(f, op, backend="finite_difference", fd_step=2.0)
