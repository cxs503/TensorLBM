import pytest
import torch

from examples.adnum_c13 import circle, couette, rel
from tensorlbm.boundary.bfl_linearization import BFLLinearization, rollout, stream
from tensorlbm.boundary.interpolated_bounce_back import interpolated_bounce_back_2d

D = torch.float64


@pytest.mark.parametrize("n", [16, 32, 64])
def test_original_value_and_cut_derivatives(n):
    op, f, s, w = circle(n)
    g = torch.Generator().manual_seed(12)
    b = f + 0.001 * torch.randn(f.shape, dtype=D, generator=g)
    a = stream(b)
    w += 0.001 * torch.randn(w.shape, dtype=D, generator=g)
    args = (a, b, s, w)
    d = tuple(0.01 * torch.randn(x.shape, dtype=D, generator=g) for x in args)

    def orig(a, b, s, w):
        return interpolated_bounce_back_2d(a, b, s, op.solid, wall_velocity=w)

    torch.testing.assert_close(op.value(*args), orig(*args), rtol=1e-13, atol=1e-15)
    ref = op.action(*args, *d)
    for mode in ("fd", "ad"):
        v = op.action(*args, *d, backend=mode)
        assert rel(v.flatten()[op.target], ref.flatten()[op.target]) < 1e-7
    eps = 1e-6
    fd = (
        orig(*(x + eps * y for x, y in zip(args, d)))
        - orig(*(x - eps * y for x, y in zip(args, d)))
    ) / (2 * eps)
    assert rel(fd.flatten()[op.target], ref.flatten()[op.target]) < 1e-7
    # Independent reverse-mode dot identity.
    params = tuple(x.clone().requires_grad_() for x in args)
    weight = torch.randn(f.shape, dtype=D, generator=g)
    gradients = torch.autograd.grad((op._value(*params) * weight).sum(), params)
    lhs = (ref * weight).sum()
    rhs = sum((x * y).sum() for x, y in zip(gradients, d))
    torch.testing.assert_close(lhs, rhs, atol=1e-10, rtol=1e-10)


def test_halfway_kink_and_topology():
    y = torch.arange(8, dtype=D) - 1.5
    s = torch.minimum(y, 4.0 - y)[:, None].expand(-1, 4).clone()
    op = BFLLinearization(s < 0)
    g = torch.Generator().manual_seed(4)
    a = torch.rand((9, *s.shape), dtype=D, generator=g)
    b = torch.rand(a.shape, dtype=D, generator=g)
    w = torch.zeros((*s.shape, 2), dtype=D)
    ds = torch.ones_like(s)
    dirs = (torch.zeros_like(a), torch.zeros_like(b), ds, torch.zeros_like(w))
    lo = op.action(a, b, s, w, *dirs)
    ad = op.action(a, b, s, w, *dirs, backend="ad")
    torch.testing.assert_close(lo, ad, atol=1e-14, rtol=1e-14)
    h = 1e-7
    base = op.value(a, b, s, w)
    left = (base - op.value(a, b, s - h * ds, w)) / h
    right = (op.value(a, b, s + h * ds, w) - base) / h
    assert rel(left, lo) < 1e-7 and float((left - right).norm()) > 0.01
    with pytest.raises(ValueError, match="regime"):
        op.action(a, b, s, w, *dirs, backend="fd")
    with pytest.raises(ValueError, match="topology"):
        op.value(a, b, s + 1.0, w)


def test_fallback_and_clipping():
    for isolated in (True, False):
        s = torch.full((6, 6), -1.0, dtype=D)
        s[2, 2] = 0.01
        if not isolated:
            s[2:4, :] = 0.01
        op = BFLLinearization(s < 0)
        a = torch.rand((9, *s.shape), dtype=D, generator=torch.Generator().manual_seed(5))
        w = torch.zeros((*s.shape, 2), dtype=D)
        # Every q is below the clip threshold or uses half-way fallback.
        dirs = (torch.zeros_like(a), torch.zeros_like(a), torch.ones_like(s), torch.zeros_like(w))
        for mode in ("analytic", "ad", "fd"):
            val = op.action(a, a, s, w, *dirs, backend=mode)
            assert float(val.abs().max()) < 1e-10


@pytest.mark.parametrize("n", [16, 32, 64])
def test_radius_trajectory(n):
    op, f, s, w = circle(n)
    d = (torch.zeros_like(f), -torch.ones_like(s), torch.zeros_like(w))
    a, b = rollout(op, f, s, w, 12, direction=d)
    for mode in ("fd", "ad"):
        x, y = rollout(op, f, s, w, 12, direction=d, backend=mode)
        torch.testing.assert_close(a, x, atol=1e-13, rtol=1e-13)
        assert rel(y, b) < 1e-6


@pytest.mark.parametrize("delta", [0.3, 0.7])
def test_couette_wall_sensitivity(delta):
    row = couette(delta)
    assert max(row["velocity_error"], row["velocity_derivative_error"]) < 0.002


def test_no_ad_and_constant_sdf_regions(monkeypatch):
    import tensorlbm.boundary.bfl_linearization as mod

    s = torch.full((6, 6), -1.0, dtype=D)
    s[2:4, :] = 0.2
    op = BFLLinearization(s < 0)
    a = torch.rand((9, *s.shape), dtype=D, generator=torch.Generator().manual_seed(5))
    w = torch.zeros((*s.shape, 2), dtype=D)
    d = (torch.zeros_like(a), torch.zeros_like(a), torch.ones_like(s), torch.zeros_like(w))
    assert torch.isfinite(op.action(a, a, s, w, *d, backend="ad")).all()

    def forbidden(*args, **kw):
        raise AssertionError("AD called")

    monkeypatch.setattr(mod, "jvp", forbidden)
    op.action(a, a, s, w, *d)
    op.action(a, a, s, w, *d, backend="fd")
    op, f, s, w = circle(16)
    rollout(op, f, s, w, 2, direction=(f * 0, s * 0, w * 0))
