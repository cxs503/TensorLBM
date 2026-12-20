import torch
from tensorlbm.d3q19 import C, equilibrium3d

from tensorlbm.rti3d_dsm import MOMENTUM, RTI3D, SHEAR, RTI3DConfig


def solver(**kw):
    torch.set_num_threads(2)
    return RTI3D(RTI3DConfig(nl=3, **kw))


def test_basis_and_moment_guo():
    s = solver()
    assert torch.allclose(s.m @ s.mi, torch.eye(19, dtype=s.dtype), atol=1e-14)
    assert SHEAR == (9, 11, 13, 14, 15)
    assert torch.equal(s.m[list(MOMENTUM)], C.T.to(s.dtype))
    f = s.initial()
    rho, F, u = s.macros(f)
    post = s.collision(f, rho, F, u, torch.zeros_like(rho[0]))
    torch.testing.assert_close(post.sum(1), rho, rtol=0, atol=2e-15)
    dj = torch.einsum("qi,kqzyx->kizyx", s.c, post - f)
    torch.testing.assert_close(dj, F, rtol=0, atol=2e-15)


def test_sealed_stream_conservation_no_wrap():
    s = solver(horizontal_walls=True)
    f = torch.rand((2, 19, *s.cfg.shape), dtype=s.dtype)
    g = s.stream(f)
    torch.testing.assert_close(g.sum((1, 2, 3, 4)), f.sum((1, 2, 3, 4)))
    # +z population at upper wall goes to its opposite at that same cell.
    f.zero_()
    f[0, 5, -1, 2, 2] = 1
    g = s.stream(f)
    assert g[0, 6, -1, 2, 2] == 1 and g.sum() == 1
    # Diagonal neighbor at two boundaries mirrors x,z independently.
    field = torch.arange(s.cfg.shape[0] * s.cfg.shape[1] * s.cfg.shape[2]).reshape(s.cfg.shape)
    n = s.neighbor(field, (1, 0, 1))
    assert n[-1, 1, 0] == field[-1, 1, 1]
    assert n[-1, 1, -1] == field[-1, 1, -1]


def test_uniform_force_zero_and_dsm_zero():
    s = solver(gravity_factor=0)
    rho = torch.ones((2, *s.cfg.shape), dtype=s.dtype)
    assert s.sc_force(rho).abs().max() < 1e-15
    u = torch.zeros((3, *s.cfg.shape), dtype=s.dtype)
    c, n = s.dsm(u, torch.zeros_like(rho[0]))
    assert c == 0 and n.max() == 0
    f = torch.stack([equilibrium3d(r, *u) for r in rho])
    torch.testing.assert_close(s.step(f), f, rtol=0, atol=2e-15)


def test_paper_scale_and_dynamic_damping():
    s = solver()
    cfg = s.cfg
    assert abs(cfg.u_star**2 / cfg.shape[-1] - cfg.g) < 1e-15
    assert abs(cfg.u_star * cfg.shape[-1] / cfg.nu - cfg.re) < 1e-12
    torch.manual_seed(21)
    u = torch.randn((3, *cfg.shape), dtype=s.dtype) * 0.01
    c, n = s.dsm(u, torch.ones(cfg.shape, dtype=s.dtype))
    c2, n2 = s.dsm(u, torch.zeros(cfg.shape, dtype=s.dtype))
    assert c >= 0
    torch.testing.assert_close(c, c2)
    torch.testing.assert_close(n2, n * torch.exp(torch.tensor(-1 / cfg.eta**2, dtype=s.dtype)))


def test_small_rti_conserves_components():
    s = solver()
    f = s.initial()
    mass = f.sum((1, 2, 3, 4))
    for _ in range(5):
        f = s.step(f)
    assert torch.isfinite(f).all()
    torch.testing.assert_close(f.sum((1, 2, 3, 4)), mass, rtol=1e-12, atol=1e-12)


def test_initial_force_corrected_velocity():
    s = solver(force_corrected_rest=True)
    _, _, u = s.macros(s.initial())
    assert u.abs().max() < 1e-14
