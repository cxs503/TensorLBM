import torch

from tensorlbm.sc_d2q9_interface.sc_core import (
    SCConfig,
    collide_sc,
    compute_sc_force_mls,
    init_droplet,
    run_simulation,
)
from tensorlbm.sc_d2q9_interface.sc_core import (
    stream as sc_stream,
)
from tensorlbm.solver import advance_populations, collide_bgk, step_stream_collide, stream


def test_bgk_step():
    f = torch.rand((2, 9, 4, 5), dtype=torch.float64) + 0.1
    torch.testing.assert_close(
        step_stream_collide(f, 0.8), stream(collide_bgk(f, 0.8)), rtol=0, atol=0
    )


def test_sc_real_rollout():
    cfg = SCConfig(nx=20, ny=16, tau=1.0)
    state = init_droplet(cfg, R=4)
    expected = state.f.clone()
    for _ in range(5):
        fx, fy = compute_sc_force_mls(
            expected.sum(0), cfg.G, cfg.psi_fn, gradient_scheme=cfg.gradient_scheme
        )
        expected = sc_stream(collide_sc(expected, fx, fy, cfg.tau))
    actual = run_simulation(state, 5, sample_interval=1)
    torch.testing.assert_close(actual.f, expected, rtol=0, atol=0)
    assert actual.step == 5
    assert len(actual.mass_history) == 5


def test_real_boundary_composition():
    f = torch.rand((9, 4, 5), dtype=torch.float64) + 0.1
    mask = torch.zeros((4, 5), dtype=torch.bool)
    mask[0] = True
    opp = torch.tensor([0, 3, 4, 1, 2, 7, 8, 5, 6])
    post = collide_bgk(f, 0.8)
    actual = advance_populations(
        f,
        collision=lambda x: collide_bgk(x, 0.8),
        boundary=lambda streamed, p: torch.where(mask, p[opp], streamed),
    )
    torch.testing.assert_close(actual, sc_stream(post, mask), rtol=0, atol=0)
