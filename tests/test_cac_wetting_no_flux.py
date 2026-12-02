"""Impermeable wetting walls: transport conservation and geometry regressions.

These tests establish discrete invariants and a short dynamic response.  The
quantitative contact-angle/capillary benchmark is a separate acceptance gate.
"""

from collections import deque

import pytest
import torch

from tensorlbm import cac_lbm2d as cac
from tensorlbm.d2q9 import OPPOSITE
from tensorlbm.wetting import ladder, metrics


@pytest.fixture(scope="module", autouse=True)
def single_thread_cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_sim(shape, mask=None, *, angle=60.0, axes="wp", closure="no_flux"):
    return cac.CAC2D(
        shape,
        rho_l=1.0,
        rho_g=0.1,
        mu_l=0.1,
        mu_g=0.01,
        sigma=0.02,
        width=4.0,
        mobility=0.05,
        axes=axes,
        wall_mask=mask,
        wall_phi_policy="contact",
        contact_angle_deg=angle,
        wall_contact_closure=closure,
        dtype=torch.float64,
    )


def test_float64_periodic_collision_has_no_weight_mass_source():
    """An exactly uniform bulk cannot gain phase at every BGK collision."""
    sim = make_sim((8, 9), axes="pp")
    sim.initialize(torch.ones(sim.shape, dtype=torch.float64))
    initial = sim.f.sum().item()
    for _ in range(40):
        sim.step()
    assert abs(sim.f.sum().item() - initial) < 2e-12


def test_link_bounce_conserves_arbitrary_populations_without_solid_reservoir():
    shape = (15, 18)
    mask = cac.solid_plate(shape, 2, "bottom") | cac.solid_plate(shape, 2, "top")
    mask[5:10, 7:10] = True
    sim = make_sim(shape, mask)
    sim.initialize(torch.full(shape, 0.4, dtype=torch.float64))
    rng = torch.Generator().manual_seed(12)
    sim.f = torch.rand(sim.f.shape, generator=rng, dtype=torch.float64)
    sim.g = torch.randn(sim.g.shape, generator=rng, dtype=torch.float64)
    # A solid is not a hidden population source, even if its storage is large.
    sim.f[:, mask] = 1.0e6
    sim.g[:, mask] = -1.0e6
    f0 = sim.f[:, ~mask].sum().item()
    g0 = sim.g[:, ~mask].sum().item()
    for _ in range(13):
        sim.stream()
        sim.apply_boundaries()
    assert sim.f[:, ~mask].sum().item() == pytest.approx(f0, rel=2e-15)
    assert sim.g[:, ~mask].sum().item() == pytest.approx(g0, abs=1e-12)
    assert sim.f[:, ~mask].abs().max().item() < 1.0


def test_single_cell_pore_reflects_each_population_on_same_time_step():
    mask = torch.ones((7, 7), dtype=torch.bool)
    mask[3, 3] = False
    sim = make_sim(mask.shape, mask, axes="ww")
    sim.initialize(torch.zeros(mask.shape, dtype=torch.float64))
    values = torch.arange(1.0, 10.0, dtype=torch.float64)
    sim.f[:, 3, 3] = values
    sim.g[:, 3, 3] = -values
    sim.stream()
    sim.apply_boundaries()
    assert torch.equal(sim.f[:, 3, 3], values[OPPOSITE])
    assert torch.equal(sim.g[:, 3, 3], -values[OPPOSITE])


def test_disconnected_pores_conserve_phase_separately_during_wetting():
    """A global rescaling could conserve total phase but fail this test."""
    shape = (34, 40)
    mask = cac.solid_plate(shape, 2, "bottom") | cac.solid_plate(shape, 2, "top")
    mask[:, :2] = True
    mask[:, -2:] = True
    mask[:, 19:21] = True
    sim = make_sim(shape, mask, axes="ww")
    phi = cac.init_phi_layers(shape, 4.0, y0=12.0, dtype=torch.float64)
    phi[:, 21:] = cac.init_phi_layers(shape, 4.0, y0=18.0, dtype=torch.float64)[:, 21:]
    sim.initialize(phi)
    left = sim.fluid_mask.clone()
    left[:, 19:] = False
    right = sim.fluid_mask & ~left
    initial = [sim.f.sum(0)[part].sum().item() for part in (left, right)]
    for _ in range(120):
        sim.step()
    assert torch.isfinite(sim.f).all() and torch.isfinite(sim.g).all()
    for part, before in zip((left, right), initial):
        assert sim.f.sum(0)[part].sum().item() == pytest.approx(before, rel=3e-13)


def test_macro_uses_current_wetting_ghost_without_mutating_populations():
    shape = (12, 14)
    mask = cac.solid_plate(shape, 2, "bottom") | cac.solid_plate(shape, 2, "top")
    sim = make_sim(shape, mask)
    phi = torch.full(shape, 0.4, dtype=torch.float64)
    sim.initialize(phi)
    sim.refresh_solid_ghosts()
    # Change the current state after the old cached ghost was prepared.
    phi[2] = 0.3
    phi[3] = 0.5
    zero = torch.zeros_like(phi)
    sim.f = cac.f_equilibrium(phi, (zero, zero), sim.wv, sim.cf)
    before = sim.f.clone()
    out = cac.macro(sim)
    # At a flat wall the isotropic stencil reduces to a centered derivative.
    ghost = 0.3 + 0.5 * 4.0 * 0.3 * 0.7 / 4.0
    assert out["grad"][1][2, 5].item() == pytest.approx((0.5 - ghost) / 2, abs=1e-14)
    assert torch.equal(before, sim.f)


def test_no_flux_rejects_undeclared_open_faces():
    with pytest.raises(ValueError, match="open pressure/velocity"):
        make_sim((12, 14), axes="wp")


def test_wetting_dynamics_changes_a_common_initial_drop_without_phase_loss():
    """Same 90-degree initial cap; different wall angles must move it differently."""
    shape = (48, 64)
    mask = cac.solid_plate(shape, 2, "bottom") | cac.solid_plate(shape, 2, "top")
    initial = cac.init_phi_droplet(shape, 12.0, 4.0, center=(1.5, 32), dtype=torch.float64)
    measured = []
    for angle in (60.0, 120.0):
        sim = make_sim(shape, mask, angle=angle)
        sim.initialize(initial)
        m0 = sim.f.sum(0)[sim.fluid_mask].sum().item()
        for _ in range(250):
            sim.step()
        result = cac.macro(sim)
        assert torch.isfinite(sim.f).all() and torch.isfinite(sim.g).all()
        assert result["phi"][sim.fluid_mask].sum().item() == pytest.approx(m0, rel=3e-13)
        measured.append(metrics.contact_angle_circle_fit(result["phi"].numpy(), 1.5)["theta_deg"])
    assert measured[0] < 85.0 < 95.0 < measured[1]


def _connected(mask, start, target):
    queue, seen = deque([start]), {start}
    while queue:
        y, x = queue.popleft()
        if (y, x) == target:
            return True
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            point = yy, xx = y + dy, x + dx
            if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1]:
                if not bool(mask[yy, xx]) and point not in seen:
                    seen.add(point)
                    queue.append(point)
    return False


def test_jurin_gas_connects_over_baffle_and_closed_legacy_does_not():
    shape = (64, 48)
    for headspace, expected in ((8, True), (0, False)):
        mask, left, right, top = ladder.jurin_geometry(
            shape, gap=12, baffle=2, pool=12, headspace=headspace
        )
        assert mask[4:12, left : left + 2].all()  # plate foot is submerged
        assert not mask[2:4, left : left + 2].any()  # pool connects below the plates
        mask[:16] = True  # exclude the liquid pool from the gas path
        assert _connected(mask, (18, (left + right) // 2), (18, 4)) is expected
        if headspace:
            assert not mask[top : shape[0] - 2, left : right + 2].any()


def test_jurin_records_actual_inputs_exact_steps_and_phase_budget():
    result = ladder.jurin(
        shape=(48, 48),
        gap=12,
        pool=12,
        gravity=4e-4,
        steps=3,
        sample_every=2,
        mu_l=0.07,
        mu_g=0.007,
    )
    assert [item["step"] for item in result["traj"]] == [2, 3]
    assert result["gas_headspace_connected"]
    assert not result["reference_geometry_applicable"]
    assert not result["infinite_reservoir_reference_applicable"]
    assert result["inputs"]["periodic_reservoir_gap"] == 32
    assert result["inputs"]["mu_l"] == 0.07
    assert result["inputs"]["mu_g"] == 0.007
    assert result["inputs"]["dtype"] == "float64"
    assert result["inputs"]["wall_contact_closure"] == "no_flux"
    assert all("phi_integral_fluid" in item for item in result["traj"])
    assert abs(result["mass_drift_rel"]) < 1e-12
    with pytest.raises(ValueError, match="too short"):
        ladder.jurin(shape=(48, 48), gap=12, pool=12, gravity=1e-5, steps=1)
    with pytest.raises(ValueError, match="seals the gas"):
        ladder.jurin(shape=(48, 48), gap=12, pool=12, headspace=0, steps=1)
