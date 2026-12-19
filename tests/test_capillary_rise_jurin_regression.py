"""Regression: 2D CAC capillary rise (Jurin) is stable and rising.

Round 1 (m33275) ran the case on the D3Q19 CAC solver with
``wall_phi_policy="freeze"`` and the run diverged to NaN within a few
thousand steps: the freeze policy pins the ghost phase field to the initial
interface, which becomes a standing mass source once gravity moves the
interface.  The case was re-implemented on the D2Q9 CAC solver
(:mod:`tensorlbm.cac_lbm2d`) with the geometric Young-condition ghost
(``wall_phi_policy="contact"``) and the mass-conserving
``wall_contact_closure="no_flux"``.

These tests pin the invariants that the divergent route violated:

* the phase field stays finite (no NaN/Inf) over a short rise;
* the fluid phase integral is conserved (the no-flux closure is
  impermeable);
* the channel meniscus actually rises above the reservoir (the capillary
  drive is present for a wetting wall, theta < 90 deg);
* a neutral wall (theta = 90 deg) produces no net capillary drive, i.e. the
  rise stays near zero (negative control: the geometric ghost must not leak
  a spurious drive into the streamwise direction).

All CPU, float64, small grids, short step counts.
"""

from __future__ import annotations

import torch

from tensorlbm import cac_lbm2d as cac
from tensorlbm.wetting import metrics as M


def _build(shape, gap, baffle, pool, headspace, immersion, thickness=2):
    ny, nx = shape
    x_c = nx // 2
    x_left = x_c - gap // 2 - baffle
    x_right = x_c + (gap - gap // 2)
    baffle_bottom = pool - immersion
    baffle_top = ny - thickness - headspace
    mask = cac.solid_plate(shape, thickness, "bottom") | cac.solid_plate(shape, thickness, "top")
    mask[baffle_bottom:baffle_top, x_left : x_left + baffle] = True
    mask[baffle_bottom:baffle_top, x_right : x_right + baffle] = True
    return mask, x_left, x_right


def _make_sim(
    shape,
    gap,
    baffle,
    pool,
    headspace,
    immersion,
    theta_deg,
    sigma=0.02,
    gravity=1e-4,
    dtype=torch.float64,
):
    mask, x_left, x_right = _build(shape, gap, baffle, pool, headspace, immersion)
    sim = cac.CAC2D(
        shape,
        rho_l=1.05,
        rho_g=0.05,
        mu_l=0.05,
        mu_g=0.005,
        sigma=sigma,
        width=4.0,
        mobility=0.05,
        gravity=(0.0, -gravity),
        gravity_mode="rho",
        axes="wp",
        wall_mask=mask,
        wall_phi_policy="contact",
        contact_angle_deg=theta_deg,
        wall_contact_closure="no_flux",
        dtype=dtype,
    )
    sim.initialize(cac.init_phi_layers(shape, 4.0, y0=float(pool), dtype=dtype))
    ch_lo, ch_hi = x_left + baffle + 1, x_right - 1
    res_lo, res_hi = 4, x_left - 2
    return sim, ch_lo, ch_hi, res_lo, res_hi


def _rise(sim, ch_lo, ch_hi, res_lo, res_hi):
    phi = sim.f.sum(dim=0).numpy()
    h_ch, _ = M.meniscus_height(phi, ch_lo, ch_hi)
    h_res, _ = M.meniscus_height(phi, res_lo, res_hi)
    return h_ch - h_res


def test_wetting_wall_rise_is_finite_and_rising():
    """A wetting wall (theta=0) drives a finite, rising meniscus."""
    shape = (64, 40)
    sim, ch_lo, ch_hi, res_lo, res_hi = _make_sim(
        shape, gap=8, baffle=2, pool=12, headspace=8, immersion=6, theta_deg=0.0
    )
    mass0 = float(sim.f.sum(dim=0)[sim.fluid_mask].sum())
    h0 = _rise(sim, ch_lo, ch_hi, res_lo, res_hi)
    for _ in range(400):
        sim.step()
    # 1) no NaN/Inf anywhere in the phase populations
    assert torch.isfinite(sim.f).all(), "phase populations diverged (NaN/Inf)"
    assert torch.isfinite(sim.g).all(), "hydro populations diverged (NaN/Inf)"
    # 2) fluid phase integral conserved (no-flux closure is impermeable)
    mass1 = float(sim.f.sum(dim=0)[sim.fluid_mask].sum())
    assert abs(mass1 - mass0) / mass0 < 1e-9, "fluid phase not conserved"
    # 3) the meniscus rose above its initial height (capillary drive present)
    h1 = _rise(sim, ch_lo, ch_hi, res_lo, res_hi)
    assert h1 > h0 + 1.0, f"no capillary rise: h0={h0:.3f} h1={h1:.3f}"


def test_neutral_wall_has_no_spurious_drive():
    """Negative control: a neutral wall (theta=90) must not leak a spurious
    streamwise drive (the historical bug produced h~9 in a neutral channel)."""
    shape = (64, 40)
    sim, ch_lo, ch_hi, res_lo, res_hi = _make_sim(
        shape, gap=8, baffle=2, pool=12, headspace=8, immersion=6, theta_deg=90.0
    )
    for _ in range(400):
        sim.step()
    assert torch.isfinite(sim.f).all(), "neutral-wall run diverged"
    h = _rise(sim, ch_lo, ch_hi, res_lo, res_hi)
    # analytic rise for theta=90 is exactly zero; allow a small numerical band
    assert abs(h) < 3.0, f"spurious drive in neutral wall: h={h:.3f}"


def test_jurin_scaling_with_angle():
    """The measured rise must scale with cos(theta): a wetting wall (0 deg)
    rises more than a partially wetting wall (60 deg) over the same steps."""
    shape = (64, 40)
    rises = {}
    for theta in (0.0, 60.0):
        sim, ch_lo, ch_hi, res_lo, res_hi = _make_sim(
            shape, gap=8, baffle=2, pool=12, headspace=8, immersion=6, theta_deg=theta
        )
        for _ in range(300):
            sim.step()
        assert torch.isfinite(sim.f).all()
        rises[theta] = _rise(sim, ch_lo, ch_hi, res_lo, res_hi)
    # cos(0)=1 > cos(60)=0.5, so the 0-deg rise must exceed the 60-deg rise
    assert rises[0.0] > rises[60.0], (
        f"cos(theta) scaling violated: h(0)={rises[0.0]:.3f} h(60)={rises[60.0]:.3f}"
    )


def test_rise_speed_improvement_with_lower_viscosity():
    """Round-3 fix: lowering the liquid viscosity (mu_l 0.05 -> 0.01) removes
    the round-2 divergence (step 11400) and speeds the rise ~2x.  This test
    pins the rise-speed improvement: with mu_l=0.01 the meniscus must advance
    well past the round-2 value at the same step.  (The rise still does not
    reach the Jurin equilibrium h_eq=50 within 20000 steps -- see verdict.json
    -- but the speed improvement is a real, measurable fix.)

    Predeclared threshold: h(1000) > 20 with mu_l=0.01.  Round 2 (mu_l=0.05)
    gave h(1000)=12.15, so this fails before the fix and passes after.
    """
    shape = (128, 64)
    sim, ch_lo, ch_hi, res_lo, res_hi = _make_sim(
        shape, gap=8, baffle=2, pool=20, headspace=8, immersion=8, theta_deg=0.0
    )
    # _make_sim uses mu_l=0.05 by default; override to the case value (0.01).
    sim.mu_l = 0.01
    sim.mu_g = 0.005
    # Rebuild the viscosity-dependent relaxation from the new mu_l.
    sim.initialize(cac.init_phi_layers(shape, 4.0, y0=20.0, dtype=torch.float64))
    for _ in range(1000):
        sim.step()
    assert torch.isfinite(sim.f).all(), "phase populations diverged (NaN/Inf)"
    h1 = _rise(sim, ch_lo, ch_hi, res_lo, res_hi)
    # Predeclared threshold: h(1000) must exceed 20 with mu_l=0.01.
    # Round 2 (mu_l=0.05) gave h(1000)=12.15, so this fails before the fix.
    assert h1 > 20.0, (
        f"rise not sped up by the viscosity fix: h(1000)={h1:.3f} (need >20; round-2 value 12.15)"
    )
    # And it must still be below equilibrium (not overshot).
    assert h1 < 50.0, f"rise overshot equilibrium: h(1000)={h1:.3f}"
