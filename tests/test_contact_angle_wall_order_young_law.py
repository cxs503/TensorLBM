"""Regression guard for the wall-order-parameter contact-angle benchmark (m32096).

Anchor: ``BENCH-LBM-CONTACT-ANGLE-WALL-ORDER``.

Two defects are guarded here, both found while failing round 1 (m32058):

1. **Estimator.** The static contact angle was taken from the Laplace cap
   inversion of the *total* excess area ``sum (psi + 1)/2``.  That area also
   contains the equilibrium wall adsorption layer, so the inverted angle is
   biased high by an amount that grows with the wetting strength (m32058:
   98.1 deg measured vs 46.6 deg analytic at ``psi_w = +0.5``).  The valid
   estimator is the ``psi = 0`` level-set circle fit (the tangent angle at the
   contact line); the area inversion is a cross-check with a documented
   validity domain.

2. **Integrator.** The D2Q9 free-energy step of
   :mod:`tensorlbm.wetting.wall_order_parameter_2d` cannot hold a static drop:
   its order-parameter closure carries a spurious ``cs^2 grad(psi)`` diffusion
   (``psi_max`` of a static drop goes 1.00 -> 0.88 in 300 steps), which is why
   the static angle has to be obtained from the mass-conserving Allen-Cahn
   descent (:func:`static_contact_angle`), whose fixed point ``mu = const`` is
   the same as the LBM's.

The solver test uses a deliberately small box / interface width so that it runs
in a few seconds; the acceptance number of the benchmark itself is produced by
``benchmarks/LBM-CONTACT-ANGLE-WALL-ORDER/run.py`` at ``56x80``, ``xi=3``,
30000 iterations.
"""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm.wetting.wall_order_parameter_2d import (
    WallOrderWettingConfig,
    analytic_contact_angle,
    contact_angle_from_field,
    initialise_drop_on_wall,
    static_contact_angle,
    theta_from_cap_area,
    young_cos_theta,
)

XI = 3.0
WALL_Y = -0.5
ACCEPT_REL = 0.15  # benchmark acceptance (case.json tolerance.rel_tol)


def _synthetic_cap(theta_deg: float, *, xi: float = 2.5, radius: float = 14.0,
                   film: float = 2.0, ny: int = 50, nx: int = 80) -> torch.Tensor:
    """Exact diffuse cap of known angle on a wall, plus a wall adsorption layer.

    ``psi = tanh(s/xi)`` with ``s = max(R - r, y_film - y)``: the ``psi = 0``
    contour is the union of the cap circle and a flat film of thickness
    ``film`` above the wall plane, so both the level set (angle) and the areas
    are known analytically.
    """
    th = math.radians(theta_deg)
    yc = WALL_Y - radius * math.cos(th)          # cap centre (below wall: wetting)
    xc = nx / 2.0
    y = torch.arange(ny, dtype=torch.float64).view(ny, 1)
    x = torch.arange(nx, dtype=torch.float64).view(1, nx)
    r = torch.sqrt((x - xc) ** 2 + (y - yc) ** 2)
    s = torch.maximum(radius - r, (WALL_Y + film) - y)
    return torch.tanh(s / xi)


@pytest.mark.unit
@pytest.mark.regression
@pytest.mark.parametrize("theta_deg", [60.0, 90.0, 120.0])
def test_circle_fit_recovers_known_contact_angle_on_synthetic_cap(theta_deg):
    """The primary estimator is exact on a known diffuse cap (independent of the solver)."""
    psi = _synthetic_cap(theta_deg)
    m = contact_angle_from_field(psi, wall_y=WALL_Y, psi_wall=0.0,
                                 interface_width=2.5, centre_x=psi.shape[1] / 2.0)
    assert m["theta_circle_deg"] == pytest.approx(theta_deg, abs=0.5)


@pytest.mark.unit
@pytest.mark.regression
def test_area_inversion_is_contaminated_by_the_wall_layer():
    """Documents the m32058 defect: the raw-area inversion is NOT the angle.

    On the same synthetic cap (60 deg) the raw-area inversion is off by more than
    the 15 % acceptance band, which is why it is only a cross-check.
    """
    psi = _synthetic_cap(60.0)
    m = contact_angle_from_field(psi, wall_y=WALL_Y, psi_wall=0.0,
                                 interface_width=2.5, centre_x=psi.shape[1] / 2.0)
    raw_angle = math.degrees(theta_from_cap_area(m["excess_area"], m["apex_height"]))
    assert abs(raw_angle - 60.0) / 60.0 > ACCEPT_REL
    # ... while the circle fit on the very same field is within the band
    assert abs(m["theta_circle_deg"] - 60.0) / 60.0 < 0.05


@pytest.mark.unit
@pytest.mark.regression
def test_young_law_and_free_energy_parameters():
    """Analytic Young law of the model free energy, and kappa = 3 sigma xi / 4."""
    for psi_w in (-0.9, -0.5, -0.35, 0.0, 0.35, 0.5, 0.9):
        assert young_cos_theta(psi_w) == pytest.approx((3.0 * psi_w - psi_w ** 3) / 2.0, rel=0.0,
                                                      abs=1e-15)
    assert math.degrees(analytic_contact_angle(0.0)) == pytest.approx(90.0, abs=1e-12)
    cfg = WallOrderWettingConfig(interface_width=3.0, surface_tension=0.05)
    assert cfg.kappa == pytest.approx(3.0 * 0.05 * 3.0 / 4.0, rel=1e-15)


@pytest.mark.physics
@pytest.mark.regression
@pytest.mark.parametrize("psi_w", [-0.5, 0.0])
def test_static_contact_angle_matches_young_law(psi_w):
    """End-to-end: descent equilibrium + circle fit reproduces Young's law.

    Fails against the round-1 implementation, which equilibrated with the
    spurious-diffusion LBM step and inverted the film-contaminated area
    (measured rel. errors 4 % ... 244 %, verdict FAIL).
    """
    res = static_contact_angle(psi_w, ny=40, nx=56, radius=12.0, interface_width=XI,
                               surface_tension=0.01, iterations=8000, omega=8.0,
                               wall_y=WALL_Y)
    theta_ref = math.degrees(analytic_contact_angle(psi_w))
    assert res["theta_young_deg"] == pytest.approx(theta_ref, rel=1e-12)
    assert res["rel_error"] <= ACCEPT_REL, res
    # the descent conserves the order parameter exactly (mass-conserving update)
    assert res["mass_drift_rel"] < 1e-12
    # and it really is converged, not merely stopped
    assert res["drift"] < 1e-3


@pytest.mark.physics
@pytest.mark.regression
def test_free_energy_lbm_step_cannot_hold_a_static_drop():
    """Documents why the case must not integrate in time with ``step``.

    The order-parameter closure carries a spurious ``cs^2 grad(psi)`` diffusion;
    a static drop loses its interior in a few hundred steps.  Guard so that a
    future fix of the closure is noticed (the assertion then has to be flipped).
    """
    cfg = WallOrderWettingConfig(ny=40, nx=56, psi_wall=0.0, psi_wall_top=-1.0,
                                 interface_width=XI, surface_tension=0.05,
                                 tau_g=0.7, mobility=0.1)
    state = initialise_drop_on_wall(cfg, radius=12.0, centre_y=12.5)
    from tensorlbm.wetting.wall_order_parameter_2d import step

    psi0 = state["g"].sum(dim=0)
    assert float(psi0.max()) > 0.99
    for _ in range(300):
        state = step(state, cfg)
    psi1 = state["g"].sum(dim=0)
    # interior of the drop is destroyed: psi_max drops below 0.95 (measured 0.878)
    assert float(psi1.max()) < 0.95
    # mass itself is conserved by the bounce-back streaming
    assert abs(float(psi1.sum()) - float(psi0.sum())) / abs(float(psi0.sum())) < 1e-2
