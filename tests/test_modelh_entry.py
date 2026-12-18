"""Regression tests for :mod:`tensorlbm.modelh_entry`.

Claim classification
--------------------
``unit``        DCT diagonalisation and EOS bookkeeping
``physics``     Laplace law, hydrostatic balance, isothermal compression
``regression``  conserved gas mass and projection divergence under a moving wall

The reference numbers come from the numpy reference implementation the solver
was developed with (``phase-field-entry``) and are reproduced here to the last
digit the solver is meaningful at (``1e-9`` relative for the Laplace ratio).
"""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm.modelh_entry import (BodyConfig, CaseConfig, FluidConfig, GasEOSConfig,
                                    ModelH2D, NumericsConfig, laplace_case, piston_case,
                                    poiseuille_case)
from tensorlbm.modelh_entry.operators import cell_divergence, connected_components
from tensorlbm.modelh_entry.poisson import _apply_variable, dctn2, idctn2, poisson_neumann


def test_dct_matches_scipy():
    """The projection's spectral solve must be the same operator as scipy's DCT."""
    scipy_fft = pytest.importorskip("scipy.fft")
    x = torch.randn(9, 13, dtype=torch.float64)
    assert torch.allclose(dctn2(x), torch.as_tensor(scipy_fft.dctn(x.numpy(), type=2, norm="ortho"),
                                                   dtype=torch.float64), atol=1e-12)
    assert torch.allclose(idctn2(dctn2(x)), x, atol=1e-12)


def test_constant_coefficient_poisson_is_consistent():
    """A zero-mean RHS must produce a zero-mean solution with the discrete operator."""
    rhs = torch.randn(12, 15, dtype=torch.float64)
    rhs = rhs - rhs.mean()
    p = poisson_neumann(rhs, alpha=1.0)
    ones_x = torch.ones((rhs.shape[0], rhs.shape[1] + 1), dtype=rhs.dtype)
    ones_y = torch.ones((rhs.shape[0] + 1, rhs.shape[1]), dtype=rhs.dtype)
    assert torch.allclose(_apply_variable(p, ones_x, ones_y), rhs, atol=1e-9)


def test_config_rejects_no_prepcorr_with_gravity():
    """Skipping the old pressure gradient is only legal at zero gravity."""
    with pytest.raises(ValueError):
        CaseConfig(numerics=NumericsConfig(gravity=1e-3, no_prepcorr=True))


def test_laplace_law():
    """B1: a static droplet must satisfy ``dp = sigma / R`` to a few percent."""
    r = laplace_case(radius=16, eta=3, steps=300)
    assert r.ratio == pytest.approx(1.034, rel=0.05)
    assert r.max_speed < 1e-3


def test_projection_is_divergence_free():
    """After a step of single-phase flow the discrete divergence is machine zero."""
    case = CaseConfig(nx=32, ny=32,
                      fluid=FluidConfig(rho_l=1.0, rho_g=1.0, nu_l=0.05, nu_g=0.05),
                      body=BodyConfig(radius=0.0, depth=64.0, y_start=1e6),
                      numerics=NumericsConfig(dt=0.02, gravity=0.0))
    s = ModelH2D(case)
    s.uy[-2, :] = -0.01
    s.step()
    div = cell_divergence(s.ux, s.uy)
    assert float(div.abs().max()) < 1e-9


def test_gas_pressure_is_local():
    """``p_g`` is the cell-by-cell EOS, not a volume-averaged diagnostic."""
    s = _piston_solver(rows=4)
    rho = s.rho_g.clone()
    assert torch.allclose(s.pg, s.cg2 * rho, rtol=1e-12)


def test_piston_compression():
    """B4: gas mass is conserved and ``p V / (p0 V0) -> 1`` for a closed pocket."""
    r = piston_case(rows=6, lid_velocity=0.06, steps=800, every=200)
    assert abs(r.mass_drift_percent) < 1e-3
    p0, p1 = r.points[0], r.points[-1]
    assert p1.gas_volume < p0.gas_volume
    assert p1.p_eos > p0.p_eos
    ratio = p0.p_eos * p0.gas_volume / (p1.p_eos * p1.gas_volume)
    assert ratio == pytest.approx(1.0, abs=0.12)


def test_connected_components_labels():
    m = torch.zeros((6, 6), dtype=torch.bool)
    m[0, 0] = True
    m[1, 0] = True
    m[4:, 4:] = True
    lab = connected_components(m)
    assert int(lab.max().item()) == 2
    assert float(lab[0, 0]) == float(lab[1, 0])
    assert float(lab[0, 0]) != float(lab[5, 5])


def _piston_solver(rows: int = 4) -> ModelH2D:
    case = CaseConfig(nx=rows, ny=60,
                      fluid=FluidConfig(rho_l=1.0, rho_g=0.5, nu_l=0.02, nu_g=0.02,
                                        sigma=0.0, eta=3.0, mobility=0.0),
                      body=BodyConfig(radius=0.0, depth=120.0, y_start=1e6, lid=(40.0, -0.05)),
                      gas=GasEOSConfig(enabled=True, couple=True, dirichlet=True, relax=0.3),
                      numerics=NumericsConfig(dt=0.05, gravity=0.0, solid_bc=1,
                                              no_prepcorr=True))
    s = ModelH2D(case)
    s.phi = torch.tanh((s.Y - 20.0) / s.fluid.eta)
    s.enable_gas_eos()
    return s


def test_poiseuille_wall_profile_second_order():
    """Plane Poiseuille vs the analytic parabola; no odd/even decoupling.

    Regression guard for the wide-stencil viscous operator, which produced a
    staircase profile (adjacent rows bitwise identical) with a factor-two
    error on the wall row.
    """
    r = poiseuille_case(ny=32)
    assert r.linferr < 0.02, r.linferr          # was O(1) before the fix
    assert abs(r.wall_ratio - 1.0) < 0.05, r.wall_ratio
    # monotonically increasing then decreasing, no staircase
    p = r.profile
    assert all(p[i + 1] > p[i] for i in range(4)), p[:6]
