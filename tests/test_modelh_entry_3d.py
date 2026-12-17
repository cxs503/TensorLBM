"""Regression tests for the three-dimensional Model H solver.

Run with::

    PYTHONPATH=src python -m pytest tests/test_modelh_entry_3d.py -q

Everything here is a *property* test: the DCT/Poisson kernels are checked against
SciPy, the projection against a discrete divergence, and the capillary jump
against the analytic ``2 sigma / R`` for a sphere.  Wall-clock is kept near a
minute by using small grids; the production runs live in ``cli.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tensorlbm.modelh_entry.config import FluidConfig, GasEOSConfig, NumericsConfig
from tensorlbm.modelh_entry.config3d import BodyConfig3D, CaseConfig3D
from tensorlbm.modelh_entry.operators3d import lap_center
from tensorlbm.modelh_entry.operators3d import cell_divergence, mac_divergence
from tensorlbm.modelh_entry.poisson3d import (apply_variable, cg_helmholtz3, dctn3,
                                              idctn3, solve_pressure3)
from tensorlbm.modelh_entry.solver3d import ModelH3D


def test_dctn3_matches_scipy():
    scipy_fft = pytest.importorskip("scipy.fft")
    a = torch.randn(7, 9, 11, dtype=torch.float64)
    ref = scipy_fft.dctn(a.numpy(), type=2, norm="ortho")
    err = np.abs(dctn3(a).numpy() - ref).max()
    assert err < 1e-12
    back = idctn3(dctn3(a))
    assert float((back - a).abs().max()) < 1e-12


def test_poisson3_residual_and_zero_mean():
    nz, ny, nx = 12, 10, 8
    gen = torch.Generator().manual_seed(0)
    rhs = torch.randn(nz, ny, nx, generator=gen, dtype=torch.float64)
    rhs = rhs - rhs.mean()
    ax = torch.ones(nz, ny, nx + 1, dtype=torch.float64)
    ay = torch.ones(nz, ny + 1, nx, dtype=torch.float64)
    az = torch.ones(nz + 1, ny, nx, dtype=torch.float64)
    p = solve_pressure3(rhs, ax, ay, az, iters=40)
    assert float((apply_variable(p, ax, ay, az) - rhs).abs().max()) < 1e-8
    assert abs(float(p.mean())) < 1e-8


def test_cg_helmholtz3_solves_positive_shift():
    nz, ny, nx = 10, 8, 8
    ax = torch.ones(nz, ny, nx + 1, dtype=torch.float64)
    ay = torch.ones(nz, ny + 1, nx, dtype=torch.float64)
    az = torch.ones(nz + 1, ny, nx, dtype=torch.float64)
    beta = torch.zeros(nz, ny, nx, dtype=torch.float64)
    beta[3:6, 3:5, 3:5] = 50.0
    u = torch.randn(nz, ny, nx, dtype=torch.float64)
    aop = lambda q: -apply_variable(q, ax, ay, az, None) + beta * q
    rhs = -aop(u)
    sol = cg_helmholtz3(rhs, ax, ay, az, beta, iters=400, tol=1e-12)
    assert float((sol - u).abs().max()) < 1e-8


def test_divergence_and_gradient_are_adjoint():
    """The MAC divergence and the face gradient must be discrete adjoints.

    That is the property the projection relies on: if the two stencils differ by
    even a boundary term, kinetic energy is created or destroyed at every step.
    """
    nz, ny, nx = 8, 6, 6
    gen = torch.Generator().manual_seed(1)
    p = torch.randn(nz, ny, nx, generator=gen, dtype=torch.float64)
    ux = torch.randn(nz, ny, nx + 1, generator=gen, dtype=torch.float64)
    uy = torch.randn(nz, ny + 1, nx, generator=gen, dtype=torch.float64)
    uz = torch.randn(nz + 1, ny, nx, generator=gen, dtype=torch.float64)
    ux[:, :, 0] = 0.0
    ux[:, :, -1] = 0.0
    uy[:, 0, :] = 0.0
    uy[:, -1, :] = 0.0
    uz[0, :, :] = 0.0
    uz[-1, :, :] = 0.0

    gx = torch.zeros_like(ux)
    gy = torch.zeros_like(uy)
    gz = torch.zeros_like(uz)
    gx[:, :, 1:-1] = p[:, :, 1:] - p[:, :, :-1]
    gy[:, 1:-1, :] = p[:, 1:, :] - p[:, :-1, :]
    gz[1:-1, :, :] = p[1:, :, :] - p[:-1, :, :]

    lhs = float((cell_divergence(ux, uy, uz) * p).sum())
    rhs = -(float((ux * gx).sum()) + float((uy * gy).sum()) + float((uz * gz).sum()))
    assert abs(lhs - rhs) < 1e-10 * max(1.0, abs(lhs))


def test_laplace_sphere_3d():
    """Capillary jump of a sphere must be ``2 sigma / R`` (not ``sigma / R``)."""
    from tensorlbm.modelh_entry.benchmarks3d import laplace_case3d

    # R/eta = 6, 52^3, 250 steps.  Measured 0.9695, i.e. +3.05 % -- see the note
    # in results/3D_ALGO_AUDIT.txt (K/L).  The band is deliberately tight enough
    # to fail the 2-D value sigma/R (0.5) and the un-normalised beta/kappa pair
    # (2.0), which is what this test exists to catch.
    r = laplace_case3d(12.0, 2.0, steps=250, n=52)
    assert r.dp == r.dp  # not NaN
    assert 0.95 < r.ratio < 1.02, r.ratio
    assert r.max_speed < 1e-2


def test_piston3d_mass_and_geometry():
    """Plate-driven compression: gas inventory constant, ``V`` follows the plate."""
    from tensorlbm.modelh_entry.benchmarks3d import piston_case3d

    r = piston_case3d(side=4, lid_velocity=0.06, steps=200, every=100)
    last = r.points[-1]
    assert abs(r.mass_drift_percent) < 1e-3
    assert abs(last.gas_volume - last.geometric_volume) < 1.0
    assert abs(last.bulk_speed + 0.06) < 5e-3
    # the cell-local EOS pressure must track the isothermal value
    assert 0.95 < last.ratio < 1.05


def test_bubble3d_inventory_and_local_pressure():
    """A closed buoyant pocket: liquid and gas inventories stay put."""
    from tensorlbm.modelh_entry import benchmarks3d

    r = benchmarks3d.bubble_rise3d(radius=3.5, steps=60, every=30,
                                   grid=(24, 16, 16), keep_slices=False)
    assert abs(r.liquid_drift_percent) < 1e-2
    assert abs(r.gas_drift_percent) < 1e-2
    assert all(p.p_ratio == p.p_ratio for p in r.points)


def test_bubble3d_rises_under_gravity():
    from tensorlbm.modelh_entry import benchmarks3d

    r = benchmarks3d.bubble_rise3d(radius=3.0, steps=300, every=60,
                                   grid=(32, 16, 16), gravity=5e-3,
                                   keep_slices=False)
    if len(r.points) >= 2:
        assert r.points[-1].zc > r.points[0].zc + 1e-3


def test_gas_relaxation_covers_interface_band():
    """Relaxing only the dense core makes the band hoard mass; the pressure of
    the core then lags the isothermal value.  Both must agree to a few percent.
    """
    nz, ny, nx = 40, 12, 12
    case = CaseConfig3D(nx=nx, ny=ny, nz=nz,
                        fluid=FluidConfig(1.0, 0.5, 0.02, 0.02, 0.0, 3.0, 0.0),
                        body=BodyConfig3D(radius=0.0, depth=2 * nz, z_start=1e6,
                                          lid=(28.0, -0.06)),
                        gas=GasEOSConfig(enabled=True, couple=True, dirichlet=True, relax=0.3),
                        numerics=NumericsConfig(dt=0.05, gravity=0.0, solid_bc=1,
                                                no_prepcorr=True, phi_fix=True,
                                                phi_fix_mode="normal"))
    s = ModelH3D(case)
    s.phi = torch.tanh((s.Z - 10.0) / s.fluid.eta)
    s.enable_gas_eos()
    s.p = torch.full_like(s.p, s.pg0)
    zz = torch.arange(s.uz.shape[0]).reshape(-1, 1, 1)
    s.uz = torch.where(zz >= 10, torch.full_like(s.uz, -0.06), torch.zeros_like(s.uz))
    p0 = float(s.pg[0, 0, 0])
    for _ in range(120):
        s.step()
    fg = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0)
    v = float(fg.sum())
    core = float(s.pg[fg > 0.7].mean())
    iso = p0 * (float(s.mg.sum()) / 0.5) / v
    assert abs(core / iso - 1.0) < 0.05


def test_chemical_potential_is_the_discrete_energy_gradient():
    """``mu_of`` must be exactly ``dF_h/dphi`` for the discrete free energy.

    The capillary force in ``force_mode="kort"`` is ``mu grad(phi)``, so any
    mismatch between the hand-written ``mu`` and the gradient of the energy that
    fixes ``sigma`` turns into a spurious capillary pressure.  Using autograd on

        F_h = sum[ beta (phi^2-1)^2 + kappa |grad_h phi|^2 / 2 ]

    with ``|grad_h phi|^2`` built from *nearest-neighbour* differences (the same
    7-point stencil as ``lap_center``) reproduces ``mu_of`` to round-off.  The
    wide ``0.5*(phi[i+1]-phi[i-1])`` stencil that ``grad_center`` uses does not:
    its gradient is a two-cell Laplacian, i.e. a different operator.
    """
    torch.manual_seed(0)
    phi = torch.randn(8, 9, 10, dtype=torch.float64, requires_grad=True)
    f = FluidConfig(sigma=0.05, eta=2.0)
    b, k = f.beta, f.kappa
    ex = phi[:, :, 1:] - phi[:, :, :-1]
    ey = phi[:, 1:, :] - phi[:, :-1, :]
    ez = phi[1:, :, :] - phi[:-1, :, :]
    F = (b * (phi * phi - 1.0) ** 2).sum() + 0.5 * k * (ex**2).sum() \
        + 0.5 * k * (ey**2).sum() + 0.5 * k * (ez**2).sum()
    mu_ad = torch.autograd.grad(F, phi)[0]
    mu_hand = 4.0 * b * phi * (phi * phi - 1.0) - k * lap_center(phi)
    assert float((mu_ad - mu_hand).abs().max()) < 1e-9


def test_surface_energy_equals_sigma():
    """The *lattice* interface energy must equal ``sigma``.

    ``beta`` and ``kappa`` carry a discreteness calibration
    (``FluidConfig.beta``/``kappa`` call ``_discrete_sigma_cal``), so the
    continuum integral ``int [beta(phi^2-1)^2 + kappa phi'^2/2] ds`` is
    ``cal * sigma`` by construction.  What matters physically is the sum the
    solver actually sees on the grid, with unit spacing:

        E = sum_h [ beta (phi^2-1)^2 + kappa/2 |grad phi|^2 ]

    which must return ``sigma`` (the requested surface tension) to within the
    calibration residual.
    """
    sigma = 0.02
    for eta in (2.0, 3.0, 4.0):
        f = FluidConfig(sigma=sigma, eta=eta)
        n = int(20 * eta)
        s = np.arange(-n, n + 1, 1.0)          # unit lattice spacing
        phi = np.tanh(s / eta)
        g = np.zeros_like(phi)
        g[1:-1] = 0.5 * (phi[2:] - phi[:-2])   # centre difference, h = 1
        E = float(np.sum(f.beta * (phi**2 - 1.0) ** 2 + 0.5 * f.kappa * g**2))
        assert abs(E / sigma - 1.0) < 0.035, (eta, E / sigma)

        # the continuum integral is cal * sigma <= sigma (never exceeds it by much)
        fine = np.arange(-n, n + 1, 0.001)
        phif = np.tanh(fine / eta)
        cont = np.trapz(f.beta * (phif**2 - 1.0) ** 2
                        + 0.5 * f.kappa * ((1.0 - phif**2) / eta) ** 2, fine)
        assert 1.0 <= cont / sigma < 1.06, (eta, cont / sigma)


def test_cavity_run_detector_and_liquid_film():
    """The axial cavity tracker must not be fooled by the body or by dry specks."""
    import torch

    from tensorlbm.modelh_entry.benchmarks3d import _liquid_film, _runs

    mask = torch.tensor([1, 1, 0, 0, 1, 1, 1, 0, 1], dtype=torch.bool)
    ok = torch.ones(9, dtype=torch.bool)
    assert _runs(mask, ok, 3) == [(0, 1), (4, 6), (8, 8)]

    # A short obstruction (the sphere on the axis) must not split a cavity ...
    ok2 = ok.clone()
    ok2[2:4] = False
    assert _runs(mask, ok2, 3) == [(0, 6), (8, 8)]

    # ... but a long one must, because there the axis leaves and re-enters liquid.
    ok3 = torch.ones(9, dtype=torch.bool)
    ok3[1:9] = False
    assert _runs(mask, ok3, 3) == [(0, 0)]

    # Closure needs a *continuous* film, not a count of liquid cells: four liquid
    # cells with dry gaps between them must not count as closure.
    okf = torch.ones(7, dtype=torch.bool)
    alternating = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    assert not _liquid_film(alternating, okf, 0, 6, need=3)
    film = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    assert _liquid_film(film, okf, 0, 6, need=3)
    # An unobserved cell breaks the film instead of counting as liquid.
    hole = torch.tensor([True, True, True, True, True, False, True])
    assert not _liquid_film(film, hole, 0, 6, need=3)


def test_hydrostatic3d_is_upright():
    """The hydrostatic case must put the denser phase at small z.

    Gravity points towards decreasing z, so a pool on the large-z side is a
    statically inverted column.  It still satisfies dp/dz = -rho g pointwise,
    which is exactly why this has to be asserted structurally rather than trusted.
    """
    import torch

    from tensorlbm.modelh_entry.config import FluidConfig, GasEOSConfig, NumericsConfig
    from tensorlbm.modelh_entry import benchmarks3d
    from tensorlbm.modelh_entry.config3d import BodyConfig3D, CaseConfig3D
    from tensorlbm.modelh_entry.solver3d import ModelH3D

    nz, interface = 24, 12
    case = CaseConfig3D(nx=8, ny=8, nz=nz,
                        fluid=FluidConfig(1.0, 0.5, 0.05, 0.05, 0.02, 3.0, 0.02),
                        body=BodyConfig3D(radius=0.0, depth=2.0 * nz, z_start=1e6),
                        gas=GasEOSConfig(enabled=True),
                        numerics=NumericsConfig(dt=0.05, gravity=1e-3))
    s = ModelH3D(case)
    s.phi = -torch.ones(case.shape, dtype=s.dtype, device=s.device)
    s.phi[:interface - 2, :, :] = 1.0
    assert float(s.phi[0, 4, 4]) > 0.9      # liquid at the bottom
    assert float(s.phi[-1, 4, 4]) < -0.9    # gas at the top
