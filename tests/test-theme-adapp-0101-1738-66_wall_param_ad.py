"""T11 Wall-model parameter differentiability probe.

Verifies that ``nu_floor``, ``kappa``, and ``b`` in the hardened wall-law
inversion produce correct gradients (AD vs central FD, fp64, relative error
<1e-6).  Scenario: infra-for:suboff.
"""
from __future__ import annotations

import torch

from tests.gradcheck_kit import check_gradient, check_zero_gradient

from src.tensorlbm.theme_adapp_1229_1948_43_wall_law_hardened import (
    differentiable_solve_u_tau_hardened,
)


def _make_params_active_floor():
    """Return parameters where nu_floor > nu so the floor is active."""
    u = torch.tensor([0.05, 0.10, 0.20], dtype=torch.float64)
    y = torch.tensor(1.0e-4, dtype=torch.float64)
    nu = torch.tensor(1.0e-4, dtype=torch.float64)  # low molecular viscosity
    nu_floor = torch.tensor(5.0e-4, dtype=torch.float64)  # active viscosity floor
    kappa = torch.tensor(0.41, dtype=torch.float64)
    b = torch.tensor(5.2, dtype=torch.float64)
    return u, y, nu, nu_floor, kappa, b


def _make_params_inactive_floor():
    """Return parameters where nu_floor < nu so the floor is inactive."""
    u = torch.tensor([0.05, 0.10, 0.20], dtype=torch.float64)
    y = torch.tensor(1.0e-4, dtype=torch.float64)
    nu = torch.tensor(1.0e-3, dtype=torch.float64)
    nu_floor = torch.tensor(5.0e-4, dtype=torch.float64)  # inactive floor
    kappa = torch.tensor(0.41, dtype=torch.float64)
    b = torch.tensor(5.2, dtype=torch.float64)
    return u, y, nu, nu_floor, kappa, b


class TestWallLawNuFloorGradient:
    """Gradient of u_tau w.r.t. nu_floor (active floor case)."""

    def test_nu_floor_gradient_active(self):
        u, y, nu, nu_floor, kappa, b = _make_params_active_floor()

        def fn(x):
            return differentiable_solve_u_tau_hardened(
                u, y, nu, nu_floor=x, kappa=kappa, b=b, law="spalding", iterations=100
            ).sum()

        sweep = check_gradient(fn, nu_floor, tol=1e-6, name="nu_floor_active")
        assert sweep[min(sweep, key=sweep.get)] < 1e-6

    def test_nu_floor_gradient_inactive(self):
        """When nu_floor < nu, the gradient should be exactly zero."""
        u, y, nu, nu_floor, kappa, b = _make_params_inactive_floor()

        def fn(x):
            return differentiable_solve_u_tau_hardened(
                u, y, nu, nu_floor=x, kappa=kappa, b=b, law="spalding", iterations=100
            ).sum()

        # check_zero_gradient asserts the gradient is zero and the objective is connected
        noise = check_zero_gradient(fn, nu_floor, tol=1e-6, name="nu_floor_inactive")
        assert noise < 1e-6


class TestWallLawKappaGradient:
    """Gradient of u_tau w.r.t. kappa."""

    def test_kappa_gradient(self):
        u, y, nu, nu_floor, kappa, b = _make_params_active_floor()

        def fn(x):
            return differentiable_solve_u_tau_hardened(
                u, y, nu, nu_floor=nu_floor, kappa=x, b=b, law="spalding", iterations=100
            ).sum()

        sweep = check_gradient(fn, kappa, tol=1e-6, name="kappa")
        assert sweep[min(sweep, key=sweep.get)] < 1e-6


class TestWallLawBGradient:
    """Gradient of u_tau w.r.t. b."""

    def test_b_gradient(self):
        u, y, nu, nu_floor, kappa, b = _make_params_active_floor()

        def fn(x):
            return differentiable_solve_u_tau_hardened(
                u, y, nu, nu_floor=nu_floor, kappa=kappa, b=x, law="spalding", iterations=100
            ).sum()

        sweep = check_gradient(fn, b, tol=1e-6, name="b")
        assert sweep[min(sweep, key=sweep.get)] < 1e-6


class TestWallLawLogLawGradient:
    """Gradient check for the pure log law."""

    def test_log_law_gradient(self):
        u, y, nu, nu_floor, kappa, b = _make_params_active_floor()

        def fn(x):
            return differentiable_solve_u_tau_hardened(
                u, y, nu, nu_floor=nu_floor, kappa=kappa, b=x, law="log", iterations=100
            ).sum()

        sweep = check_gradient(fn, b, tol=1e-6, name="log_law_b")
        assert sweep[min(sweep, key=sweep.get)] < 1e-6
