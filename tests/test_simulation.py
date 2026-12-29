"""Tests for tensorlbm.simulation – LBMSimulation class."""

from __future__ import annotations

import math

import pytest
import torch

from tensorlbm import LBMSimulation


class TestLBMSimulationInit:
    def test_default_construction(self) -> None:
        sim = LBMSimulation()
        assert sim.nx == 64
        assert sim.ny == 32
        assert sim.tau == 0.6
        assert sim.device == torch.device("cpu")

    def test_custom_grid(self) -> None:
        sim = LBMSimulation(nx=32, ny=16, tau=0.8)
        assert sim.nx == 32
        assert sim.ny == 16
        assert sim.tau == 0.8

    def test_distribution_shape(self) -> None:
        """Initial f must have shape (ny, nx, 9)."""
        sim = LBMSimulation(nx=10, ny=8)
        assert sim.f.shape == (8, 10, 9)

    def test_distribution_is_finite(self) -> None:
        sim = LBMSimulation(nx=10, ny=8)
        assert torch.isfinite(sim.f).all()

    def test_initial_density_is_one(self) -> None:
        """Initial density (sum over directions) should equal 1 everywhere."""
        sim = LBMSimulation(nx=10, ny=8)
        rho = sim.f.sum(dim=-1)
        assert torch.allclose(rho, torch.ones(8, 10), atol=1e-6)

    def test_invalid_nx_raises(self) -> None:
        with pytest.raises(ValueError, match="nx"):
            LBMSimulation(nx=0)

    def test_invalid_ny_raises(self) -> None:
        with pytest.raises(ValueError, match="ny"):
            LBMSimulation(ny=-1)

    def test_invalid_tau_raises(self) -> None:
        with pytest.raises(ValueError, match="tau"):
            LBMSimulation(tau=0.0)


class TestLBMSimulationMacroscopic:
    def test_output_shapes(self) -> None:
        nx, ny = 10, 8
        sim = LBMSimulation(nx=nx, ny=ny)
        rho, u = sim.macroscopic()
        assert rho.shape == (ny, nx)
        assert u.shape == (ny, nx, 2)

    def test_initial_density_all_ones(self) -> None:
        sim = LBMSimulation(nx=10, ny=8)
        rho, _ = sim.macroscopic()
        assert torch.allclose(rho, torch.ones_like(rho), atol=1e-6)

    def test_initial_velocity_all_zeros(self) -> None:
        sim = LBMSimulation(nx=10, ny=8)
        _, u = sim.macroscopic()
        assert torch.allclose(u, torch.zeros_like(u), atol=1e-6)

    def test_finite_outputs(self) -> None:
        sim = LBMSimulation(nx=10, ny=8)
        rho, u = sim.macroscopic()
        assert torch.isfinite(rho).all()
        assert torch.isfinite(u).all()


class TestLBMSimulationStep:
    def test_step_preserves_shape(self) -> None:
        sim = LBMSimulation(nx=10, ny=8)
        shape_before = sim.f.shape
        sim.step()
        assert sim.f.shape == shape_before

    def test_step_produces_finite_values(self) -> None:
        sim = LBMSimulation(nx=10, ny=8)
        sim.step()
        assert torch.isfinite(sim.f).all()

    def test_step_conserves_total_mass(self) -> None:
        """Total mass must be conserved (periodic domain)."""
        sim = LBMSimulation(nx=12, ny=10)
        mass_before = float(sim.f.sum().item())
        sim.step()
        mass_after = float(sim.f.sum().item())
        assert abs(mass_before - mass_after) < 1e-4

    def test_multiple_steps(self) -> None:
        sim = LBMSimulation(nx=12, ny=10)
        for _ in range(10):
            sim.step()
        assert torch.isfinite(sim.f).all()


class TestLBMSimulationRun:
    def test_run_returns_rho_and_u(self) -> None:
        sim = LBMSimulation(nx=10, ny=8)
        rho, u = sim.run(steps=5)
        assert rho.shape == (8, 10)
        assert u.shape == (8, 10, 2)

    def test_run_produces_finite_values(self) -> None:
        sim = LBMSimulation(nx=10, ny=8)
        rho, u = sim.run(steps=5)
        assert torch.isfinite(rho).all()
        assert torch.isfinite(u).all()

    def test_run_default_steps(self) -> None:
        """run() with default steps=10 should complete without error."""
        sim = LBMSimulation(nx=8, ny=6)
        rho, u = sim.run()
        assert rho.shape == (6, 8)

    def test_run_zero_steps_returns_initial(self) -> None:
        sim = LBMSimulation(nx=8, ny=6)
        rho_before, u_before = sim.macroscopic()
        rho_after, u_after = sim.run(steps=0)
        assert torch.allclose(rho_before, rho_after, atol=1e-6)
        assert torch.allclose(u_before, u_after, atol=1e-6)

    def test_run_conserves_mass(self) -> None:
        sim = LBMSimulation(nx=12, ny=10, tau=0.6)
        mass_initial = float(sim.f.sum().item())
        sim.run(steps=20)
        mass_final = float(sim.f.sum().item())
        assert abs(mass_initial - mass_final) < 1e-3


class TestLBMSimulationConservationTGV:
    """Regression (m32334): a short Taylor-Green run must conserve total mass
    and momentum to machine precision (relative drift < 1e-10).

    The D2Q9 weights were stored as float32; when promoted to float64 they sum
    to 1 + 7.45e-9 instead of exactly 1, which injects ~7.45e-9/τ of mass per
    collision step (LBM-CONSERVATION-PERIODIC-TGV R1 FAIL: 1.08e-5 drift over
    1000 steps).  With float64 weights the drift is at the float64 rounding
    level (~1e-13), well inside the 1e-10 machine-precision target.
    """

    def _tgv_setup(self, n: int = 64) -> tuple[LBMSimulation, float, torch.Tensor]:
        from tensorlbm.lattice import equilibrium

        sim = LBMSimulation(nx=n, ny=n, tau=0.692, device="cpu")
        sim.f = sim.f.to(dtype=torch.float64)
        x = torch.linspace(0, 1, n, dtype=torch.float64)
        y = torch.linspace(0, 1, n, dtype=torch.float64)
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        rho0 = torch.ones((n, n), dtype=torch.float64)
        u0 = torch.zeros((n, n, 2), dtype=torch.float64)
        u0[..., 0] = -0.1 * torch.sin(math.pi * xx) * torch.cos(math.pi * yy)
        u0[..., 1] = 0.1 * torch.cos(math.pi * xx) * torch.sin(math.pi * yy)
        sim.f = equilibrium(rho0, u0)
        rho_i, u_i = sim.macroscopic()
        mass_init = float(rho_i.sum())
        mom_init = torch.tensor(
            [float((rho_i * u_i[..., 0]).sum()), float((rho_i * u_i[..., 1]).sum())]
        )
        return sim, mass_init, mom_init

    def test_tgv_conserves_mass_momentum_machine_precision(self) -> None:
        sim, mass_init, mom_init = self._tgv_setup()
        for _ in range(100):
            sim.step()
        rho_f, u_f = sim.macroscopic()
        mass_f = float(rho_f.sum())
        mom_f = torch.tensor(
            [float((rho_f * u_f[..., 0]).sum()), float((rho_f * u_f[..., 1]).sum())]
        )
        mass_drift = abs(mass_f - mass_init) / abs(mass_init)
        mom_drift = (mom_f - mom_init).norm().item()
        assert mass_drift < 1e-10, f"mass drift {mass_drift:.3e} > 1e-10"
        assert mom_drift < 1e-10, f"momentum drift {mom_drift:.3e} > 1e-10"


@pytest.mark.parametrize("layout", ["dense", "lbt_aa"])
def test_storage_layout_keeps_periodic_boundary(layout: str) -> None:
    from tensorlbm.lattice import equilibrium, stream

    nx, ny = 16, 8
    sim = LBMSimulation(nx=nx, ny=ny, tau=0.8, layout=layout)
    rho = torch.ones(ny, nx)
    u = torch.zeros(ny, nx, 2)
    u[0, :, 0] = 0.04
    initial = equilibrium(rho, u)
    sim.f = initial.clone()
    if layout == "lbt_aa":
        sim._aa.from_dense(initial.numpy())
    measured_rho, measured_u = sim.macroscopic()
    post = initial - (initial - equilibrium(measured_rho, measured_u)) / sim.tau

    sim.step()

    torch.testing.assert_close(sim.f, stream(post), atol=1e-7, rtol=1e-6)
