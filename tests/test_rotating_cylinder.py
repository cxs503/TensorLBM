"""Smoke tests for the rotating-cylinder (Magnus) runner."""

from __future__ import annotations

import json

import numpy as np
import torch

from tensorlbm import (
    RotatingCylinderConfig,
    compute_boundary_mask,
    link_based_force,
    moving_wall_bounce_back,
    rotating_wall_velocity,
    run_rotating_cylinder,
)
from tensorlbm.boundaries import (
    compute_obstacle_forces,
    cylinder_mask,
    make_channel_wall_mask,
    apply_simple_channel_boundaries,
)
from tensorlbm.d2q9 import equilibrium
from tensorlbm.solver import collide_mrt, stream


class TestRotatingWallVelocity:
    def test_centre_is_stationary(self) -> None:
        mask = torch.ones((10, 10), dtype=torch.bool)
        ux, uy = rotating_wall_velocity(mask, cx=4.5, cy=4.5, omega=0.1)
        # At the exact rotation centre, ux=uy=0
        # Closest grid point to (4.5,4.5) – check averages over the 4 neighbours
        # The field is exactly antisymmetric, so its sum over a symmetric patch is 0
        assert torch.allclose(ux.sum(), torch.tensor(0.0), atol=1e-5)
        assert torch.allclose(uy.sum(), torch.tensor(0.0), atol=1e-5)

    def test_tangent_to_circle(self) -> None:
        """At any point (x,y) the wall velocity should be tangent: u·r = 0."""
        mask = torch.ones((20, 20), dtype=torch.bool)
        cx, cy = 10.0, 10.0
        ux, uy = rotating_wall_velocity(mask, cx=cx, cy=cy, omega=0.05)
        yy, xx = torch.meshgrid(
            torch.arange(20, dtype=torch.float32),
            torch.arange(20, dtype=torch.float32),
            indexing="ij",
        )
        rx = xx - cx
        ry = yy - cy
        dot = ux * rx + uy * ry
        assert torch.allclose(dot, torch.zeros_like(dot), atol=1e-5)


class TestMovingWallBounceBack:
    def test_reduces_to_bounce_back_when_static(self) -> None:
        """If ω=0 the moving-wall BC should reduce to plain bounce-back."""
        from tensorlbm.boundaries import bounce_back_cells

        ny, nx = 8, 10
        rho = torch.ones((ny, nx))
        ux = torch.full_like(rho, 0.05)
        uy = torch.zeros_like(rho)
        f = equilibrium(rho, ux, uy)
        mask = cylinder_mask(nx, ny, cx=nx / 2, cy=ny / 2, radius=2.0, device=f.device)
        ux_w = torch.zeros_like(rho)
        uy_w = torch.zeros_like(rho)
        f1 = bounce_back_cells(f.clone(), mask)
        f2 = moving_wall_bounce_back(f.clone(), mask, ux_w, uy_w)
        assert torch.allclose(f1, f2, atol=1e-6)


class TestBoundaryMaskAndLinkForce:
    def test_boundary_mask_is_surface_only(self) -> None:
        """The boundary mask must be a strict subset of the solid mask."""
        ny, nx = 40, 60
        mask = cylinder_mask(nx, ny, cx=nx / 2, cy=ny / 2, radius=6.0, device=torch.device("cpu"))
        bnd = compute_boundary_mask(mask)
        assert bnd.dtype == torch.bool
        assert bnd.shape == mask.shape
        # every boundary cell is a solid cell
        assert bool((bnd & ~mask).any().item()) is False
        # the boundary is a strict subset (there are interior cells)
        assert bnd.sum().item() < mask.sum().item()
        # a solid cell with a fluid neighbour exists (surface is non-empty)
        assert bnd.sum().item() > 0

    def test_link_force_differs_from_full_mask_for_rotating_cylinder(self) -> None:
        """The link-based Ladd force must differ from the full-mask sum for a
        *rotating* cylinder (the interior cells carry spurious wall momentum).

        Regression: the Re=200 Magnus benchmark's ``Cl`` was inflated ~35% by
        the interior-cell contribution of the full-mask ``compute_obstacle_forces``.
        """
        ny, nx = 60, 80
        radius = 6.0
        cx, cy = nx * 0.25, ny * 0.5
        u_in = 0.05
        re = 200.0
        alpha = 1.0
        nu = u_in * 2 * radius / re
        tau = 3 * nu + 0.5

        obstacle = cylinder_mask(nx, ny, cx, cy, radius, device=torch.device("cpu"))
        wall_mask = make_channel_wall_mask(ny, nx, obstacle, device=torch.device("cpu"))
        omega = -alpha * u_in / radius  # clockwise -> positive Cl
        ux_w, uy_w = rotating_wall_velocity(obstacle, cx, cy, omega)

        rho0 = torch.ones((ny, nx))
        ux0 = torch.full((ny, nx), u_in)
        uy0 = torch.zeros((ny, nx))
        ux0[obstacle] = 0.0
        f = equilibrium(rho0, ux0, uy0)

        # run a few steps so the interior cells pick up the wall momentum
        for _ in range(20):
            f = collide_mrt(f, tau=tau)
            f = stream(f)
            f = apply_simple_channel_boundaries(
                f, u_in=u_in, wall_mask=wall_mask, obstacle_mask=torch.zeros_like(obstacle)
            )
            f = moving_wall_bounce_back(f, obstacle, ux_w, uy_w)

        fx_full, fy_full = compute_obstacle_forces(f, obstacle)
        fx_link, fy_link = link_based_force(f, obstacle)
        # The two force estimators must disagree on a rotating cylinder
        # (the full-mask sum includes the interior spurious contribution).
        assert not torch.allclose(fx_full, fx_link, atol=1e-3), (
            f"full-mask and link-based drag must differ for a rotating cylinder: "
            f"fx_full={fx_full.item():.4f} fx_link={fx_link.item():.4f}"
        )
        assert not torch.allclose(fy_full, fy_link, atol=1e-3), (
            f"full-mask and link-based lift must differ for a rotating cylinder: "
            f"fy_full={fy_full.item():.4f} fy_link={fy_link.item():.4f}"
        )


class TestRunRotatingCylinder:
    def test_smoke_run(self, tmp_path) -> None:
        config = RotatingCylinderConfig(
            nx=64,
            ny=24,
            radius=4.0,
            u_in=0.05,
            re=40.0,
            spin_ratio=1.0,
            n_steps=20,
            output_interval=10,
            output_root=tmp_path,
            run_name="smoke",
            overwrite=True,
        )
        run_dir = run_rotating_cylinder(config)
        assert (run_dir / "run_metadata.json").exists()
        meta = json.loads((run_dir / "run_metadata.json").read_text())
        assert "cd_mean" in meta
        assert "cl_mean" in meta
        # Diagnostics list non-empty for at least one output step
        assert len(meta["diagnostics"]) >= 1
        # forces.csv has one row per step + header
        forces_path = run_dir / "forces.csv"
        assert forces_path.exists()
        lines = forces_path.read_text().strip().splitlines()
        assert len(lines) == config.n_steps + 1  # +1 header

    def test_magnus_lift_sign(self, tmp_path) -> None:
        """A positive spin ratio (CCW rotation) in a left-to-right free stream
        should produce a *negative* mean lift coefficient (downward force).

        Brief justification: with ω > 0 the cylinder surface moves downward on
        the upstream side and upward on the downstream side. By Bernoulli the
        pressure is higher on the top and lower on the bottom, giving a
        downward (−y) net force. We use a very small run that still resolves
        the sign of the asymmetry.
        """
        config = RotatingCylinderConfig(
            nx=160,
            ny=60,
            radius=6.0,
            u_in=0.06,
            re=80.0,
            spin_ratio=1.5,
            n_steps=400,
            output_interval=100,
            output_root=tmp_path,
            run_name="magnus",
            overwrite=True,
        )
        run_dir = run_rotating_cylinder(config)
        meta = json.loads((run_dir / "run_metadata.json").read_text())
        cl = float(meta["cl_mean"])
        assert cl < 0.0, f"Expected negative Cl for CCW spin, got {cl:.4f}"

    def test_alpha2_does_not_diverge(self, tmp_path) -> None:
        """The alpha=2 (steady branch) rotating cylinder must not diverge to NaN.

        Regression: with the all-cell moving-wall correction the Re=200
        alpha=2 case on a 120x60 grid blows up at ~step 190 (forces -> 2e17
        then NaN).  The link-based force + surface-only moving-wall
        correction keeps the run finite.
        """
        config = RotatingCylinderConfig(
            nx=120,
            ny=60,
            radius=8.0,
            u_in=0.05,
            re=200.0,
            spin_ratio=-2.0,  # clockwise -> positive Cl (Mittal & Kumar sign)
            n_steps=300,
            output_interval=100,
            output_root=tmp_path,
            run_name="alpha2_stability",
            overwrite=True,
        )
        run_dir = run_rotating_cylinder(config)
        forces = np.loadtxt(run_dir / "forces.csv", delimiter=",", skiprows=1)
        assert not np.isnan(forces[:, 1]).any(), "Cd contains NaN"
        assert not np.isnan(forces[:, 2]).any(), "Cl contains NaN"
        # the run should have produced a finite mean lift
        meta = json.loads((run_dir / "run_metadata.json").read_text())
        assert np.isfinite(float(meta["cl_mean"]))
