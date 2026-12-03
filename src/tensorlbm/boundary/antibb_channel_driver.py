"""Production driver: wall-bounded 2D channel with the Inamuro ABB wet-node BC.

This is the *integration point* that makes the anti-bounceback (Inamuro)
wet-node Dirichlet-velocity boundary condition of
:mod:`tensorlbm.boundary.antibb_wetnode` available to production runs.  It
composes the main solver's production streaming kernel
(:func:`tensorlbm.solver.stream`) with the ABB rule, so a wall-bounded channel
with a *prescribed* (possibly moving) wall velocity can be marched with the
library's own kernels instead of a self-contained verification harness.

Why a dedicated driver
----------------------
The main solver (:mod:`tensorlbm.solver`) is periodic by construction and
deliberately applies no wall rule ("use ``tensorlbm.boundary`` for that, on top
of this step").  Wall-bounded runs therefore live in the boundary layer.  This
driver follows the same pattern as the force-corrected NEBB kernel
(:mod:`tensorlbm.nebb_bodyforce`): a small, self-contained stepper that reuses
the production streaming kernel and applies one boundary rule on top.

What the driver does each step
------------------------------
1. macroscopic ``(rho, u)`` from the populations;
2. prescribe the wall velocity ``u_wall`` on the wet nodes *in the collision
   equilibrium* (a wet node carrying a Dirichlet velocity must collide with the
   prescribed value, otherwise the Dirichlet value is never enforced -- the
   measured drift is documented in
   ``docs/antibb_wetnode_verification_20261113.md``);
3. BGK collision (with optional Guo body force for pressure-driven flow);
4. streaming with the production :func:`tensorlbm.solver.stream` kernel;
5. :func:`~tensorlbm.boundary.antibb_wetnode.apply_antibb_wetnode` on the wet
   rows, which overwrites exactly the populations that would stream in from
   outside the domain.

The no-slip surface sits *on* the wet node (effective wall offset ``0``), so a
channel bounded by wet rows ``0`` and ``ny-1`` has hydraulic width ``ny - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from tensorlbm.d2q9 import C, OPPOSITE, equilibrium, macroscopic
from tensorlbm.solver import stream as _production_stream
from tensorlbm.boundary.antibb_wetnode import (
    apply_antibb_wetnode,
    bottom_top_normals,
    wall_density_from_fluid,
)

__all__ = ["AntibbChannelConfig", "AntibbChannelSolver"]


@dataclass
class AntibbChannelConfig:
    """Geometry and physics of a wall-bounded 2D channel (ABB wet-node walls).

    Rows ``0`` and ``ny-1`` are wet boundary nodes carrying the prescribed wall
    velocity; the streamwise direction ``x`` is periodic.
    """

    ny: int = 33
    nx: int = 16
    tau: float = 0.65
    force: float = 0.0          # streamwise body force density (Guo forcing)
    u_wall_bottom: float = 0.0  # x-velocity prescribed on row 0
    u_wall_top: float = 0.0     # x-velocity prescribed on row ny-1
    rho0: float = 1.0
    rho_mode: str = "one"       # "one" | "extrapolate"
    closure: str = "exact"      # "exact" | "linear" | "none"
    dtype: torch.dtype = torch.float64
    device: str = "cpu"

    @property
    def nu(self) -> float:
        return (self.tau - 0.5) / 3.0

    @property
    def hydraulic_width(self) -> float:
        """Distance between the two no-slip surfaces (lattice units)."""
        return float(self.ny - 1)  # ABB: wall on the node plane, offset 0


class AntibbChannelSolver:
    """Wall-bounded 2D channel solver with the Inamuro ABB wet-node BC.

    Reuses the main solver's production streaming kernel
    (:func:`tensorlbm.solver.stream`) and applies the ABB rule on top, so the
    boundary condition is exercised through the library's own kernels.

    Example
    -------
    >>> cfg = AntibbChannelConfig(ny=17, nx=8, tau=0.8, u_wall_bottom=0.05)
    >>> solver = AntibbChannelSolver(cfg)
    >>> for _ in range(20000):
    ...     solver.step()
    >>> rho, ux, uy = solver.macroscopic()
    """

    def __init__(self, cfg: AntibbChannelConfig):
        if cfg.ny < 4:
            raise ValueError("need at least 4 rows (2 wall rows + 2 fluid rows)")
        if cfg.tau <= 0.5:
            raise ValueError("tau must exceed 0.5 for a positive viscosity")
        if cfg.rho_mode not in ("one", "extrapolate"):
            raise ValueError(f"unknown rho_mode {cfg.rho_mode!r}")
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        dt = cfg.dtype
        self.c = C.to(device=self.device, dtype=dt)
        self.w = torch.tensor([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4,
                              device=self.device, dtype=dt)
        self.opp = OPPOSITE.to(device=self.device)

        ny, nx = cfg.ny, cfg.nx
        self.wet = torch.zeros((ny, nx), dtype=torch.bool, device=self.device)
        self.wet[0, :] = True
        self.wet[-1, :] = True
        self.normals = bottom_top_normals(ny, nx, dtype=dt, device=self.device)

        self.u_wall = torch.zeros((ny, nx, 2), device=self.device, dtype=dt)
        self.u_wall[0, :, 0] = cfg.u_wall_bottom
        self.u_wall[-1, :, 0] = cfg.u_wall_top

        self.f = equilibrium(
            torch.full((ny, nx), cfg.rho0, device=self.device, dtype=dt),
            torch.zeros((ny, nx), device=self.device, dtype=dt),
            torch.zeros((ny, nx), device=self.device, dtype=dt),
        ).to(device=self.device, dtype=dt)
        self.mass0 = float(self.f.sum())
        self.step_count = 0

    # ------------------------------------------------------------------
    def macroscopic(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(rho, ux, uy)`` of the current populations."""
        return macroscopic(self.f)

    def step(self) -> None:
        """Advance the channel by one BGK timestep with the ABB wet-node BC."""
        cfg = self.cfg
        dt = cfg.dtype
        c = self.c
        w = self.w
        cx = c[:, 0].view(-1, 1, 1)
        cy = c[:, 1].view(-1, 1, 1)
        wb = w.view(-1, 1, 1)

        rho, ux, uy = macroscopic(self.f)
        g = float(cfg.force)
        if g != 0.0:
            # Guo (1997) half-force correction: the equilibrium must be built
            # from the *physical* velocity u + F/(2 rho), or the forced flow
            # stalls at the wrong profile (measured: u_max 0.0072 vs 0.02).
            rho_safe = torch.clamp(rho, min=1e-12)
            ux = ux + 0.5 * g / rho_safe
        # prescribe the wall velocity in the collision equilibrium (a wet node
        # carrying a Dirichlet velocity must collide with the prescribed value)
        uwx = self.u_wall[..., 0]
        uwy = self.u_wall[..., 1]
        ux = torch.where(self.wet, uwx, ux)
        uy = torch.where(self.wet, uwy, uy)

        u_sq = ux * ux + uy * uy
        cu = cx * ux + cy * uy
        feq = wb * rho.unsqueeze(0) * (
            1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u_sq.unsqueeze(0)
        )

        f_post = self.f - (self.f - feq) / cfg.tau
        if g != 0.0:
            guo = 1.0 - 1.0 / (2.0 * cfg.tau)
            force_i = wb * g
            f_post = f_post + guo * (
                3.0 * force_i * (cx - ux.unsqueeze(0)) + 9.0 * cu * force_i * cx
            )

        # production streaming kernel (tensorlbm.solver.stream)
        f_streamed = _production_stream(f_post)

        rho_w = (
            wall_density_from_fluid(f_streamed, self.wet, self.normals)
            if cfg.rho_mode == "extrapolate"
            else cfg.rho0
        )
        self.f = apply_antibb_wetnode(
            f_post, f_streamed, self.wet, self.normals, self.u_wall, rho_w,
            closure=cfg.closure, velocities=c, weights=w, opposite=self.opp,
        )
        self.step_count += 1

    @property
    def mass_drift(self) -> float:
        return (float(self.f.sum()) - self.mass0) / self.mass0
