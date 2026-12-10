"""Free-energy (Swift et al. 1996) binary-fluid LBM for a *closed* stratified channel.

This is the migration target selected by the round-4/round-5 work on the
``GAP-LBM-MCMP-POISEUILLE`` ledger (``docs/MCMP_STRATIFIED_POISEUILLE_R4.md`` §6,
``docs/MCMP_STRATIFIED_POISEUILLE_R5_FREE_ENERGY_SELECTION.md``): the pseudopotential
(Shan-Chen two-component) model cannot meet the static-interface spurious-current gate
``S_ifc < 0.005 u_max`` because its residual is a *bulk* vertical motion driven by the
wall-viscosity asymmetry and the absence of a surface tension holding the flat interface
at mechanical equilibrium.  The free-energy binary model (Cahn-Hilliard convection-
diffusion + pressure tensor embedded in the equilibrium) has a *consistent* pressure
tensor, so the flat interface is in mechanical equilibrium and the spurious current
decays to the round-off floor (R5: 1e-9 in float64).

Geometry / boundary conditions (the closed-channel variant of
:mod:`tensorlbm.phasefield.free_energy_pressure`, which is fully periodic):

* **x-direction**: periodic (the flow is x-periodic and uniform in x by symmetry).
* **y-direction**: half-way bounce-back walls on rows ``0`` and ``ny-1`` (no-slip for
  the fluid distribution ``f``; zero normal flux for the order-parameter distribution
  ``g``).  The no-slip planes sit at ``y = 0.5`` and ``y = ny - 1.5``, so the effective
  channel height is ``H = ny - 2`` (the same half-way convention the Shan-Chen
  wall-calibration control measured for the post-streaming bounce-back path).
* **body force**: a uniform streamwise body force ``G_x`` per unit volume, applied to
  the fluid distribution ``f`` with the Guo (2002) source term.  The order-parameter
  distribution ``g`` is *not* directly forced (it is advected with the fluid and
  diffuses via the Cahn-Hilliard mobility).

The discrete kernels (equilibrium, chemical potential, pressure tensor, nine-point
isotropic gradient/Laplacian) are identical to
:mod:`tensorlbm.phasefield.free_energy_pressure` (sailfish semantics); only the
streaming (half-way bounce-back in y) and the forcing (Guo source) are new.

References
----------
Swift, Orlandini, Osborn & Yeomans, PRL 78, 19 (1996).
Guo, Zheng & Shi, PRE 65, 046308 (2002).
sailfish-team/sailfish (LGPL3) ``sym_equilibrium.py`` / ``lb_binary.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .free_energy_pressure import (
    W_STD,
    FreeEnergyBinaryParams,
    chemical_potential,
    equilibrium_f,
    equilibrium_g,
    grad_lap,
)
from ..d2q9 import OPPOSITE

#: D2Q9 velocities (same order as free_energy_pressure.CX/CY).
_CX = (0, 1, 0, -1, 0, 1, -1, -1, 1)
_CY = (0, 0, 1, 0, -1, 1, 1, -1, -1)


@dataclass
class ClosedChannelConfig:
    """Configuration for the closed stratified channel."""

    ny: int = 49
    nx: int = 4
    A: float = 0.1
    kappa: float = 0.2
    Gamma: float = 0.05
    tau_f: float = 1.0
    tau_f_top: float | None = None  # viscosity of the phi=+1 (top) component
    tau_f_bottom: float | None = None  # viscosity of the phi=-1 (bottom) component
    tau_phi: float = 2.0
    G_x: float = 0.0
    rho0: float = 1.0
    y0: float | None = None  # interface position (default: mid-channel)
    dtype: torch.dtype = torch.float64
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    @property
    def params(self) -> FreeEnergyBinaryParams:
        return FreeEnergyBinaryParams(
            A=self.A,
            kappa=self.kappa,
            Gamma=self.Gamma,
            tau_f=self.tau_f,
            tau_phi=self.tau_phi,
        )

    @property
    def xi(self) -> float:
        return (2.0 * self.kappa / self.A) ** 0.5


class FreeEnergyClosedChannel:
    """Closed stratified channel with half-way bounce-back walls and body force."""

    def __init__(self, cfg: ClosedChannelConfig):
        self.cfg = cfg
        dt, dev = cfg.dtype, cfg.device
        self.cx = torch.tensor(_CX, dtype=dt, device=dev).view(9, 1, 1)
        self.cy = torch.tensor(_CY, dtype=dt, device=dev).view(9, 1, 1)
        self.w = torch.tensor(W_STD, dtype=dt, device=dev).view(9, 1, 1)
        self.opp = OPPOSITE.to(dev)
        self.f = torch.zeros((9, cfg.ny, cfg.nx), dtype=dt, device=dev)
        self.g = torch.zeros((9, cfg.ny, cfg.nx), dtype=dt, device=dev)
        self.phi = torch.zeros((cfg.ny, cfg.nx), dtype=dt, device=dev)
        self.step_count = 0
        # wall mask (rows 0 and ny-1)
        self.wall = torch.zeros(cfg.ny, cfg.nx, dtype=torch.bool, device=dev)
        self.wall[0, :] = True
        self.wall[-1, :] = True

    def tau_f_field(self, phi):
        """Composition-dependent relaxation time.

        ``tau_f(phi) = 0.5 (tau_top + tau_bot) + 0.5 (tau_top - tau_bot) phi`` so that
        ``phi = +1`` (top) gives ``tau_f_top`` and ``phi = -1`` (bottom) gives
        ``tau_f_bottom``.  With both ``None`` it falls back to the uniform ``tau_f``.
        """
        cfg = self.cfg
        if cfg.tau_f_top is None or cfg.tau_f_bottom is None:
            return torch.full_like(phi, cfg.tau_f)
        return (
            0.5 * (cfg.tau_f_top + cfg.tau_f_bottom)
            + 0.5 * (cfg.tau_f_top - cfg.tau_f_bottom) * phi
        )

    # ------------------------------------------------------------------ setup
    def init_stratified(self, y0: float | None = None) -> None:
        """Equilibrium start: ``phi = tanh((y - y0)/xi)`` with ``u = 0``.

        The order parameter is ``phi in [-1, +1]`` (``+1`` = component A, ``-1`` =
        component B).  The interface is at ``y = y0`` (default: mid-channel).
        """
        cfg = self.cfg
        p = cfg.params
        if y0 is None:
            y0 = 0.5 * (cfg.ny - 1)
        y = torch.arange(cfg.ny, dtype=cfg.dtype, device=cfg.device).view(cfg.ny, 1)
        self.phi = torch.tanh((y - y0) / cfg.xi).expand(cfg.ny, cfg.nx).contiguous()
        rho = torch.full_like(self.phi, cfg.rho0)
        gx, gy, lap = grad_lap(self.phi)
        mu = chemical_potential(self.phi, lap, p.A, p.kappa)
        zeros = torch.zeros_like(rho)
        self.f = equilibrium_f(rho, zeros, zeros, self.phi, gx, gy, lap, p.A, p.kappa)
        self.g = equilibrium_g(self.phi, zeros, zeros, mu, p.Gamma)
        self.step_count = 0

    # ------------------------------------------------------------- operators
    def macroscopic(self):
        """Return ``(rho, ux, uy, phi)`` from the populations (force-corrected velocity)."""
        cfg = self.cfg
        rho = self.f.sum(0)
        phi = self.g.sum(0)
        jx = (self.f * self.cx).sum(0)
        jy = (self.f * self.cy).sum(0)
        # force-corrected velocity (Guo): u* = j/rho + F/(2 rho)
        rho_s = torch.clamp(rho, min=1e-12)
        ux = jx / rho_s + 0.5 * cfg.G_x / rho_s
        uy = jy / rho_s
        return rho, ux, uy, phi

    # ------------------------------------------------------------------ step
    def step(self) -> None:
        cfg = self.cfg
        p = cfg.params
        rho, ux, uy, phi = self.macroscopic()
        gx, gy, lap = grad_lap(phi)
        mu = chemical_potential(phi, lap, p.A, p.kappa)

        # fluid equilibrium (pressure tensor embedded)
        feq = equilibrium_f(rho, ux, uy, phi, gx, gy, lap, p.A, p.kappa)
        # order-parameter equilibrium
        geq = equilibrium_g(phi, ux, uy, mu, p.Gamma)

        # BGK collision (composition-dependent relaxation time for f)
        tau_f = self.tau_f_field(phi)
        f_post = self.f - (self.f - feq) / tau_f
        g_post = self.g - (self.g - geq) / p.tau_phi

        # Guo source on the fluid distribution (body force)
        if cfg.G_x != 0.0:
            fx = cfg.G_x
            fy = 0.0
            cu = self.cx * ux.view(1, *ux.shape) + self.cy * uy.view(1, *uy.shape)
            ciF = self.cx * fx + self.cy * fy
            uF = (ux * fx + uy * fy).view(1, *ux.shape)
            src = (1.0 - 0.5 / tau_f) * self.w * (3.0 * ciF + 9.0 * cu * ciF - 3.0 * uF)
            f_post = f_post + src

        # streaming: periodic in x and y, then half-way bounce-back on the wall rows
        f_new = self._stream(f_post)
        g_new = self._stream(g_post)
        # half-way bounce-back on the wall rows (no-slip for f, zero normal flux for g)
        f_new = torch.where(self.wall.unsqueeze(0), f_new[self.opp], f_new)
        g_new = torch.where(self.wall.unsqueeze(0), g_new[self.opp], g_new)

        self.f, self.g = f_new, g_new
        self.phi = g_new.sum(0)
        self.step_count += 1

    def _stream(self, f_post):
        """Pull-streaming with periodic wrap in both x and y."""
        ny, nx = f_post.shape[-2], f_post.shape[-1]
        out = torch.empty_like(f_post)
        out[0] = f_post[0]
        for i in range(1, 9):
            dx, dy = _CX[i], _CY[i]
            out[i] = torch.roll(torch.roll(f_post[i], dx, dims=1), dy, dims=0)
        return out
