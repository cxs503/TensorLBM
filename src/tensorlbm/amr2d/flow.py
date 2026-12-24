"""Eight-level nested refinement for the two-dimensional vorticity equation.

Every block solves::

    omega_t + J(psi, omega) = nu lap(omega) - chi omega / tau
    lap(psi) = -omega,        u = dpsi/dy,   v = -dpsi/dx

with

* ``J`` the Arakawa Jacobian (the mean of its three second-order forms), which
  conserves energy and enstrophy and needs only the eight neighbours.  It is
  used instead of an upwind flux because at eight levels the coarse block is
  badly under-resolved near the body and an upwind scheme there would add
  numerical diffusion exactly where the refinement is supposed to remove it;
* the wall vorticity from the Thom relation ``omega_w = -2 (psi_w - psi_1)/h^2``;
* an immersed body penalised by the implicit sink ``omega / (1 + dt chi / tau)``
  with ``tau = tau_scale h^2 / nu``.  Inside a body ``omega -> 0`` and ``psi`` is
  then harmonic with a no-slip boundary, so ``u -> 0``; the residual slip is
  measured by :meth:`AMRFlow.body_slip` rather than assumed.

Block coupling is a nested sweep, coarse to fine, with sub-cycling:

* level ``l`` takes ``2**l`` steps per level-0 step with ``dt_l = dt_0 / 2**l``,
  so the Courant and diffusion numbers are identical on every level;
* the single halo node of level ``l`` is interpolated from level ``l-1`` and in
  time between the parent's start and end states;
* when a level has finished its sub-steps its vorticity is restricted onto the
  parent (full weighting) and the parent's stream function is re-solved, so the
  coarse block leaves the step consistent with the fine one.

This is one nested sweep per step, not a full recursive Berger-Colella scheme:
there is no re-flux of the coarse flux through the interface.  The coupling is
therefore first order in time, which is why the verification in
``docs/amr2d.md`` measures the shedding frequency against the level count and
against a single-grid run rather than against an analytic solution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from .grid import Hierarchy
from .poisson import psi_channel, psi_periodic, psi_rect, velocity_from_psi

PAD = 1


# ------------------------------------------------------------------- stencils
def arakawa_jacobian(psi: np.ndarray, om: np.ndarray, h: float) -> np.ndarray:
    """``J(psi, omega) = psi_x omega_y - psi_y omega_x``, Arakawa's average.

    ``psi`` and ``om`` are halo-extended by one node; the result is on the
    interior.
    """
    p = psi
    w = om
    c = (slice(1, -1), slice(1, -1))
    # J1
    j1 = ((p[1:-1, 2:] - p[1:-1, :-2]) * (w[2:, 1:-1] - w[:-2, 1:-1])
          - (p[2:, 1:-1] - p[:-2, 1:-1]) * (w[1:-1, 2:] - w[1:-1, :-2]))
    # J2
    j2 = ((p[1:-1, 2:]) * (w[2:, 2:] - w[:-2, 2:])
          - (p[1:-1, :-2]) * (w[2:, :-2] - w[:-2, :-2])
          - (p[2:, 1:-1]) * (w[2:, 2:] - w[2:, :-2])
          + (p[:-2, 1:-1]) * (w[:-2, 2:] - w[:-2, :-2]))
    # J3
    j3 = ((w[2:, 1:-1]) * (p[2:, 2:] - p[2:, :-2])
          - (w[:-2, 1:-1]) * (p[:-2, 2:] - p[:-2, :-2])
          - (w[1:-1, 2:]) * (p[2:, 2:] - p[:-2, 2:])
          + (w[1:-1, :-2]) * (p[2:, :-2] - p[:-2, :-2]))
    return (j1 + j2 + j3) / (3.0 * 4.0 * h ** 2)


def laplacian(f: np.ndarray, h: float) -> np.ndarray:
    return ((f[1:-1, 2:] + f[1:-1, :-2] + f[2:, 1:-1] + f[:-2, 1:-1]
             - 4.0 * f[1:-1, 1:-1]) / h ** 2)


# ----------------------------------------------------------------------- state
@dataclass
class LevelState:
    omega: np.ndarray
    psi: np.ndarray
    psi_old: np.ndarray
    omega_old: np.ndarray
    chi: np.ndarray

    @property
    def shape(self):
        return self.omega.shape


class AMRFlow:
    def __init__(self, hier: Hierarchy, nu: float, flux: float = 0.0,
                 inside: Optional[Callable] = None,
                 tau_scale: float = 0.05,
                 mode: str = "channel"):
        self.hier = hier
        self.nu = float(nu)
        self.flux = float(flux)
        self.tau_scale = float(tau_scale)
        self.mode = mode
        self.levels: List[LevelState] = []
        self.inside = inside
        for l in range(hier.nlevels):
            ny, nx = hier.shape(l)
            chi = np.zeros((ny, nx)) if inside is None else \
                hier.mask(l, inside).astype(float)
            self.levels.append(LevelState(np.zeros((ny, nx)), np.zeros((ny, nx)),
                                          np.zeros((ny, nx)), np.zeros((ny, nx)),
                                          chi))
        self.t = 0.0
        self.nstep = 0
        for l in range(hier.nlevels):
            self._solve_psi(l, np.zeros(hier.shape(l)), frac=0.0)
        self.history: List[dict] = []

    # ------------------------------------------------------------------ solves
    def _solve_psi(self, l: int, om: np.ndarray, frac: float) -> np.ndarray:
        st = self.levels[l]
        h = self.hier.dx(l)
        if l == 0:
            if self.mode == "periodic":
                return psi_periodic(om, h)
            return psi_channel(om, h, 0.0, self.flux)
        par = self.levels[l - 1]
        ps_h = self.hier.prolong(l, (1 - frac) * par.psi_old + frac * par.psi,
                                 pad=PAD)
        ny, nx = om.shape
        return psi_rect(om, h, ps_h[0, 1:-1], ps_h[-1, 1:-1],
                        ps_h[1:-1, 0], ps_h[1:-1, -1])

    def _extended(self, l: int, frac: float) -> Tuple[np.ndarray, np.ndarray]:
        """Halo-extended ``psi`` and ``omega`` consistent with the parent."""
        st = self.levels[l]
        h = self.hier.dx(l)
        if l == 0 and self.mode == "periodic":
            return np.pad(st.psi, PAD, mode="wrap"), np.pad(st.omega, PAD, mode="wrap")
        if l == 0:
            ps = np.pad(st.psi, PAD, mode="wrap")
            ps[:PAD, :] = 0.0
            ps[-PAD:, :] = self.flux
            om = np.pad(st.omega, PAD, mode="wrap")
            # one-sided second-order vorticity on a wall that carries a node:
            # omega_w = -(8 psi_1 - psi_2 - 7 psi_w) / (2 h^2)
            om[:PAD, 1:-1] = -(8.0 * st.psi[0, :] - st.psi[1, :]) / (2.0 * h ** 2)
            om[-PAD:, 1:-1] = -(8.0 * st.psi[-1, :] - st.psi[-2, :]
                                - 7.0 * self.flux) / (2.0 * h ** 2)
            om[:PAD, 0] = om[:PAD, 1]
            om[:PAD, -1] = om[:PAD, -2]
            om[-PAD:, 0] = om[-PAD:, 1]
            om[-PAD:, -1] = om[-PAD:, -2]
            return ps, om
        par = self.levels[l - 1]
        ps = self.hier.prolong(l, (1 - frac) * par.psi_old + frac * par.psi, pad=PAD)
        om = self.hier.prolong(l, (1 - frac) * par.omega_old + frac * par.omega,
                               pad=PAD)
        return ps, om

    def _rhs(self, l: int, om: np.ndarray, psi: np.ndarray, frac: float) -> np.ndarray:
        h = self.hier.dx(l)
        ps_h, om_h = self._extended(l, frac)
        ps_h[PAD:-PAD, PAD:-PAD] = psi
        om_h[PAD:-PAD, PAD:-PAD] = om
        return -arakawa_jacobian(ps_h, om_h, h) + self.nu * laplacian(om_h, h)

    # ---------------------------------------------------------------- stepping
    def step_level(self, l: int, dt: float, frac0: float, frac1: float) -> None:
        """Two-stage Runge-Kutta (Heun) on one block."""
        st = self.levels[l]
        h = self.hier.dx(l)
        tau = self.tau_scale * h ** 2 / max(self.nu, 1e-12)
        damp = 1.0 / (1.0 + dt * st.chi / tau)
        om0 = st.omega.copy()
        st.psi_old = st.psi.copy()
        st.omega_old = om0.copy()

        psi0 = self._solve_psi(l, om0, frac0)
        st.psi = psi0
        k1 = self._rhs(l, om0, psi0, frac0)
        om1 = (om0 + dt * k1) * damp

        psi1 = self._solve_psi(l, om1, frac1)
        st.psi = psi1
        k2 = self._rhs(l, om1, psi1, frac1)
        st.omega = 0.5 * om0 + 0.5 * ((om1 + dt * k2) * damp)
        st.psi = self._solve_psi(l, st.omega, frac1)

    def step(self, dt0: float, restrict: bool = True) -> None:
        """One step of the whole hierarchy."""
        self.step_level(0, dt0, 0.0, 1.0)
        for l in range(1, self.hier.nlevels):
            hl = self.hier.dx(l)
            # explicit diffusion sets the step on refined levels: h^2/(4 nu)
            sub = max(2 ** l, int(np.ceil(dt0 * self.nu / (0.2 * hl * hl))), 1)
            dtl = dt0 / sub
            for s in range(sub):
                self.step_level(l, dtl, s / sub, (s + 1) / sub)
            if restrict:
                ps_h = np.pad(self.levels[l].psi, PAD, mode="edge")
                om_h = np.pad(self.levels[l].omega, PAD, mode="edge")
                self.hier.restrict(l, ps_h, self.levels[l - 1].psi)
                self.hier.restrict(l, om_h, self.levels[l - 1].omega)
                stp = self.levels[l - 1]
                stp.psi = self._solve_psi(l - 1, stp.omega, 1.0)
        self.t += dt0
        self.nstep += 1

    # -------------------------------------------------------------- diagnostics
    def wake_probe(self, x: float, y: float) -> Tuple[float, float]:
        b = self.hier.block(0)
        h = self.hier.dx(0)
        i = int(round(x / h - b.i0))
        j = int(round(y / h - b.j0))
        i = min(max(i, 1), b.nx - 2)
        j = min(max(j, 1), b.ny - 2)
        st = self.levels[0]
        ps = np.pad(st.psi, PAD, mode="wrap")
        u, v = velocity_from_psi(ps, h)
        return float(u[j, i]), float(v[j, i])

    def body_slip(self, l: int = None) -> float:
        """Largest node velocity inside the body on the finest body level."""
        if self.inside is None:
            return 0.0
        l = self.hier.nlevels - 1 if l is None else l
        st = self.levels[l]
        h = self.hier.dx(l)
        ps = np.pad(st.psi, PAD, mode="edge")
        u, v = velocity_from_psi(ps, h)
        m = st.chi > 0.5
        if not m.any():
            return 0.0
        return float(np.sqrt(u[m] ** 2 + v[m] ** 2).max())
