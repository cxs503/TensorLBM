"""Two-phase Model H solver on a staggered MAC grid (torch implementation).

Model
-----
Order parameter ``phi`` in ``[-1, 1]`` (``+1`` liquid, ``-1`` gas) evolves by
Cahn-Hilliard advected by the flow::

    dphi/dt + u . grad phi = M lap(mu)
    mu = 4 beta phi (phi^2 - 1) - kappa lap(phi)

with ``beta = 3 sigma / (4 eta)`` and ``kappa = 3 sigma eta / 2``, so the
equilibrium profile is ``tanh(d/eta)``.  The flow is incompressible
Navier-Stokes on a MAC grid with variable viscosity, a CSF surface-tension
force, gravity and a Brinkman penalty for immersed solids::

    rho (du/dt + u.grad u) = -grad p + div(2 mu S) + F_s + rho g + F_pen
    div u = 0

Phase change is not modelled; liquid volume is conserved by construction.

Gas phase
---------
The gas is a real, locally compressible medium.  Its mass ``m_g = rho_g phi_g``
is advected with the same conservative MacCormack flux as ``phi``, and its
pressure is an equation of state evaluated **cell by cell**::

    p_g(x) = c_g^2 rho_g(x)

Nothing in the solver divides a total mass by a total volume.  When a pocket is
compressed its cells shrink, ``rho_g`` rises and ``p_g`` rises with it — the
pressure is a local field, not a diagnostic.  Two coupling modes exist:

``GasEOSConfig.couple``
    add ``-dp / (rho_g c_g^2 dt^2)`` to the pressure operator, i.e. let the gas
    absorb divergence through its own compressibility;
``GasEOSConfig.dirichlet``
    impose ``p = p_g`` on the gas side of the interface (ghost fluid) and solve
    for the liquid only.

Discretisation notes
--------------------
* ``phi`` is a **volume fraction**, so it is advected in advective form
  ``dphi/dt + u.grad phi``.  The conservative form differs by ``phi div u``,
  which under uniform compression pushes the gas below ``-1``; the clipped
  excess is the physical origin of "gas volume loss".
* The MacCormack predictor/corrector is followed by an extremum-preserving clip
  and a conservative liquid-volume correction that shifts the interface along
  its normal.
* The viscous term is ``div(mu (grad u + grad u^T))`` evaluated with central
  differences, not ``nu lap u``: ``mu`` jumps by ~75x across the interface and
  the missing ``grad mu . grad u`` term acts as a self-excited interface force.

Supported use
-------------
Two-dimensional, unit lattice, explicit in time; density ratio up to about 2:1;
low Mach (the projection enforces ``div u = 0`` exactly in the liquid).  This is
a research solver for air-pocket / water-entry benchmarks, not a general
compressible flow code.
"""

from __future__ import annotations

from typing import Optional

import torch

from .config import BodyConfig, CaseConfig, FluidConfig, GasEOSConfig, NumericsConfig
from .operators import (cell_divergence, connected_components, extrapolate_into_mask,
                        face_avg, face_diff, grad_center, lap_center, mac_divergence,
                        pad_edge, pad_x, pad_y, set_periodic_x, upwind_x, upwind_y)
from .poisson import solve_pressure, solve_pressure_dirichlet


class ModelH2D:
    """Stateful two-phase Model H solver.  One instance = one run."""

    def __init__(self, case: CaseConfig, phi: Optional[torch.Tensor] = None,
                 pressure: Optional[torch.Tensor] = None):
        self.case = case
        self.fluid: FluidConfig = case.fluid
        self.body: BodyConfig = case.body
        self.gas_cfg: GasEOSConfig = case.gas
        self.num: NumericsConfig = case.numerics
        self.dtype = getattr(torch, case.dtype)
        self.device = torch.device(case.device)
        self.nx, self.ny = case.nx, case.ny
        self.dt = self.num.dt
        self.R = float(self.body.radius)
        self.depth = float(self.body.depth)
        self.cy = float(self.body.y_start)
        self.cx = self.nx / 2.0
        self.vy = 0.0
        self.beta = self.fluid.beta
        self.kappa = self.fluid.kappa
        self.M = self.fluid.mobility
        self.rho_l, self.rho_g = self.fluid.rho_l, self.fluid.rho_g
        self.pen = self.body.pen
        self.g_acc = self.num.gravity
        self.periodic_x = bool(getattr(self.num, "periodic_x", False))
        self.bfx = float(getattr(self.num, "body_force_x", 0.0))
        self.flux_target = getattr(self.num, "flux_target", None)
        set_periodic_x(self.periodic_x)
        self.rho_solid = self.body.rho_solid

        yy = torch.arange(self.ny, dtype=self.dtype, device=self.device).reshape(-1, 1)
        xx = torch.arange(self.nx, dtype=self.dtype, device=self.device).reshape(1, -1)
        self.Y = yy.expand(self.ny, self.nx).clone()
        self.X = xx.expand(self.ny, self.nx).clone()

        eta = self.fluid.eta
        self.phi = (torch.tanh((self.Y - self.depth) / eta) * -1.0 if phi is None
                    else phi.clone())
        self.p = (torch.zeros((self.ny, self.nx), dtype=self.dtype, device=self.device)
                  if pressure is None else pressure.clone())
        self.ux = torch.zeros((self.ny, self.nx + 1), dtype=self.dtype, device=self.device)
        self.uy = torch.zeros((self.ny + 1, self.nx), dtype=self.dtype, device=self.device)
        self.chi = torch.zeros((self.ny, self.nx), dtype=self.dtype, device=self.device)
        self.Ubx = torch.zeros((self.ny, self.nx + 1), dtype=self.dtype, device=self.device)
        self.Uby = torch.zeros((self.ny + 1, self.nx), dtype=self.dtype, device=self.device)
        self.circle = torch.zeros((self.ny, self.nx), dtype=torch.bool, device=self.device)

        self.lid_on = self.body.lid is not None
        self.lid_y = float(self.body.lid[0]) if self.lid_on else 0.0
        self.lidx_on = getattr(self.body, "lid_x", None) is not None
        self.lidx0 = float(self.body.lid_x[0]) if self.lidx_on else 0.0
        self.vx = float(self.body.lid_x[1]) if self.lidx_on else 0.0
        if self.lid_on:
            self.vy = float(self.body.lid[1])
        self._lid_area = None
        self._wall_x = None
        self._wall_y = None
        self._Uwall_x = None
        self._Uwall_y = None
        self.mass_shift = 0.0
        self.Vliq_ref = None
        self.gas_eos = False
        self.eos_couple = self.gas_cfg.couple
        self.gf_dirichlet = self.gas_cfg.dirichlet
        self.gas_relax = self.gas_cfg.relax
        self.gas_transport = self.gas_cfg.transport
        self.eos_refresh_in_phi = self.gas_cfg.refresh_in_phi
        self.solid_bc = self.num.solid_bc
        self.no_prepcorr = self.num.no_prepcorr
        self.phi_fix = self.num.phi_fix
        self.phi_fix_mode = self.num.phi_fix_mode
        self.force_mode = self.num.force_mode
        self.fsmooth = self.num.fsmooth
        self.ksmooth = self.num.ksmooth
        self.mask_div = self.num.mask_div
        self.pen_before = self.num.pen_before
        self.csf_sign = self.num.csf_sign
        self.sharp_body = self.body.sharp
        self.t = 0
        self.fx = self.fy = 0.0
        self.fx_hist, self.fy_hist = [], []
        self.cy_hist, self.vy_hist = [], []
        self.gf_res = None

        self.refresh_body()
        self.phi0 = float(self.liquid_volume())
        if self.gas_cfg.enabled:
            self.enable_gas_eos()

    # ------------------------------------------------------------------ geometry
    def set_lid(self, y0: float, v: float = 0.0) -> "ModelH2D":
        """Plate at ``Y >= y0`` moving at ``v``.  Only a moving wall changes the
        domain volume, and without a volume change an enclosed gas cannot be
        compressed at all."""
        self.lid_on = True
        self.lid_y = float(y0)
        self.vy = float(v)
        self._lid_area = None
        self.refresh_body()
        return self

    def refresh_body(self) -> None:
        if self.lidx_on:
            self.circle = torch.zeros_like(self.chi, dtype=torch.bool)
            self.chi = (self.X <= self.lidx0).to(self.dtype)
            self.solid = self.chi > 0.5
            self.Ubx.zero_()
            self.Uby.zero_()
            return
        if self.lid_on:
            self.circle = torch.zeros_like(self.chi, dtype=torch.bool)
            self.chi = (self.Y >= self.lid_y).to(self.dtype)
            self.solid = self.chi > 0.5
            self.Ubx.zero_()
            self.Uby.zero_()
            return
        if self.R <= 0:
            self.circle.zero_()
            self.chi.zero_()
        else:
            r = torch.hypot(self.X - self.cx, self.Y - self.cy)
            self.circle = r < self.R
            if self.sharp_body:
                self.chi = (r < self.R).to(self.dtype)
            else:
                w = 1.25
                self.chi = torch.clamp(0.5 * (1.0 - torch.tanh((r - self.R) / w)), 0.0, 1.0)
        self.solid = self.chi > 0.5
        self.Ubx.zero_()
        self.Uby.zero_()

    def ubx_c(self) -> torch.Tensor:
        a = torch.zeros((self.ny, self.nx), dtype=self.dtype, device=self.device)
        if self.lidx_on:
            a = torch.where(self.X <= self.lidx0, torch.full_like(a, self.vx), a)
        return a

    def uby_c(self) -> torch.Tensor:
        a = torch.zeros((self.ny, self.nx), dtype=self.dtype, device=self.device)
        return torch.where(self.chi > 0.5, torch.full_like(a, self.vy), a)

    # ------------------------------------------------------------------ phase field
    def mu_of(self, phi: torch.Tensor) -> torch.Tensor:
        return 4.0 * self.beta * phi * (phi * phi - 1.0) - self.kappa * lap_center(phi)

    def csf_force(self, phi: torch.Tensor):
        gx, gy = grad_center(phi)
        gm = torch.hypot(gx, gy) + 1e-12
        nx_, ny_ = gx / gm, gy / gm
        pnx = pad_edge(nx_)
        pny = pad_edge(ny_)
        divn = (0.5 * (pnx[1:-1, 2:] - pnx[1:-1, :-2])
                + 0.5 * (pny[2:, 1:-1] - pny[:-2, 1:-1]))
        kap = -divn
        for _ in range(int(self.ksmooth)):
            ap = pad_edge(kap)
            kap = (0.25 * (ap[1:-1, 2:] + ap[1:-1, :-2] + ap[2:, 1:-1] + ap[:-2, 1:-1])
                   + 0.5 * ap[1:-1, 1:-1])
        c = self.csf_sign * 0.5 * self.fluid.sigma * kap
        return c * gx, c * gy

    def advance_phi(self, uxf: torch.Tensor, uyf: torch.Tensor) -> torch.Tensor:
        phi, dt = self.phi, self.dt
        # SSP-RK3 with a WENO5 face flux -- the same integrator the 3-D solver
        # uses.  The previous MacCormack pair was second order and closed with
        # ``clamp(phi_new, min(phi, p_pred), max(phi, p_pred))``, which pulled the
        # high-order update back towards the first-order predictor and cancelled
        # most of the WENO5 sharpening.
        divu = cell_divergence(uxf, uyf)

        adv = int(getattr(self.num, "adv_order", 5))

        def rhs(p):
            d = mac_divergence(p, uxf, uyf, reverse=False, order=adv)
            return -(d - p * divu)

        k1 = rhs(phi)
        p1 = phi + dt * k1
        k2 = rhs(p1)
        p2 = 0.75 * phi + 0.25 * (p1 + dt * k2)
        k3 = rhs(p2)
        phi_new = (1.0 / 3.0) * phi + (2.0 / 3.0) * (p2 + dt * k3)
        mu = self.mu_of(phi_new)
        phi_new = phi_new + dt * self.M * lap_center(mu)
        phi_new = torch.clamp(phi_new, -1.05, 1.05)

        if self.gas_eos and self.eos_refresh_in_phi:
            self.advect_gas(uxf, uyf, phi_new)

        if self.phi_fix:
            phi_new = self._conservative_liquid_fix(phi_new)

        m_sol = self.solid | (self.chi > 0.5)
        if bool(m_sol.any()):
            phi_new = extrapolate_into_mask(phi_new, m_sol, sweeps=1)
        return phi_new

    def _conservative_liquid_fix(self, phi_new: torch.Tensor) -> torch.Tensor:
        """Shift the interface along its normal so that liquid volume is exactly conserved.

        Clipping at ``+-1.05`` removes liquid every step; measured drift is
        7-12% of a small gas pocket.  Adding the deficit back in place with
        ``w = 1 - phi^2`` thickens the band and leaves the interface where it was,
        so the correction is applied as ``dphi = c |grad phi|`` instead, with
        ``c`` solved from ``dV_liq = 0.5 c sum|grad phi|``.

        The bookkeeping is deliberately **not** masked by ``chi``: when a piston
        eats a column of liquid, that liquid is frozen into the solid, not
        destroyed, so the total must still include it — otherwise the interface
        stops following the piston.
        """
        if self.lid_on:
            chi_frac = torch.clamp(self.Y + 0.5 - self.lid_y, 0.0, 1.0)
        else:
            chi_frac = self.chi
        fl = 1.0 - chi_frac
        m_new = float((0.5 * (phi_new + 1.0) * fl).sum())
        if self.Vliq_ref is None:
            self.Vliq_ref = float((0.5 * (self.phi + 1.0) * fl).sum())
        d = self.Vliq_ref - m_new
        if self.phi_fix_mode == "normal":
            gx, gy = grad_center(phi_new)
            gm = torch.sqrt(gx * gx + gy * gy) * fl
            den = 0.5 * float(gm.sum())
            if den > 1e-12:
                phi_new = phi_new + (d / den) * gm
                phi_new = torch.clamp(phi_new, -1.05, 1.05)
        else:
            w = torch.where(phi_new.abs() < 0.999, 1.0 - phi_new * phi_new,
                            torch.zeros_like(phi_new)) * (1.0 - self.chi)
            sw = float(w.sum())
            if sw > 1e-9:
                phi_new = phi_new + (2.0 * d / sw) * w
        return phi_new

    # ------------------------------------------------------------------ gas phase
    def enable_gas_eos(self, cg2: Optional[float] = None,
                       rho_g0: Optional[float] = None) -> "ModelH2D":
        """Turn on the local gas equation of state ``p_g = cg2 * rho_g``."""
        self.rho_g0 = float(self.case.rho_g0 if rho_g0 is None else rho_g0)
        self.cg2 = float(self.case.cg2 if cg2 is None else cg2)
        self.gas_eos = True
        self.pg0 = self.cg2 * self.rho_g0
        # the inventory must count gas cells only: phi is extrapolated into the
        # solid mask (and is -1 there when the body sits in gas), so an unmasked
        # fg puts a spurious 0.5*rho_g0 of mass into every solid cell.  Audit AD.
        solid = (self.chi > 0.5).to(self.phi.dtype)
        fg = torch.clamp((1.0 - self.phi) * 0.5, 0.0, 1.0) * (1.0 - solid)
        self.mg = self.rho_g0 * fg
        self.rho_g = torch.full_like(self.phi, self.rho_g0)
        self.pg = torch.full_like(self.phi, self.pg0)
        return self

    @staticmethod
    def _shift_bool(a, axis, step):
        n = a.shape[axis]
        if step > 0:
            return torch.cat([a.narrow(axis, 1, n - 1), a.narrow(axis, n - 1, 1)], axis)
        return torch.cat([a.narrow(axis, 0, 1), a.narrow(axis, 0, n - 1)], axis)

    def _advect_mass(self, uxf, uyf, fg):
        """Transport the gas *mass* and read ``rho = mg/fg`` off it (legacy)."""
        mg = self.mg
        p_pred = mg - self.dt * mac_divergence(mg, uxf, uyf, reverse=False)
        p_corr = p_pred - self.dt * mac_divergence(p_pred, uxf, uyf, reverse=True)
        mg_new = 0.5 * (mg + p_corr)
        mg_new = torch.clamp(mg_new, min=torch.minimum(mg, p_pred),
                             max=torch.maximum(mg, p_pred))
        mg_new = torch.clamp(mg_new, min=0.0)
        tot_old = float(mg.sum())
        tot_new = float(mg_new.sum())
        if tot_old > 1e-12 and tot_new > 1e-12:
            mg_new = mg_new * (tot_old / tot_new)
        self.mg = mg_new
        rg = torch.where(fg > 0.02, self.mg / torch.clamp(fg, min=0.02),
                         torch.full_like(fg, self.rho_g0))
        self.rho_g = torch.clamp(rg, 0.05 * self.rho_g0, 200.0 * self.rho_g0)

    def _advect_density(self, uxf, uyf, fg):
        """Transport the *density* field itself: ``drho/dt + div(rho u) = 0``.

        ``mg`` transport followed by ``rho = mg/fg`` divides by a noisy volume
        fraction: with ``fg`` as low as 0.02 in the interface band a small
        error in ``fg`` becomes a O(1) error in ``rho``.  Audit O measured the
        in-pocket pressure spread reaching 189% with ``relax=0`` for exactly
        this reason.  Here the density is advected directly, so its error is
        not amplified by ``fg``; the mass is recovered once from ``rho*fg``
        instead of the other way round.  Total mass is still conserved by the
        final rescale, which moves the whole field rather than dividing cell
        by cell.
        """
        rho = self.rho_g
        p_pred = rho - self.dt * mac_divergence(rho, uxf, uyf, reverse=False)
        p_corr = p_pred - self.dt * mac_divergence(p_pred, uxf, uyf, reverse=True)
        rn = 0.5 * (rho + p_corr)
        rn = torch.clamp(rn, min=torch.minimum(rho, p_pred),
                         max=torch.maximum(rho, p_pred))
        rn = torch.where(fg > 0.02, rn, torch.full_like(fg, self.rho_g0))
        rn = torch.clamp(rn, 0.05 * self.rho_g0, 200.0 * self.rho_g0)
        tot_old = float(self.mg.sum())
        tot_new = float((rn * fg).sum())
        if tot_old > 1e-12 and tot_new > 1e-12:
            rn = rn * (tot_old / tot_new)
        self.rho_g = rn
        self.mg = rn * fg

    def _relax_parcels(self, fg):
        """Quasi-static relaxation of ``rho`` inside each connected gas parcel."""
        a = float(self.gas_relax)
        rg = self.rho_g
        core = torch.clamp((fg - 0.5) * 2.0, 0.0, 1.0)
        band = fg > 0.02
        if float(core.sum()) <= 1e-9:
            return
        lab = connected_components(core > 0.5)
        rgn = rg.clone()
        nlab = int(lab.max().item())
        for i in range(1, nlab + 1):
            seed = lab == i
            m = seed
            for _ in range(4):
                m = (m | self._shift_bool(m, 0, +1) | self._shift_bool(m, 0, -1)
                     | self._shift_bool(m, 1, +1) | self._shift_bool(m, 1, -1)) & band
            if float((self.mg * m).sum()) <= 0.0:
                m = seed
            vg = float((fg * m).sum())
            if vg < 1e-9:
                continue
            mgc = float((self.mg * m).sum())
            rgn = torch.where(m, rgn + a * (mgc / vg - rgn), rgn)
            sv = float((rgn * fg * m).sum())
            if sv > 1e-30:
                rgn = torch.where(m, rgn * (mgc / sv), rgn)
        self.mg = torch.where(band, rgn * fg, self.mg)

    def advect_gas(self, uxf: torch.Tensor, uyf: torch.Tensor,
                   phi_new: Optional[torch.Tensor] = None) -> None:
        """Advance the gas state, then read ``rho_g`` and ``p_g`` off it.

        ``phi_new`` must be the *new* order parameter: refreshing ``rho_g`` with
        the old one makes the later liquid-volume correction treat compression
        as leakage and the gas can never compress.
        """
        ph = self.phi if phi_new is None else phi_new
        # The gas volume fraction must exclude the solid mask.  ``phi`` inside
        # an immersed body is *extrapolated* from the surrounding fluid (see
        # ``step``), so in a body surrounded by gas phi reaches -1 there and an
        # unmasked fg < 1.0 makes the relaxation treat the body interior as part
        # of the gas parcel: mass then flows into the solid, the parcel volume
        # is inflated, and the pocket pressure comes out wrong.  Audit AD.
        solid = (self.chi > 0.5).to(ph.dtype)
        fg = torch.clamp((1.0 - ph) * 0.5, 0.0, 1.0) * (1.0 - solid)
        if self.gas_transport == "density":
            self._advect_density(uxf, uyf, fg)
        else:
            self._advect_mass(uxf, uyf, fg)
        if self.gas_relax > 0.0:
            self._relax_parcels(fg)
            # rho and p must be re-read from the *relaxed* mass.  Assigning the
            # pre-relaxation field here made the relaxation lag one full step.
            rg = torch.where(fg > 0.02, self.mg / torch.clamp(fg, min=0.02),
                             torch.full_like(fg, self.rho_g0))
            self.rho_g = torch.clamp(rg, 0.05 * self.rho_g0, 200.0 * self.rho_g0)
        self.pg = self.cg2 * self.rho_g

    # ------------------------------------------------------------------ one step
    def step(self) -> None:
        dt = self.dt
        nx = self.nx

        rho = self.rho_g + 0.5 * (self.phi + 1.0) * (self.rho_l - self.rho_g)
        rho = torch.clamp(rho, min=1e-3)
        muv = self.fluid.mu_g + 0.5 * (self.phi + 1.0) * (self.fluid.mu_l - self.fluid.mu_g)

        rhx = face_avg(rho, 1)
        rhy = face_avg(rho, 0)

        ucx = 0.5 * (self.ux[:, :-1] + self.ux[:, 1:])
        ucy = 0.5 * (self.uy[:-1, :] + self.uy[1:, :])

        def div_tau(uc, vc, mc):
            """Divergence of the viscous stress, **compact in the normal direction**.

            The previous version nested two centre differences (``dudy`` over
            2*dy, then ``d(txy)/dy`` over another 2*dy).  The composition is a
            wide (4*dy) Laplacian whose null space contains the checkerboard
            mode, so odd and even rows decouple: the steady channel flow came
            out as a staircase (adjacent rows bitwise identical) with a factor
            two error on the wall row.

            Here every normal derivative is taken between *adjacent* rows, so
            the normal-direction operator is the ordinary 3-point Laplacian:
              * ``txx``/``tyy`` at centres, then averaged to their own faces and
                differenced there (compact, both directions);
              * ``txy`` at y-faces from ``uxc[j]-uxc[j-1]`` with the mirrored
                ghost ``uxc[-1] = -uxc[0]``, i.e. no-slip exactly at the wall;
              * ``txy`` at x-faces from a compact ``dv/dx`` and the face-averaged
                ``du/dy``.
            """
            ny, nx = self.ny, self.nx
            mux = face_avg(mc, 1)          # (ny, nx+1) viscosity on x-faces
            muy = face_avg(mc, 0)          # (ny+1, nx) viscosity on y-faces

            # ---- normal stresses at centres -> own faces -> compact difference
            txx_c = 2.0 * mc * face_diff(self.ux, 1)      # (ny, nx)
            tyy_c = 2.0 * mc * face_diff(self.uy, 0)      # (ny, nx)
            txx_x = face_avg(txx_c, 1)                    # (ny, nx+1)
            tyy_y = face_avg(tyy_c, 0)                    # (ny+1, nx)

            uxc = 0.5 * (self.ux[:, :-1] + self.ux[:, 1:])   # (ny, nx)
            uyc = 0.5 * (self.uy[:-1, :] + self.uy[1:, :])   # (ny, nx)

            # ---- txy on y-faces (ny+1, nx), compact in y
            du_y = torch.empty((ny + 1, nx), dtype=self.dtype, device=self.device)
            du_y[0] = 2.0 * uxc[0]                  # uxc[0] - (-uxc[0])
            du_y[1:ny] = uxc[1:] - uxc[:-1]
            du_y[ny] = -2.0 * uxc[ny - 1]           # (-uxc[-1]) - uxc[-1]
            q = pad_x(uyc)
            dvdx_x = q[:, 1:] - q[:, :-1]           # (ny, nx+1) dv/dx on x-faces
            dv_y = torch.empty_like(du_y)
            dv_y[0] = 0.5 * (dvdx_x[0, :-1] + dvdx_x[0, 1:])
            dv_y[1:ny] = 0.25 * (dvdx_x[:-1, :-1] + dvdx_x[:-1, 1:]
                                 + dvdx_x[1:, :-1] + dvdx_x[1:, 1:])
            dv_y[ny] = 0.5 * (dvdx_x[ny - 1, :-1] + dvdx_x[ny - 1, 1:])
            txy_y = muy * (du_y + dv_y)             # (ny+1, nx)

            # ---- txy on x-faces (ny, nx+1)
            p1 = torch.cat([-uxc[:1, :], uxc, -uxc[-1:, :]], dim=0)
            dudy_c = 0.5 * (p1[2:, :] - p1[:-2, :])          # (ny, nx)
            dudy_x = face_avg(dudy_c, 1)                     # (ny, nx+1)
            txy_x = mux * (dudy_x + dvdx_x)                  # (ny, nx+1)

            fx = (txx_x[:, 1:] - txx_x[:, :-1]) + (txy_y[1:, :] - txy_y[:-1, :])
            fy = (txy_x[:, 1:] - txy_x[:, :-1]) + (tyy_y[1:, :] - tyy_y[:-1, :])
            return fx, fy

        if self.force_mode == "kort":
            _mu = self.mu_of(self.phi)
            _gx, _gy = grad_center(self.phi)
            fsx, fsy = _mu * _gx, _mu * _gy
        else:
            fsx, fsy = self.csf_force(self.phi)
        if self.fsmooth:
            for a in (fsx, fsy):
                s = 0.25 * (torch.roll(a, 1, 0) + 2.0 * a + torch.roll(a, -1, 0))
                s = 0.25 * (torch.roll(s, 1, 1) + 2.0 * s + torch.roll(s, -1, 1))
                a.copy_(s)

        visx, visy = div_tau(ucx, ucy, muv)

        ax = -(upwind_x(ucx, ucx) + upwind_y(ucx, ucy)) + visx / rho + fsx / rho
        if self.bfx != 0.0:
            ax = ax + self.bfx
        ay = -(upwind_x(ucy, ucx) + upwind_y(ucy, ucy)) + visy / rho + fsy / rho - self.g_acc

        ux = self.ux.clone()
        uy = self.uy.clone()
        ax_f = torch.zeros_like(ux)
        ax_f[:, 1:-1] = 0.5 * (ax[:, :-1] + ax[:, 1:])
        if self.periodic_x:
            w0 = 0.5 * (ax[:, -1] + ax[:, 0])
            ax_f[:, 0] = w0
            ax_f[:, -1] = w0
        ay_f = torch.zeros_like(uy)
        ay_f[1:-1, :] = 0.5 * (ay[:-1, :] + ay[1:, :])

        ux[:, 1:-1] = ux[:, 1:-1] + dt * ax_f[:, 1:-1]
        if self.periodic_x:
            ux[:, 0] = ux[:, 0] + dt * ax_f[:, 0]
            ux[:, -1] = ux[:, -1] + dt * ax_f[:, -1]
        uy[1:-1, :] = uy[1:-1, :] + dt * ay_f[1:-1, :]

        gpx = torch.zeros_like(ux)
        gpx[:, 1:-1] = self.p[:, 1:] - self.p[:, :-1]
        if self.periodic_x:
            gpx[:, 0] = self.p[:, 0] - self.p[:, -1]
            gpx[:, -1] = gpx[:, 0]
        gpy = torch.zeros_like(uy)
        gpy[1:-1, :] = self.p[1:, :] - self.p[:-1, :]
        remove_old_grad = not (self.no_prepcorr and abs(self.g_acc) < 1e-14)
        if remove_old_grad:
            ux = ux - dt * gpx / rhx
            uy = uy - dt * gpy / rhy

        if self.periodic_x:
            wl = 0.5 * (ux[:, 0] + ux[:, -1])
            ux[:, 0] = wl
            ux[:, -1] = wl
        else:
            ux[:, 0] = 0.0
            ux[:, -1] = 0.0
        uy[0, :] = 0.0
        uy[-1, :] = 0.0

        chi_x = face_avg(self.chi, 1)
        chi_y = face_avg(self.chi, 0)
        if not self.periodic_x:
            chi_x[:, 0] = 1.0
            chi_x[:, -1] = 1.0
        chi_y[0, :] = 1.0
        chi_y[-1, :] = 1.0
        Ux = face_avg(self.ubx_c(), 1)
        Uy = face_avg(self.uby_c(), 0)

        rhx_s, rhy_s = rhx, rhy
        if self.solid_bc:
            if self.periodic_x:
                # face 0 and face nx are the same physical face: its right
                # neighbour is cell 0, its left neighbour is cell nx-1.
                cR = torch.cat([self.chi, self.chi[:, :1]], dim=1)
                cL = torch.cat([self.chi[:, -1:], self.chi[:, :-1],
                                self.chi[:, -1:]], dim=1)
            else:
                cR = torch.cat([self.chi, self.chi[:, -1:]], dim=1)
                cL = torch.cat([self.chi[:, :1], self.chi], dim=1)
            mx = (cL > 0.5) | (cR > 0.5)
            cN = torch.cat([self.chi, self.chi[-1:, :]], dim=0)
            cS = torch.cat([self.chi[:1, :], self.chi], dim=0)
            my_ = (cS > 0.5) | (cN > 0.5)
            ubx_c = self.ubx_c()
            uby_c = self.uby_c()
            if self.periodic_x:
                ubx_r = torch.cat([ubx_c, ubx_c[:, :1]], dim=1)
                ubx_l = torch.cat([ubx_c[:, -1:], ubx_c[:, :-1],
                                   ubx_c[:, -1:]], dim=1)
            else:
                ubx_r = torch.cat([ubx_c, ubx_c[:, -1:]], dim=1)
                ubx_l = torch.cat([ubx_c[:, :1], ubx_c], dim=1)
            ux_wall = torch.where(cR > 0.5, ubx_r, ubx_l)
            uby_n = torch.cat([uby_c, uby_c[-1:, :]], dim=0)
            uby_s = torch.cat([uby_c[:1, :], uby_c], dim=0)
            uy_wall = torch.where(cN > 0.5, uby_n, uby_s)
            ux = torch.where(mx, ux_wall, ux)
            uy = torch.where(my_, uy_wall, uy)
            self._wall_x, self._wall_y = mx, my_
            self._Uwall_x, self._Uwall_y = ux_wall, uy_wall
            if int(self.solid_bc) == 1:
                rhx_s = torch.where(mx, torch.full_like(rhx, 1e30), rhx)
                rhy_s = torch.where(my_, torch.full_like(rhy, 1e30), rhy)
                chi_x = torch.where(mx, torch.zeros_like(chi_x), chi_x)
                chi_y = torch.where(my_, torch.zeros_like(chi_y), chi_y)
        else:
            self._wall_x = self._wall_y = None

        div = cell_divergence(ux, uy) / dt
        if self.mask_div:
            div = div * (1.0 - self.chi)

        beta_eos = None
        if self.gas_eos and self.eos_couple:
            fg_ = torch.clamp((1.0 - self.phi) * 0.5, 0.0, 1.0)
            beta_eos = fg_ / (torch.clamp(self.rho_g, min=1e-3)
                              * max(self.cg2, 1e-9) * dt * dt)

        self.gf_res = None
        if self.gas_eos and self.eos_couple and self.gf_dirichlet:
            fg_d = torch.clamp((1.0 - self.phi) * 0.5, 0.0, 1.0)
            solid = self.chi > 0.5
            gas = (fg_d > 0.5) & (~solid)
            liq = (~gas) & (~solid)
            if bool(gas.any()) and bool(liq.any()):
                pgas_dir = torch.where(gas, self.pg - self.p, torch.zeros_like(self.pg))
                p_inc, res = solve_pressure_dirichlet(
                    div, rhx_s, rhy_s, liq, pgas_dir, p0=None,
                    iters=self.num.dirichlet_iters, tol=self.num.dirichlet_tol)
                self.gf_res = res
                dp = p_inc
                self.p = self.p + p_inc
            else:
                dp = solve_pressure(div, rhx, rhy, iters=self.num.pressure_iters, beta=beta_eos)
                self.p = self.p + dp
        else:
            dp = solve_pressure(div, rhx, rhy, iters=self.num.pressure_iters, beta=beta_eos)
            self.p = self.p + dp

        gpx[:, 1:-1] = dp[:, 1:] - dp[:, :-1]
        if self.periodic_x:
            gpx[:, 0] = dp[:, 0] - dp[:, -1]
            # wrap face nx must carry the *same* increment as face 0, otherwise
            # ux[:,0] and ux[:,nx] drift apart and the periodic face tears open.
            gpx[:, -1] = gpx[:, 0]
        gpy[1:-1, :] = dp[1:, :] - dp[:-1, :]
        ux = ux - dt * gpx / rhx
        uy = uy - dt * gpy / rhy
        if self.periodic_x:
            wl = 0.5 * (ux[:, 0] + ux[:, -1])
            ux[:, 0] = wl
            ux[:, -1] = wl
        else:
            ux[:, 0] = 0.0
            ux[:, -1] = 0.0
        uy[0, :] = 0.0
        uy[-1, :] = 0.0

        lam = self.pen / dt
        if self.pen_before:
            ux = (ux + lam * chi_x * Ux) / (1.0 + lam * chi_x)
            uy = (uy + lam * chi_y * Uy) / (1.0 + lam * chi_y)
            lam = self.pen / dt

        ux = (ux + lam * chi_x * Ux) / (1.0 + lam * chi_x)
        uy = (uy + lam * chi_y * Uy) / (1.0 + lam * chi_y)
        if self._wall_x is not None:
            ux = torch.where(self._wall_x, self._Uwall_x, ux)
            uy = torch.where(self._wall_y, self._Uwall_y, uy)
        if self.periodic_x:
            wl = 0.5 * (ux[:, 0] + ux[:, -1])
            ux[:, 0] = wl
            ux[:, -1] = wl
        else:
            ux[:, 0] = 0.0
            ux[:, -1] = 0.0
        uy[0, :] = 0.0
        uy[-1, :] = 0.0
        if self.flux_target is not None:
            # A periodic channel driven by a body force needs the linear pressure
            # ramp, which a periodic Poisson cannot represent (the k=0 mode is
            # removed).  Pinning the mean velocity supplies exactly that ramp.
            uc = 0.5 * (ux[:, :-1] + ux[:, 1:])
            ux = ux - (float(uc.mean()) - float(self.flux_target))
            wl = 0.5 * (ux[:, 0] + ux[:, -1])
            ux[:, 0] = wl
            ux[:, -1] = wl
        self.ux, self.uy = ux, uy

        if self.lidx_on:
            self.lidx0 += self.vx * dt
            self.refresh_body()
        elif self.lid_on:
            self.lid_y += self.vy * dt
            self.refresh_body()
            a_new = float(self.chi.sum())
            dA = 0.0 if self._lid_area is None else (a_new - self._lid_area)
            self._lid_area = a_new
            self.mass_shift = -self.rho_l * dA

        if self.R > 0:
            bm = self.chi > 0.5
            pex = self.p.clone()
            pex = extrapolate_into_mask(pex, bm, sweeps=6)
            gpx_c = torch.zeros_like(self.p)
            gpy_c = torch.zeros_like(self.p)
            gpx_c[:, 1:-1] = 0.5 * (pex[:, 2:] - pex[:, :-2])
            gpy_c[1:-1, :] = 0.5 * (pex[2:, :] - pex[:-2, :])
            self.fx = float(-gpx_c[bm].sum() + visx[bm].sum())
            self.fy = float(-gpy_c[bm].sum() + visy[bm].sum())
            m = self.rho_solid * self.body.area
            self.vy += (self.fy - m * self.g_acc) / m * dt
            self.cy += self.vy * dt
            self.refresh_body()
            self.fx_hist.append(self.fx)
            self.fy_hist.append(self.fy)
            self.cy_hist.append(self.cy)
            self.vy_hist.append(self.vy)

        self.phi = self.advance_phi(ux, uy)
        if self.gas_eos and not self.eos_refresh_in_phi:
            self.advect_gas(ux, uy, self.phi)
        self.t += 1

    # ------------------------------------------------------------------ diagnostics
    def liquid_volume(self) -> float:
        return float((((self.phi + 1.0) * 0.5)[self.chi < 0.5]).sum())

    def mass_drift(self) -> float:
        return 100.0 * (self.liquid_volume() / self.phi0 - 1.0)

    def gas_volume(self) -> float:
        """Total gas volume fraction ``sum (1 - phi)/2`` (diagnostic only)."""
        return float(torch.clamp((1.0 - self.phi) * 0.5, 0.0, 1.0).sum())

    def gas_mass(self) -> float:
        return float(self.mg.sum()) if self.gas_eos else float("nan")

    def gas_pressure_volume_average(self) -> float:
        """Volume average of the *local* EOS pressure, i.e. ``cg2 * sum(mg)/sum(fg)``.

        This is a post-processing average of a per-cell field, not the pressure
        used by the solver.
        """
        fg = torch.clamp((1.0 - self.phi) * 0.5, 0.0, 1.0)
        v = float(fg.sum())
        return self.cg2 * float(self.mg.sum()) / v if v > 0 else float("nan")

    def max_speed(self) -> float:
        return max(float(self.ux.abs().max()), float(self.uy.abs().max()))
