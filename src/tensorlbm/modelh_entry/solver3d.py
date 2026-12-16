"""Three-dimensional two-phase Model H solver on a staggered MAC grid.

Model
-----
Identical physics to the 2-D solver (:mod:`tensorlbm.modelh_entry.solver`), lifted
to three dimensions::

    dphi/dt + u.grad phi = M lap(mu)
    mu = 4 beta phi (phi^2 - 1) - kappa lap(phi)
    rho (du/dt + u.grad u) = -grad p + div(2 mu S) + F_s + rho g + F_pen
    div u = 0

The gas phase is again a real medium with its own mass and a **cell-local**
equation of state ``p_g = c_g^2 rho_g``.  Nothing is divided by a total volume;
compression works because the cells holding the gas actually shrink.

What changed relative to 2-D
----------------------------
* Six faces instead of four, three velocity components, 7-point Laplacian.
* The capillary pressure jump doubles: ``dp = sigma (1/R1 + 1/R2)``, so a sphere
  gives ``2 sigma / R``.  That is the quantitative check used in
  :func:`tensorlbm.modelh_entry.benchmarks3d.laplace_case3d`.
* The parcel labelling for the gas relaxation is 6-connected in 3-D.
* Cost per cell is ~1.5x the 2-D cost per cell and the cell count grows as
  ``N^3``; the validation suite therefore uses grids of 32-48 cells per side.

Supported use
-------------
Same limits as 2-D: unit lattice, explicit time stepping, density ratio up to
about 2:1, low Mach.  No phase change, no AMR, no GPU path measured.
"""

from __future__ import annotations

from typing import Optional

import torch

from .config import FluidConfig, GasEOSConfig, NumericsConfig
from .config3d import BodyConfig3D, CaseConfig3D
from .operators3d import (
    cell_divergence,
    connected_components,
    extrapolate_into_mask,
    face_avg,
    grad_center,
    lap_center,
    mac_divergence,
    pad_edge,
    pad_x,
    pad_y,
    pad_z,
    upwind,
)
from .poisson3d import solve_pressure3, solve_pressure_dirichlet3


def _host(*vals):
    """Read several scalar reductions with a single device-to-host sync.

    ``float(t.sum())`` inside ``step`` costs a full synchronisation per call, which
    on a GPU is 30-100 us each.  Batching the reductions into one ``stack`` +
    ``tolist`` keeps the semantics identical (these values are needed on the host
    for a Python-level branch) at one sync per group instead of one per value.
    """
    if len(vals) == 1:
        v = vals[0]
        return [float(v)] if v.dim() == 0 else [float(v.sum())]
    flat = [v if v.dim() == 0 else v.reshape(()) for v in vals]
    return torch.stack(flat).tolist()


class ModelH3D:
    """Stateful 3-D two-phase Model H solver.  One instance = one run."""

    def __init__(
        self,
        case: CaseConfig3D,
        phi: Optional[torch.Tensor] = None,
        pressure: Optional[torch.Tensor] = None,
    ):
        self.case = case
        self.fluid: FluidConfig = case.fluid
        self.body: BodyConfig3D = case.body
        self.gas_cfg: GasEOSConfig = case.gas
        self.num: NumericsConfig = case.numerics
        self.dtype = getattr(torch, case.dtype)
        self.device = torch.device(case.device)
        self.nx, self.ny, self.nz = case.nx, case.ny, case.nz
        self.dt = self.num.dt
        self.R = float(self.body.radius)
        self.depth = float(self.body.depth)
        self.cz = float(self.body.z_start)
        self.cx = self.nx / 2.0
        self.cy = self.ny / 2.0
        self.vz = 0.0
        self.beta = self.fluid.beta
        self.kappa = self.fluid.kappa
        self.M = self.fluid.mobility
        self.rho_l, self.rho_g = self.fluid.rho_l, self.fluid.rho_g
        self.pen = self.body.pen
        self.g_acc = self.num.gravity
        self.rho_solid = self.body.rho_solid

        zz = torch.arange(self.nz, dtype=self.dtype, device=self.device).reshape(-1, 1, 1)
        yy = torch.arange(self.ny, dtype=self.dtype, device=self.device).reshape(1, -1, 1)
        xx = torch.arange(self.nx, dtype=self.dtype, device=self.device).reshape(1, 1, -1)
        shape = (self.nz, self.ny, self.nx)
        self.Z = zz.expand(shape).clone()
        self.Y = yy.expand(shape).clone()
        self.X = xx.expand(shape).clone()

        eta = self.fluid.eta
        self.phi = -torch.tanh((self.Z - self.depth) / eta) if phi is None else phi.clone()
        self.p = (
            torch.zeros(shape, dtype=self.dtype, device=self.device)
            if pressure is None
            else pressure.clone()
        )
        self.ux = torch.zeros((self.nz, self.ny, self.nx + 1), dtype=self.dtype, device=self.device)
        self.uy = torch.zeros((self.nz, self.ny + 1, self.nx), dtype=self.dtype, device=self.device)
        self.uz = torch.zeros((self.nz + 1, self.ny, self.nx), dtype=self.dtype, device=self.device)
        self.chi = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.Ubx = torch.zeros_like(self.ux)
        self.Uby = torch.zeros_like(self.uy)
        self.Ubz = torch.zeros_like(self.uz)
        self.sphere = torch.zeros(shape, dtype=torch.bool, device=self.device)

        self.lid_on = self.body.lid is not None
        self.lid_z = float(self.body.lid[0]) if self.lid_on else 0.0
        if self.lid_on:
            self.vz = float(self.body.lid[1])
        self._lid_area = None
        self._wall = None
        self._Uwall = None
        self.mass_shift = 0.0
        self.Vliq_ref = None
        self.gas_eos = False
        self.eos_couple = self.gas_cfg.couple
        self.gf_dirichlet = self.gas_cfg.dirichlet
        self.gas_relax = self.gas_cfg.relax
        self.eos_refresh_in_phi = self.gas_cfg.refresh_in_phi
        self.solid_bc = self.num.solid_bc
        self.no_prepcorr = self.num.no_prepcorr
        self.phi_fix = self.num.phi_fix
        self._phi_body: Optional[float] = None
        self.compress = float(getattr(self.num, "compress", 0.0) or 0.0)
        self.compress_smooth = float(getattr(self.num, "compress_smooth", 0.25) or 0.0)
        self.kappa_band = float(getattr(self.num, "kappa_band", 0.0) or 0.0)
        self.phi_fix_mode = self.num.phi_fix_mode
        self.force_mode = self.num.force_mode
        self.fsmooth = self.num.fsmooth
        self.ksmooth = self.num.ksmooth
        self.mask_div = self.num.mask_div
        self.pen_before = self.num.pen_before
        self.csf_sign = self.num.csf_sign
        self.sharp_body = self.body.sharp
        self.t = 0
        self.fx = self.fy = self.fz = 0.0
        self.fz_hist, self.cz_hist, self.vz_hist = [], [], []
        self.gf_res = None

        self.refresh_body()
        self.phi0 = float(self.liquid_volume())
        if self.gas_cfg.enabled:
            self.enable_gas_eos()

    # ------------------------------------------------------------------ geometry
    def set_lid(self, z0: float, v: float = 0.0) -> "ModelH3D":
        self.lid_on = True
        self.lid_z = float(z0)
        self.vz = float(v)
        self._lid_area = None
        self.refresh_body()
        return self

    def refresh_body(self) -> None:
        if self.lid_on:
            self.sphere = torch.zeros_like(self.chi, dtype=torch.bool)
            self.chi = (self.Z >= self.lid_z).to(self.dtype)
            self.solid = self.chi > 0.5
            self.Ubx.zero_()
            self.Uby.zero_()
            self.Ubz.zero_()
            return
        if self.R <= 0:
            self.sphere.zero_()
            self.chi.zero_()
        else:
            r = torch.sqrt(
                (self.X - self.cx) ** 2 + (self.Y - self.cy) ** 2 + (self.Z - self.cz) ** 2
            )
            self.sphere = r < self.R
            if self.sharp_body:
                self.chi = (r < self.R).to(self.dtype)
            else:
                w = 1.25
                self.chi = torch.clamp(0.5 * (1.0 - torch.tanh((r - self.R) / w)), 0.0, 1.0)
        self.solid = self.chi > 0.5
        self.Ubx.zero_()
        self.Uby.zero_()
        self.Ubz.zero_()

    def ubx_c(self) -> torch.Tensor:
        return torch.zeros_like(self.chi)

    def uby_c(self) -> torch.Tensor:
        return torch.zeros_like(self.chi)

    def ubz_c(self) -> torch.Tensor:
        a = torch.zeros_like(self.chi)
        return torch.where(self.chi > 0.5, torch.full_like(a, self.vz), a)

    # ------------------------------------------------------------------ phase field
    def mu_of(self, phi: torch.Tensor) -> torch.Tensor:
        return 4.0 * self.beta * phi * (phi * phi - 1.0) - self.kappa * lap_center(phi)

    def csf_force(self, phi: torch.Tensor):
        gx, gy, gz = grad_center(phi)
        gm = torch.sqrt(gx * gx + gy * gy + gz * gz) + 1e-12
        nx_, ny_, nz_ = gx / gm, gy / gm, gz / gm
        pnx, pny, pnz = pad_edge(nx_), pad_edge(ny_), pad_edge(nz_)
        divn = (
            0.5 * (pnx[1:-1, 1:-1, 2:] - pnx[1:-1, 1:-1, :-2])
            + 0.5 * (pny[1:-1, 2:, 1:-1] - pny[1:-1, :-2, 1:-1])
            + 0.5 * (pnz[2:, 1:-1, 1:-1] - pnz[:-2, 1:-1, 1:-1])
        )
        kap = -divn
        if self.kappa_band > 0.0:
            # A curvature is only defined where the interface is resolved.  In the
            # bulk |grad phi| -> 0 and the unit normal is pure round-off, so
            # div(n) is an unbounded grid-scale quantity; multiplying it by
            # grad phi hides the force but not the feedback through lap(mu) once
            # the advection stops smoothing the field.  Zero it outside the band.
            kap = torch.where(gm > self.kappa_band, kap, torch.zeros_like(kap))
        for _ in range(int(self.ksmooth)):
            ap = pad_edge(kap)
            kap = (
                0.25
                * (
                    ap[1:-1, 1:-1, 2:]
                    + ap[1:-1, 1:-1, :-2]
                    + ap[1:-1, 2:, 1:-1]
                    + ap[1:-1, :-2, 1:-1]
                    + ap[2:, 1:-1, 1:-1]
                    + ap[:-2, 1:-1, 1:-1]
                )
                + 0.5 * ap[1:-1, 1:-1, 1:-1]
            )
        c = self.csf_sign * 0.5 * self.fluid.sigma * kap
        return c * gx, c * gy, c * gz

    def advance_phi(self, uxf: torch.Tensor, uyf: torch.Tensor, uzf: torch.Tensor) -> torch.Tensor:
        phi, dt = self.phi, self.dt
        # Advection: SSP-RK3 with a WENO5 face flux, i.e. third order in time and
        # fifth in space.  The previous MacCormack pair was second order and, worse,
        # ended with ``clamp(phi_new, min(phi, p_pred), max(phi, p_pred))``, which
        # pulls the high-order update back towards the first-order predictor and
        # therefore undoes most of the WENO5 sharpening.  Measured band growth on
        # the R=4 bubble: MacCormack + clamp 8->15 cells, RK3 without the clamp
        # See section K of the 3-D algorithm audit in the Model H validation archive.
        divu = cell_divergence(uxf, uyf, uzf)

        adv = int(getattr(self.num, "adv_order", 5))

        def rhs(p):
            d = mac_divergence(p, uxf, uyf, uzf, reverse=False, order=adv)
            return -(d - p * divu)

        k1 = rhs(phi)
        p1 = phi + dt * k1
        k2 = rhs(p1)
        p2 = 0.75 * phi + 0.25 * (p1 + dt * k2)
        k3 = rhs(p2)
        phi_new = (1.0 / 3.0) * phi + (2.0 / 3.0) * (p2 + dt * k3)
        mu = self.mu_of(phi_new)
        phi_new = phi_new + dt * self.M * lap_center(mu)
        if self.compress > 0.0:
            phi_new = self._compress_interface(phi_new, uxf, uyf, uzf)
        phi_new = torch.clamp(phi_new, -1.05, 1.05)

        if self.gas_eos and self.eos_refresh_in_phi:
            self.advect_gas(uxf, uyf, uzf, phi_new)
        if self.phi_fix:
            phi_new = self._conservative_liquid_fix(phi_new)

        if self.R > 0 or self.lid_on:
            # A moving body is not a phase.  Applied last, so that neither the
            # advection nor the liquid-volume fix can inject fluid into the body:
            # the interior keeps the value it was born with -- liquid for a body
            # immersed at t=0, air for a body that starts in the atmosphere, where
            # leaving it alone would erase the trailing cavity and silently turn a
            # light sphere into a liquid one.
            m = self.sphere if self.R > 0 else (self.chi > 0.5)
            if self._phi_body is None:
                self._phi_body = float(phi_new[m].mean()) if bool(m.any()) else 0.0
            _body_mask = m
        else:
            _body_mask = None
        m_sol = self.solid | (self.chi > 0.5)
        if bool(m_sol.any()):
            phi_new = extrapolate_into_mask(phi_new, m_sol, sweeps=1)
        if _body_mask is not None:
            # ... and last of all, because the extrapolation above pushes the
            # surrounding phase back into the body.
            phi_new = torch.where(_body_mask, torch.full_like(phi_new, self._phi_body), phi_new)
        return phi_new

    def _compress_interface(
        self, phi_new: torch.Tensor, uxf: torch.Tensor, uyf: torch.Tensor, uzf: torch.Tensor
    ) -> torch.Tensor:
        """Interface sharpening, node-local tanh steepening -- EXPERIMENTAL.

        Motivation: the second-order advection of ``phi`` diffuses the tanh
        profile (band 9 -> 18 cells, core ``phi_min`` -1.00 -> -0.94 in 120 time
        units), which corrupts the curvature and therefore the capillary force.

        Method: with ``phi = tanh(psi)`` the map ``phi -> tanh(k atanh(phi))``,
        ``k = 1 + c dt > 1``, leaves the ``phi = 0.5`` level set exactly in place,
        keeps ``phi`` bounded and narrows the band by ``1/k``.  It needs no flux
        and no division by ``|grad phi|``.

        Status: NOT stable in 3-D.  Every variant tried (divergence form with
        limiter, this node-local form, with ``force_mode='kort'``, with
        ``ksmooth=2/4``) drives ``u_max`` from 0.1 to ~5 within 10-20 steps, while
        ``max|dphi|`` stays at 0.003-0.018.  Sharpeners of any kind excite a
        grid-scale mode that the capillary force amplifies, so interface
        sharpening has to be fixed together with the force operator (curvature
        from a height function / ghost-fluid pressure jump), not on its own.
        Keep ``compress = 0`` (the default) until then.
        """
        # Note the 1-1e-4 threshold: clamping the argument at 0.98 would jump phi
        # by 0.016 in one step at nodes sitting just outside it, and that jump is
        # what blew the velocity up.  tanh is continuous at +-1, so the clamp has
        # to sit where atanh is still smooth, i.e. effectively at +-1.
        band = phi_new.abs() < 1.0 - 1e-4
        if bool(band.any()):
            k = 1.0 + self.compress * self.dt
            a = torch.atanh(phi_new[band].clamp(-(1.0 - 1e-4), 1.0 - 1e-4))
            phi_new = phi_new.clone()
            phi_new[band] = torch.tanh(k * a)
        return phi_new

    def _conservative_liquid_fix(self, phi_new: torch.Tensor) -> torch.Tensor:
        """Liquid-volume correction; see the 2-D solver for the full rationale."""
        if self.lid_on:
            chi_frac = torch.clamp(self.Z + 0.5 - self.lid_z, 0.0, 1.0)
        else:
            chi_frac = self.chi
        fl = 1.0 - chi_frac
        m_new_t = (0.5 * (phi_new + 1.0) * fl).sum()
        if self.Vliq_ref is None:
            ref_t = (0.5 * (self.phi + 1.0) * fl).sum()
            m_new, vref = _host(m_new_t, ref_t)  # one sync
            self.Vliq_ref = vref
        else:
            m_new = _host(m_new_t)[0]
        d = self.Vliq_ref - m_new
        if self.phi_fix_mode == "normal":
            gx, gy, gz = grad_center(phi_new)
            gm = torch.sqrt(gx * gx + gy * gy + gz * gz) * fl
            den = 0.5 * float(gm.sum())
            if den > 1e-12:
                phi_new = torch.clamp(phi_new + (d / den) * gm, -1.05, 1.05)
        else:
            w = torch.where(
                phi_new.abs() < 0.999, 1.0 - phi_new * phi_new, torch.zeros_like(phi_new)
            ) * (1.0 - self.chi)
            sw = float(w.sum())
            if sw > 1e-9:
                phi_new = phi_new + (2.0 * d / sw) * w
        return phi_new

    # ------------------------------------------------------------------ gas phase
    def enable_gas_eos(
        self, cg2: Optional[float] = None, rho_g0: Optional[float] = None
    ) -> "ModelH3D":
        self.rho_g0 = float(self.case.rho_g0 if rho_g0 is None else rho_g0)
        self.cg2 = float(self.case.cg2 if cg2 is None else cg2)
        self.gas_eos = True
        self.pg0 = self.cg2 * self.rho_g0
        fg = torch.clamp((1.0 - self.phi) * 0.5, 0.0, 1.0)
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

    def advect_gas(
        self,
        uxf: torch.Tensor,
        uyf: torch.Tensor,
        uzf: torch.Tensor,
        phi_new: Optional[torch.Tensor] = None,
    ) -> None:
        mg = self.mg
        p_pred = mg - self.dt * mac_divergence(mg, uxf, uyf, uzf, reverse=False)
        p_corr = p_pred - self.dt * mac_divergence(p_pred, uxf, uyf, uzf, reverse=True)
        mg_new = 0.5 * (mg + p_corr)
        mg_new = torch.clamp(mg_new, min=torch.minimum(mg, p_pred), max=torch.maximum(mg, p_pred))
        mg_new = torch.clamp(mg_new, min=0.0)
        tot_old, tot_new = _host(mg.sum(), mg_new.sum())  # one sync
        if tot_old > 1e-12 and tot_new > 1e-12:
            mg_new = mg_new * (tot_old / tot_new)
        self.mg = mg_new

        ph = self.phi if phi_new is None else phi_new
        fg = torch.clamp((1.0 - ph) * 0.5, 0.0, 1.0)
        rg = torch.where(
            fg > 0.02, self.mg / torch.clamp(fg, min=0.02), torch.full_like(fg, self.rho_g0)
        )
        rg = torch.clamp(rg, 0.05 * self.rho_g0, 200.0 * self.rho_g0)

        a = float(self.gas_relax)
        if a > 0.0:
            # The parcel is *labelled* on the dense core (so two pockets across a
            # thin liquid film stay separate) but *relaxed* over the whole diffuse
            # interface band.  Relaxing only fg>0.75 leaves the band holding a
            # disproportionate share of the gas mass, and the core pressure then
            # lags the isothermal value by 10-20%.
            core = torch.clamp((fg - 0.5) * 2.0, 0.0, 1.0)
            band = fg > 0.02
            if float(core.sum()) > 1e-9:
                lab = connected_components(core > 0.5)
                rgn = rg.clone()
                for i in range(1, int(lab.max().item()) + 1):
                    seed = lab == i
                    # dilate the parcel label into the surrounding band
                    m = seed
                    for _ in range(4):
                        mm = m
                        for ax in (0, 1, 2):
                            mm = mm | self._shift_bool(mm, ax, +1) | self._shift_bool(mm, ax, -1)
                        m = mm & band
                    mgm, vg = _host((self.mg * m).sum(), (fg * m).sum())  # one sync
                    if mgm <= 0.0:
                        m = seed
                        mgm, vg = _host((self.mg * m).sum(), (fg * m).sum())
                    if vg < 1e-9:
                        continue
                    mgc = mgm
                    rgn = torch.where(m, rgn + a * (mgc / vg - rgn), rgn)
                    s = float((rgn * fg * m).sum())
                    if s > 1e-30:
                        rgn = torch.where(m, rgn * (mgc / s), rgn)
                self.mg = torch.where(fg > 0.02, rgn * fg, self.mg)
        self.rho_g = rg
        self.pg = self.cg2 * rg

    # ------------------------------------------------------------------ one step
    def step(self) -> None:
        dt = self.dt
        rho = self.rho_g + 0.5 * (self.phi + 1.0) * (self.rho_l - self.rho_g)
        rho = torch.clamp(rho, min=1e-3)
        muv = self.fluid.mu_g + 0.5 * (self.phi + 1.0) * (self.fluid.mu_l - self.fluid.mu_g)

        rhx = face_avg(rho, 2)
        rhy = face_avg(rho, 1)
        rhz = face_avg(rho, 0)

        ucx = 0.5 * (self.ux[:, :, :-1] + self.ux[:, :, 1:])
        ucy = 0.5 * (self.uy[:, :-1, :] + self.uy[:, 1:, :])
        ucz = 0.5 * (self.uz[:-1, :, :] + self.uz[1:, :, :])

        def div_tau(uc, vc, wc, mc):
            pu = pad_z(uc)
            dudz = 0.5 * (pu[2:, :, :] - pu[:-2, :, :])
            pv = pad_y(vc)
            dvdy = 0.5 * (pv[:, 2:, :] - pv[:, :-2, :])
            pw = pad_x(wc)
            dwdx = 0.5 * (pw[:, :, 2:] - pw[:, :, :-2])
            # cross derivatives
            pu2 = pad_y(uc)
            dudy = 0.5 * (pu2[:, 2:, :] - pu2[:, :-2, :])
            pu3 = pad_x(uc)
            dudx_c = 0.5 * (pu3[:, :, 2:] - pu3[:, :, :-2])
            pv2 = pad_z(vc)
            dvdz = 0.5 * (pv2[2:, :, :] - pv2[:-2, :, :])
            pv3 = pad_x(vc)
            dvdx = 0.5 * (pv3[:, :, 2:] - pv3[:, :, :-2])
            pw2 = pad_z(wc)
            dwdz = 0.5 * (pw2[2:, :, :] - pw2[:-2, :, :])
            pw3 = pad_y(wc)
            dwdy = 0.5 * (pw3[:, 2:, :] - pw3[:, :-2, :])

            txx = 2.0 * mc * dudx_c
            tyy = 2.0 * mc * dvdy
            tzz = 2.0 * mc * dwdz
            txy = mc * (dudy + dvdx)
            txz = mc * (dudz + dwdx)
            tyz = mc * (dvdz + dwdy)

            fx = 0.5 * (pad_x(txx)[:, :, 2:] - pad_x(txx)[:, :, :-2])
            fx = fx + 0.5 * (pad_y(txy)[:, 2:, :] - pad_y(txy)[:, :-2, :])
            fx = fx + 0.5 * (pad_z(txz)[2:, :, :] - pad_z(txz)[:-2, :, :])
            fy = 0.5 * (pad_x(txy)[:, :, 2:] - pad_x(txy)[:, :, :-2])
            fy = fy + 0.5 * (pad_y(tyy)[:, 2:, :] - pad_y(tyy)[:, :-2, :])
            fy = fy + 0.5 * (pad_z(tyz)[2:, :, :] - pad_z(tyz)[:-2, :, :])
            fz = 0.5 * (pad_x(txz)[:, :, 2:] - pad_x(txz)[:, :, :-2])
            fz = fz + 0.5 * (pad_y(tyz)[:, 2:, :] - pad_y(tyz)[:, :-2, :])
            fz = fz + 0.5 * (pad_z(tzz)[2:, :, :] - pad_z(tzz)[:-2, :, :])
            return fx, fy, fz

        if self.force_mode == "kort":
            _mu = self.mu_of(self.phi)
            _gx, _gy, _gz = grad_center(self.phi)
            fsx, fsy, fsz = _mu * _gx, _mu * _gy, _mu * _gz
        else:
            fsx, fsy, fsz = self.csf_force(self.phi)
        if self.fsmooth:
            for a in (fsx, fsy, fsz):
                for axis in (0, 1, 2):
                    a.copy_(0.25 * (torch.roll(a, 1, axis) + 2.0 * a + torch.roll(a, -1, axis)))

        visx, visy, visz = div_tau(ucx, ucy, ucz, muv)

        ax = (
            -(upwind(ucx, ucx, 2) + upwind(ucx, ucy, 1) + upwind(ucx, ucz, 0))
            + visx / rho
            + fsx / rho
        )
        ay = (
            -(upwind(ucy, ucx, 2) + upwind(ucy, ucy, 1) + upwind(ucy, ucz, 0))
            + visy / rho
            + fsy / rho
        )
        az = (
            -(upwind(ucz, ucx, 2) + upwind(ucz, ucy, 1) + upwind(ucz, ucz, 0))
            + visz / rho
            + fsz / rho
            - self.g_acc
        )

        ux, uy, uz = self.ux.clone(), self.uy.clone(), self.uz.clone()
        ax_f = torch.zeros_like(ux)
        ax_f[:, :, 1:-1] = 0.5 * (ax[:, :, :-1] + ax[:, :, 1:])
        ay_f = torch.zeros_like(uy)
        ay_f[:, 1:-1, :] = 0.5 * (ay[:, :-1, :] + ay[:, 1:, :])
        az_f = torch.zeros_like(uz)
        az_f[1:-1, :, :] = 0.5 * (az[:-1, :, :] + az[1:, :, :])

        ux[:, :, 1:-1] = ux[:, :, 1:-1] + dt * ax_f[:, :, 1:-1]
        uy[:, 1:-1, :] = uy[:, 1:-1, :] + dt * ay_f[:, 1:-1, :]
        uz[1:-1, :, :] = uz[1:-1, :, :] + dt * az_f[1:-1, :, :]

        gpx = torch.zeros_like(ux)
        gpx[:, :, 1:-1] = self.p[:, :, 1:] - self.p[:, :, :-1]
        gpy = torch.zeros_like(uy)
        gpy[:, 1:-1, :] = self.p[:, 1:, :] - self.p[:, :-1, :]
        gpz = torch.zeros_like(uz)
        gpz[1:-1, :, :] = self.p[1:, :, :] - self.p[:-1, :, :]
        if not (self.no_prepcorr and abs(self.g_acc) < 1e-14):
            ux = ux - dt * gpx / rhx
            uy = uy - dt * gpy / rhy
            uz = uz - dt * gpz / rhz

        self._zero_normal_walls(ux, uy, uz)

        chi_x = face_avg(self.chi, 2)
        chi_y = face_avg(self.chi, 1)
        chi_z = face_avg(self.chi, 0)
        for chi, axis in ((chi_x, 2), (chi_y, 1), (chi_z, 0)):
            n = chi.shape[axis]
            chi.narrow(axis, 0, 1).fill_(1.0)
            chi.narrow(axis, n - 1, 1).fill_(1.0)
        Ux = face_avg(self.ubx_c(), 2)
        Uy = face_avg(self.uby_c(), 1)
        Uz = face_avg(self.ubz_c(), 0)

        rhx_s, rhy_s, rhz_s = rhx, rhy, rhz
        if self.solid_bc:

            def _shift(a, axis, step):
                n = a.shape[axis]
                if step > 0:
                    return torch.cat([a.narrow(axis, 1, n - 1), a.narrow(axis, n - 1, 1)], axis)
                return torch.cat([a.narrow(axis, 0, 1), a.narrow(axis, 0, n - 1)], axis)

            chi_fx, chi_fy, chi_fz = chi_x, chi_y, chi_z
            cR, cL = _shift(chi_fx, 2, +1), _shift(chi_fx, 2, -1)
            cn, cs = _shift(chi_fy, 1, +1), _shift(chi_fy, 1, -1)
            cu, cd = _shift(chi_fz, 0, +1), _shift(chi_fz, 0, -1)
            mx = (cL > 0.5) | (cR > 0.5)
            my = (cs > 0.5) | (cn > 0.5)
            mz = (cd > 0.5) | (cu > 0.5)
            ubx, uby, ubz = (
                face_avg(self.ubx_c(), 2),
                face_avg(self.uby_c(), 1),
                face_avg(self.ubz_c(), 0),
            )
            uxw = torch.where(
                cR > 0.5,
                torch.cat([ubx[:, :, 1:], ubx[:, :, -1:]], dim=2),
                torch.cat([ubx[:, :, :1], ubx[:, :, :-1]], dim=2),
            )
            uyw = torch.where(
                cn > 0.5,
                torch.cat([uby[:, 1:, :], uby[:, -1:, :]], dim=1),
                torch.cat([uby[:, :1, :], uby[:, :-1, :]], dim=1),
            )
            uzw = torch.where(
                cu > 0.5,
                torch.cat([ubz[1:, :, :], ubz[-1:, :, :]], dim=0),
                torch.cat([ubz[:1, :, :], ubz[:-1, :, :]], dim=0),
            )
            self._wall = (mx, my, mz)
            self._Uwall = (uxw, uyw, uzw)
            if int(self.solid_bc) == 1:
                big = torch.full_like(rhx, 1e30)
                rhx_s = torch.where(mx, big, rhx)
                rhy_s = torch.where(my, torch.full_like(rhy, 1e30), rhy)
                rhz_s = torch.where(mz, torch.full_like(rhz, 1e30), rhz)
                chi_x = torch.where(mx, torch.zeros_like(chi_x), chi_x)
                chi_y = torch.where(my, torch.zeros_like(chi_y), chi_y)
                chi_z = torch.where(mz, torch.zeros_like(chi_z), chi_z)
        else:
            self._wall = None

        div = cell_divergence(ux, uy, uz) / dt
        if self.mask_div:
            div = div * (1.0 - self.chi)

        beta_eos = None
        if self.gas_eos and self.eos_couple:
            fg_ = torch.clamp((1.0 - self.phi) * 0.5, 0.0, 1.0)
            beta_eos = fg_ / (torch.clamp(self.rho_g, min=1e-3) * max(self.cg2, 1e-9) * dt * dt)

        self.gf_res = None
        if self.gas_eos and self.eos_couple and self.gf_dirichlet:
            fg_d = torch.clamp((1.0 - self.phi) * 0.5, 0.0, 1.0)
            solid = self.chi > 0.5
            gas = (fg_d > 0.5) & (~solid)
            liq = (~gas) & (~solid)
            if bool(gas.any()) and bool(liq.any()):
                pgas_dir = torch.where(gas, self.pg - self.p, torch.zeros_like(self.pg))
                p_inc, res = solve_pressure_dirichlet3(
                    div,
                    rhx_s,
                    rhy_s,
                    rhz_s,
                    liq,
                    pgas_dir,
                    p0=None,
                    iters=self.num.dirichlet_iters,
                    tol=self.num.dirichlet_tol,
                )
                self.gf_res = res
                dp = p_inc
                self.p = self.p + p_inc
            else:
                dp = solve_pressure3(
                    div, rhx, rhy, rhz, iters=self.num.pressure_iters, beta=beta_eos
                )
                self.p = self.p + dp
        else:
            dp = solve_pressure3(div, rhx, rhy, rhz, iters=self.num.pressure_iters, beta=beta_eos)
            self.p = self.p + dp

        gpx[:, :, 1:-1] = dp[:, :, 1:] - dp[:, :, :-1]
        gpy[:, 1:-1, :] = dp[:, 1:, :] - dp[:, :-1, :]
        gpz[1:-1, :, :] = dp[1:, :, :] - dp[:-1, :, :]
        ux = ux - dt * gpx / rhx
        uy = uy - dt * gpy / rhy
        uz = uz - dt * gpz / rhz
        self._zero_normal_walls(ux, uy, uz)

        lam = self.pen / dt
        if self.pen_before:
            ux = (ux + lam * chi_x * Ux) / (1.0 + lam * chi_x)
            uy = (uy + lam * chi_y * Uy) / (1.0 + lam * chi_y)
            uz = (uz + lam * chi_z * Uz) / (1.0 + lam * chi_z)
        ux = (ux + lam * chi_x * Ux) / (1.0 + lam * chi_x)
        uy = (uy + lam * chi_y * Uy) / (1.0 + lam * chi_y)
        uz = (uz + lam * chi_z * Uz) / (1.0 + lam * chi_z)
        if self._wall is not None:
            ux = torch.where(self._wall[0], self._Uwall[0], ux)
            uy = torch.where(self._wall[1], self._Uwall[1], uy)
            uz = torch.where(self._wall[2], self._Uwall[2], uz)
        self._zero_normal_walls(ux, uy, uz)
        self.ux, self.uy, self.uz = ux, uy, uz

        if self.lid_on:
            self.lid_z += self.vz * dt
            self.refresh_body()
            a_new = float(self.chi.sum())
            dA = 0.0 if self._lid_area is None else (a_new - self._lid_area)
            self._lid_area = a_new
            self.mass_shift = -self.rho_l * dA

        if self.R > 0:
            bm = self.chi > 0.5
            pex = extrapolate_into_mask(self.p.clone(), bm, sweeps=6)
            gpxc = torch.zeros_like(self.p)
            gpyc = torch.zeros_like(self.p)
            gpzc = torch.zeros_like(self.p)
            gpxc[:, :, 1:-1] = 0.5 * (pex[:, :, 2:] - pex[:, :, :-2])
            gpyc[:, 1:-1, :] = 0.5 * (pex[:, 2:, :] - pex[:, :-2, :])
            gpzc[1:-1, :, :] = 0.5 * (pex[2:, :, :] - pex[:-2, :, :])
            self.fx, self.fy, self.fz = _host(
                -gpxc[bm].sum() + visx[bm].sum(),
                -gpyc[bm].sum() + visy[bm].sum(),
                -gpzc[bm].sum() + visz[bm].sum(),
            )  # one sync
            vol = 4.0 / 3.0 * 3.141592653589793 * self.R**3
            m = self.rho_solid * vol
            self.vz += (self.fz - m * self.g_acc) / m * dt
            self.cz += self.vz * dt
            self.refresh_body()
            self.fz_hist.append(self.fz)
            self.cz_hist.append(self.cz)
            self.vz_hist.append(self.vz)

        self.phi = self.advance_phi(ux, uy, uz)
        if self.gas_eos and not self.eos_refresh_in_phi:
            self.advect_gas(ux, uy, uz, self.phi)
        self.t += 1

    @staticmethod
    def _zero_normal_walls(ux: torch.Tensor, uy: torch.Tensor, uz: torch.Tensor) -> None:
        """No-penetration on the six domain walls (staggered faces)."""
        ux[:, :, 0] = 0.0
        ux[:, :, -1] = 0.0
        uy[:, 0, :] = 0.0
        uy[:, -1, :] = 0.0
        uz[0, :, :] = 0.0
        uz[-1, :, :] = 0.0

    # ------------------------------------------------------------------ diagnostics
    def liquid_volume(self) -> float:
        return float((((self.phi + 1.0) * 0.5)[self.chi < 0.5]).sum())

    def mass_drift(self) -> float:
        return 100.0 * (self.liquid_volume() / self.phi0 - 1.0)

    def gas_volume(self) -> float:
        return float(torch.clamp((1.0 - self.phi) * 0.5, 0.0, 1.0).sum())

    def gas_mass(self) -> float:
        return float(self.mg.sum()) if self.gas_eos else float("nan")

    def gas_pressure_volume_average(self) -> float:
        fg = torch.clamp((1.0 - self.phi) * 0.5, 0.0, 1.0)
        v = float(fg.sum())
        return self.cg2 * float(self.mg.sum()) / v if v > 0 else float("nan")

    def max_speed(self) -> float:
        return max(
            float(self.ux.abs().max()), float(self.uy.abs().max()), float(self.uz.abs().max())
        )
