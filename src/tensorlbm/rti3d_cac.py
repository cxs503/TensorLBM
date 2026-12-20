"""Pressure-balanced D3Q19 CAC/HCH RTI comparison, NOT Yin's Shan–Chen model.

Reuse the mainline CAC equilibrium, phase source, pressure source, and
free-energy parameters. Extend with mixed halfway boundaries, slab-local
collision and optional MRT/DSM. Device-neutral Torch; no CUDA claims without
running CUDA. Original SC pilot remains unchanged.
"""

import math
from dataclasses import dataclass

import torch

from .cac_lbm import (
    f_equilibrium,
    f_source,
    free_energy_params,
    g_equilibrium,
    g_force,
    lambda_phi,
    normal_from_gradient,
)
from .d3q19 import OPPOSITE, W_EXACT64, C
from .rti3d_dsm import RTI3D, SHEAR, moment_basis

SIGMA_FACTOR_W4 = 0.923896  # repository's prior Laplace Route-B calibration


@dataclass(frozen=True)
class CACRTIConfig:
    nl: int = 8
    atwood: float = 0.5
    re: float = 100
    u_star: float = 0.04
    weber: float = 1000.0
    mobility: float = 0.05
    width: float = 4.0
    amplitude_fraction: float = 0.015625
    seed: int = 20261220
    perturbation: str = "mode"  # mode: prescribed single wave in x and y; random: paper-like noise
    noise: float = 0.01
    gravity_factor: float = 1.0
    stable_layers: bool = False
    horizontal_walls: bool = False
    collision: str = "trt"  # known CAC TRT route, or experimental raw MRT
    mrt_blend: float = 0.05  # independent higher-order relaxation, 0=TRT spectrum, 1=raw candidate
    dsm: bool = False
    eta: float = 0.5
    odd_rate: float = 1.0
    tile_z: int = 8
    viscosity_ratio: float = 1.0
    p0: float = 0.01

    @property
    def shape(self):
        return (7 * self.nl, 2 * self.nl, 2 * self.nl)

    @property
    def rho_light(self):
        return (1 - self.atwood) / (1 + self.atwood)

    @property
    def nu(self):
        return self.u_star * 2 * self.nl / self.re

    @property
    def g(self):
        return self.gravity_factor * self.u_star**2 / (2 * self.nl)

    @property
    def sigma_target(self):
        return self.u_star**2 * 2 * self.nl / self.weber

    @property
    def sigma_model(self):
        return self.sigma_target / SIGMA_FACTOR_W4

    def validate(self):
        vals = (
            self.re,
            self.u_star,
            self.weber,
            self.mobility,
            self.width,
            self.eta,
            self.odd_rate,
            self.viscosity_ratio,
            self.p0,
            self.atwood,
            self.gravity_factor,
            self.amplitude_fraction,
            self.noise,
            self.mrt_blend,
        )
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("nonfinite configuration")
        if (
            self.nl < 2
            or self.tile_z < 1
            or not 0 <= self.atwood < 1
            or min(
                self.re,
                self.u_star,
                self.weber,
                self.mobility,
                self.eta,
                self.viscosity_ratio,
                self.p0,
            )
            <= 0
            or not 0 <= self.mrt_blend <= 1
            or not 0 < self.odd_rate < 2
            or self.width != 4.0
            or self.gravity_factor < 0
            or self.amplitude_fraction < 0
            or self.noise < 0
            or self.collision not in ("trt", "mrt")
            or self.perturbation not in ("mode", "random", "flat")
        ):
            raise ValueError("invalid or uncalibrated CAC RTI configuration (W=4 required)")


class CACRTI3D:
    """Whole-grid state, slab-local equilibrium/collision; no full-Q scratch per moment.

    Phase and pressure PDFs are signed mathematical distributions, not physical
    species populations. Gate actual phase/density, pressure, Mach, and mass.
    """

    def __init__(self, cfg, device="cpu", dtype=torch.float64, *, shape=None, periodic_all=False):
        cfg.validate()
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.shape = cfg.shape if shape is None else tuple(shape)
        self.w = W_EXACT64.to(device=device, dtype=dtype)
        self.wv = self.w.view(19, 1, 1, 1)
        self.c = C.to(device=device, dtype=dtype)
        self.cf = [self.c[:, a].view(19, 1, 1, 1) for a in range(3)]
        self.dirs = [tuple(reversed(v)) for v in C.tolist()]
        self.opp = OPPOSITE.tolist()
        self.oppt = OPPOSITE.to(device)
        self.axes = (-3, -2, -1)
        self.walls = (
            (False, False, False)
            if periodic_all
            else (True, cfg.horizontal_walls, cfg.horizontal_walls)
        )
        if periodic_all and cfg.dsm and cfg.tile_z < self.shape[0]:
            raise ValueError(
                "periodic z DSM requires whole-depth tile until wrap halos are supported"
            )
        self.m = moment_basis(device, dtype)
        self.mi = torch.linalg.inv(self.m)
        self.rates = torch.tensor(
            [1, 1.19, 1.4, 0, 1.2, 0, 1.2, 0, 1.2, 1, 1.4, 1, 1.4, 1, 1, 1, 1, 1, 1],
            device=device,
            dtype=dtype,
        )
        self.beta, self.k = free_energy_params(cfg.sigma_model, cfg.width)
        self.tau_f = 0.5 + 3 * cfg.mobility
        self.drho = 1 - cfg.rho_light
        self.w0 = 1 / 3
        self.step_count = 0
        self.last_c = torch.zeros((), device=device, dtype=dtype)
        self.last_nut = torch.zeros((), device=device, dtype=dtype)

    # Same wall-aware stencil/DSM operators as the original SC pilot, no Q-wide masks.
    neighbor = RTI3D.neighbor
    test_filter = RTI3D.test_filter
    strain = RTI3D.strain
    dev = staticmethod(RTI3D.dev)
    norm = staticmethod(RTI3D.norm)

    def tiles(self):
        for k in range(0, self.shape[0], self.cfg.tile_z):
            yield k, min(k + self.cfg.tile_z, self.shape[0])

    def stream(self, pdf):
        """Halfway reflection at exterior crossings, x/y periodic when specified."""
        out = torch.empty_like(pdf)
        for q, d in enumerate(self.dirs):
            out[q] = torch.roll(pdf[q], d, self.axes)
            for ax, (shift, wall) in enumerate(zip(d, self.walls)):
                if shift and wall:
                    sl = [slice(None)] * 3
                    sl[ax] = 0 if shift > 0 else -1
                    sl = tuple(sl)
                    out[q][sl] = pdf[self.opp[q]][sl]
        return out

    def gradient_lap(self, phi):
        """Identical isotropic CAC stencils; accumulate links without stacking 18 fields."""
        grad = torch.zeros((3, *phi.shape), device=phi.device, dtype=phi.dtype)
        lap = torch.zeros_like(phi)
        # Python scalars avoid per-link GPU host synchronizations.
        weights = W_EXACT64.tolist()
        dirs = C.tolist()
        for q in range(1, 19):
            nb = self.neighbor(phi, self.dirs[q])
            lap.add_(nb, alpha=6 * weights[q])
            for axis in range(3):
                if dirs[q][axis]:
                    grad[axis].add_(nb, alpha=3 * weights[q] * dirs[q][axis])
        lap -= 4 * phi
        return grad, lap

    def physical(self):
        phi = self.f.sum(0)
        rho = self.cfg.rho_light + self.drho * phi
        grad, lap = self.gradient_lap(phi)
        chem = 4 * self.beta * phi * (phi - 1) * (phi - 0.5) - self.k * lap
        force = grad * chem
        force[2] -= rho * self.cfg.g
        # paired opposite differences, avoiding 19x3 temporary
        j = torch.zeros_like(force)
        for q, vec in enumerate(C.tolist()):
            if q and q < self.opp[q]:
                delta = self.g[q] - self.g[self.opp[q]]
                for a, d in enumerate(vec):
                    if d:
                        j[a].add_(delta, alpha=d)
        u = (j + 0.5 * force) / rho
        p = 0.5 * (
            self.g[1:].sum(0) + self.drho * (u * grad).sum(0) - 0.5 * rho * u.square().sum(0)
        )
        return phi, rho, grad, force, u, p

    def initialize(self, phi=None, pressure=None):
        nz, ny, nx = self.shape
        dt = self.dtype
        dev = self.device
        if phi is None:
            z = (torch.arange(nz, device=dev, dtype=dt) + 0.5).view(-1, 1, 1)
            x = (torch.arange(nx, device=dev, dtype=dt) + 0.5).view(1, 1, -1)
            y = (torch.arange(ny, device=dev, dtype=dt) + 0.5).view(1, -1, 1)
            mode = torch.cos(2 * math.pi * x / nx) + torch.cos(2 * math.pi * y / ny)
            self.mode = mode
            offset = (
                self.cfg.amplitude_fraction * nx * mode if self.cfg.perturbation == "mode" else 0
            )
            phi = 0.5 + 0.5 * torch.tanh(2 * (z - nz / 2 - offset) / self.cfg.width)
            phi = phi.expand(self.shape).clone()
            if self.cfg.perturbation == "random":
                rng = torch.Generator(device=dev).manual_seed(self.cfg.seed)
                noise = 2 * torch.rand(self.shape, device=dev, dtype=dt, generator=rng) - 1
                phi = phi + self.cfg.noise * noise * 4 * phi * (1 - phi)
            if self.cfg.stable_layers:
                phi = 1 - phi
        else:
            phi = phi.to(device=dev, dtype=dt)
            self.mode = None
        rho = self.cfg.rho_light + self.drho * phi
        grad, lap = self.gradient_lap(phi)
        force = grad * (4 * self.beta * phi * (phi - 1) * (phi - 0.5) - self.k * lap)
        force[2] -= rho * self.cfg.g
        # Hydrostatic pressure from horizontal mean, no material-density jump.
        rr = rho.mean((1, 2))
        pp = torch.zeros(nz, device=dev, dtype=dt)
        pp[1:] = torch.cumsum(-self.cfg.g * 0.5 * (rr[:-1] + rr[1:]), 0)
        pp = pp - pp[nz // 2] + self.cfg.p0
        p = (
            pp[:, None, None].expand(self.shape)
            if pressure is None
            else pressure.to(device=dev, dtype=dt)
        )
        if p.shape != self.shape:
            raise ValueError("initial pressure shape mismatch")
        self.f = torch.empty((19, *self.shape), device=dev, dtype=dt)
        self.g = torch.empty_like(self.f)
        self.prev = torch.zeros((3, *self.shape), device=dev, dtype=dt)
        zero = torch.zeros_like(phi)
        for a, b in self.tiles():
            ss = slice(a, b)
            self.f[:, ss] = f_equilibrium(phi[ss], (zero[ss],) * 3, self.wv, self.cf)
            u0 = -0.5 * force[:, ss] / rho[ss]
            self.g[:, ss] = g_equilibrium(p[ss], rho[ss], u0, self.wv, self.cf, self.w0)

    def dsm_coeff(self, u):
        """Two-layer halo is sufficient for strain + test filter; reduce global contractions."""
        numerator = u.new_zeros((), dtype=torch.float64)
        denominator = u.new_zeros((), dtype=torch.float64)
        for a, b in self.tiles():
            lo = max(0, a - 2)
            hi = min(self.shape[0], b + 2)
            trim = slice(a - lo, b - lo)
            tile = u[:, lo:hi]
            s = self.strain(tile)
            st = self.test_filter(s)
            ut = self.test_filter(tile, odd=True)
            leonard = self.dev(
                self.test_filter(tile[:, None] * tile[None, :]) - ut[:, None] * ut[None, :]
            )
            m = -2 * (
                4 * self.norm(st)[None, None] * self.dev(st)
                - self.test_filter(self.norm(s)[None, None] * self.dev(s))
            )
            leonard = leonard[:, :, trim]
            m = m[:, :, trim]
            numerator += (leonard * m).sum(dtype=torch.float64)
            denominator += m.square().sum(dtype=torch.float64)
        coeff = torch.where(
            denominator > 0, numerator / denominator.clamp_min(torch.finfo(torch.float64).tiny), 0.0
        ).clamp_min(0)
        return coeff.to(dtype=u.dtype)

    def nut_tile(self, u, phi, a, b, coeff):
        lo = max(0, a - 1)
        hi = min(self.shape[0], b + 1)
        strain = self.strain(u[:, lo:hi])[:, :, a - lo : b - lo]
        return (
            coeff
            * self.norm(strain)
            * torch.exp(-((1 - (2 * phi[a:b] - 1).square()) / self.cfg.eta).square())
        )

    def step(self):
        phi, rho, grad, force, u, p = self.physical()
        coeff = self.dsm_coeff(u) if self.cfg.dsm else u.new_zeros(())
        self.last_c = coeff
        self.last_nut = u.new_zeros(())
        for a, b in self.tiles():
            ss = slice(a, b)
            ph = phi[ss]
            r = rho[ss]
            uu = u[:, ss]
            gg = grad[:, ss]
            ff = force[:, ss]
            now = ph * uu
            dt = now - self.prev[:, ss]
            self.prev[:, ss] = now
            feq = f_equilibrium(ph, uu, self.wv, self.cf)
            fs = f_source(
                dt,
                lambda_phi(ph, self.cfg.width),
                normal_from_gradient(*gg),
                self.tau_f,
                self.wv,
                self.cf,
            )
            self.f[:, ss].add_((feq - self.f[:, ss]) / self.tau_f + fs)
            nu = 1 / (ph / self.cfg.nu + (1 - ph) / (self.cfg.nu * self.cfg.viscosity_ratio))
            nut = self.nut_tile(u, phi, a, b, coeff) if self.cfg.dsm else torch.zeros_like(ph)
            self.last_nut = torch.maximum(self.last_nut, nut.max())
            rate = 1 / (0.5 + 3 * (nu + nut))
            geq = g_equilibrium(p[ss], r, uu, self.wv, self.cf, self.w0)
            if self.cfg.collision == "trt":
                residual = geq - self.g[:, ss]
                # Existing mainline CAC TRT split, per-cell viscosity + DSM.
                gs = g_force(ff, uu, gg, self.drho, rate, self.wv, self.cf)
                inc = rate * residual + gs
                odd_res = 0.5 * (residual - residual[self.oppt])
                odd_force = 3 * self.wv * sum(c * force for c, force in zip(self.cf, ff))
                inc += (self.cfg.odd_rate - rate) * (odd_res - 0.5 * odd_force)
            else:
                residual = (geq - self.g[:, ss]).reshape(19, -1)
                # g_force(...,0) returns the unweighted pressure-force kernel.
                source = g_force(ff, uu, gg, self.drho, 0.0, self.wv, self.cf).reshape(19, -1)
                # Pressure model's stable TRT spectrum is the b=0 limit.
                # Independently relax higher even/odd modes with explicit blend.
                # Preserve the molecular/SGS shear rates exactly. Momentum
                # relaxation remains zero: half-force correction makes total
                # momentum increment F, independent of this rate.
                blend = self.cfg.mrt_blend
                rates = self.rates[:, None].expand(19, rate.numel()).clone()
                even = (0, 1, 2, 9, 10, 11, 12, 13, 14, 15)
                odd = (4, 6, 8, 16, 17, 18)
                rates[list(even)] = (1 - blend) * rate.flatten() + blend * self.rates[
                    list(even), None
                ]
                rates[list(odd)] = (1 - blend) * self.cfg.odd_rate + blend * self.rates[
                    list(odd), None
                ]
                rates[0] = rate.flatten()
                rates[list(SHEAR)] = rate.flatten()
                inc = (
                    self.mi @ (rates * (self.m @ residual) + (1 - 0.5 * rates) * (self.m @ source))
                ).reshape_as(geq)
            self.g[:, ss].add_(inc)
        self.f = self.stream(self.f)
        self.g = self.stream(self.g)
        self.step_count += 1

    def diagnostic(self):
        phi, rho, grad, force, u, p = self.physical()
        nx = self.shape[-1]
        mass = phi.sum(dtype=torch.float64)
        # Signed pressure PDF minimum is not a physical density gate.
        result = dict(
            step=self.step_count,
            t_star=self.step_count * self.cfg.u_star / nx,
            phase_mass=float(mass),
            phi_min=float(phi.min()),
            phi_max=float(phi.max()),
            rho_min=float(rho.min()),
            rho_max=float(rho.max()),
            ma_max=float(u.square().sum(0).sqrt().max() * math.sqrt(3)),
            p_min=float(p.min()),
            p_max=float(p.max()),
            p_span=float(p.max() - p.min()),
            c_dsm=float(self.last_c),
            nu_t_max=float(self.last_nut),
            kinetic=float((0.5 * rho * u.square().sum(0)).mean()),
        )
        if self.mode is not None:
            h = phi.sum(0)
            mode = self.mode[0]
            result["mode_amplitude"] = float(-(h * mode).mean() / mode.square().mean())
            mask = phi >= 0.5
            hidx = torch.where(mask.any((1, 2)))[0]
            lidx = torch.where((~mask).any((1, 2)))[0]
            result["spike_z_over_w"] = float((hidx.min() + 0.5) / nx) if hidx.numel() else None
            result["bubble_z_over_w"] = float((lidx.max() + 0.5) / nx) if lidx.numel() else None
            result["mixing_width_over_w"] = float(
                (4 * phi.mean((1, 2)) * (1 - phi.mean((1, 2)))).sum() / nx
            )
        return result
