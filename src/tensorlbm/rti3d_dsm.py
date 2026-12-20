"""Experimental D3Q19 two-component raw-MRT/DSM RTI driver.

Yin et al. (2026), DOI 10.3390/app162412295, equations 9, 12-28.
Uses TensorLBM's lattice/equilibrium; deliberately does not call the legacy
SC gather (opposite force sign and periodic wall stencil), scalar Guo prefactor,
or legacy MRT shear-index ordering. No scientific verification is implied.
"""

import math
from dataclasses import dataclass

import torch

from .d3q19 import OPPOSITE, W_EXACT64, C, equilibrium3d

SHEAR = (9, 11, 13, 14, 15)
MOMENTUM = (3, 5, 7)


@dataclass(frozen=True)
class RTI3DConfig:
    nl: int = 8
    atwood: float = 0.5
    re: float = 100.0
    u_star: float = 0.04
    coupling: float = 2.0  # conventional x+c sign, repulsive when positive
    eta: float = 0.5
    viscosity_ratio: float = 1.0
    horizontal_walls: bool = False
    seed: int = 20261220
    noise: float = 0.01
    interface_width: float = 1.5
    s_e: float = 1.19
    s_eps: float = 1.4
    s_q: float = 1.2
    s_pi: float = 1.4
    s_t: float = 1.0
    dsm: bool = True
    gravity_factor: float = 1.0  # zero-gravity diagnostic
    force_corrected_rest: bool = False  # separate initialization sensitivity

    @property
    def shape(self):
        return (7 * self.nl, 2 * self.nl, 2 * self.nl)

    @property
    def g(self):
        return self.gravity_factor * self.u_star**2 / (2 * self.nl)

    @property
    def nu(self):
        return self.u_star * (2 * self.nl) / self.re

    @property
    def rho_light(self):
        return (1 - self.atwood) / (1 + self.atwood)

    def validate(self):
        if (
            self.nl < 2
            or not 0 <= self.atwood < 1
            or min(self.re, self.u_star, self.eta, self.viscosity_ratio, self.interface_width) <= 0
        ):
            raise ValueError("invalid RTI parameters")
        if not all(0 < s < 2 for s in (self.s_e, self.s_eps, self.s_q, self.s_pi, self.s_t)):
            raise ValueError("invalid nonconserved relaxation rate")


def moment_basis(device, dtype):
    """Evaluate Eq. 15-16 on TensorLBM's actual (not paper) direction order."""
    x, y, z = C.to(device=device, dtype=dtype).T
    r = x * x + y * y + z * z
    a = 3 * x * x - r
    b = y * y - z * z
    return torch.stack(
        (
            torch.ones_like(x),
            19 * r - 30,
            (21 * r * r - 53 * r + 24) / 2,
            x,
            (5 * r - 9) * x,
            y,
            (5 * r - 9) * y,
            z,
            (5 * r - 9) * z,
            a,
            (3 * r - 5) * a,
            b,
            (3 * r - 5) * b,
            x * y,
            y * z,
            x * z,
            x * (y * y - z * z),
            y * (z * z - x * x),
            z * (x * x - y * y),
        )
    )


class RTI3D:
    def __init__(self, cfg, device="cpu", dtype=torch.float64):
        cfg.validate()
        self.cfg, self.device, self.dtype = cfg, torch.device(device), dtype
        self.c = C.to(device=device, dtype=dtype)
        self.w = W_EXACT64.to(device=device, dtype=dtype)
        self.m = moment_basis(device, dtype)
        self.mi = torch.linalg.inv(self.m)
        self.dirs = [tuple(reversed(v)) for v in C.tolist()]  # z,y,x shift
        self.opp = OPPOSITE.tolist()
        self.walls = (True, cfg.horizontal_walls, cfg.horizontal_walls)
        self.axes = (-3, -2, -1)
        self.s_fixed = torch.tensor(
            [
                0,
                cfg.s_e,
                cfg.s_eps,
                0,
                cfg.s_q,
                0,
                cfg.s_q,
                0,
                cfg.s_q,
                0,
                cfg.s_pi,
                0,
                cfg.s_pi,
                0,
                0,
                0,
                cfg.s_t,
                cfg.s_t,
                cfg.s_t,
            ],
            device=device,
            dtype=dtype,
        )
        self.pull_masks = []
        for shift in self.dirs:
            mask = torch.zeros(cfg.shape, device=device, dtype=torch.bool)
            for ax, (d, wall) in enumerate(zip(shift, self.walls)):
                if d and wall:
                    sl = [slice(None)] * 3
                    sl[ax] = 0 if d > 0 else -1
                    mask[tuple(sl)] = True
            self.pull_masks.append(mask)
        self.cs = self.c.view(19, 3, 1, 1, 1)
        self.wv = self.w.view(19, 1, 1, 1)
        self.last_c = 0.0
        self.last_nut = 0.0

    def initial(self):
        cfg = self.cfg
        nz, ny, nx = cfg.shape
        gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
        z = (torch.arange(nz, device=self.device, dtype=self.dtype) + 0.5).view(-1, 1, 1)
        phi = torch.tanh((z - nz / 2) / cfg.interface_width).expand(nz, ny, nx)
        # Equal/opposite relative composition perturbations localised to interface.
        noise = cfg.noise * (
            2 * torch.rand(cfg.shape, device=self.device, dtype=self.dtype, generator=gen) - 1
        )
        h = (0.5 * (1 + phi) + noise * (1 - phi**2)).clamp(1e-6, 1 - 1e-6)
        rho_h = h
        rho_l = (1 - h) * cfg.rho_light
        zero = torch.zeros_like(h)
        rho = torch.stack((rho_h, rho_l))
        if cfg.force_corrected_rest:
            # Set mixture raw momentum to -F/2 so reported initial u is zero.
            u0 = -0.5 * self.sc_force(rho).sum(0) / rho.sum(0)
            return torch.stack([equilibrium3d(r, *u0) for r in rho])
        return torch.stack([equilibrium3d(r, zero, zero, zero) for r in rho])

    def neighbor(self, field, shift, *, odd=False):
        """Sample x+shift. Wall ghost is mirrored (odd for no-slip velocity)."""
        value = field
        for dim, (d, wall) in enumerate(zip(shift, self.walls)):
            if not d:
                continue
            ax = dim - 3
            shifted = torch.roll(value, -d, dims=ax)
            if wall:
                sl = [slice(None)] * field.ndim
                sl[ax] = -1 if d > 0 else 0
                shifted[tuple(sl)] = (-1 if odd else 1) * value[tuple(sl)]
            value = shifted
        return value

    def sc_force(self, rho):
        """Eq. 9 using linear pseudopotential, no periodic wrap through walls."""
        total = torch.zeros((2, 3, *self.cfg.shape), device=self.device, dtype=self.dtype)
        flipped = rho.flip((0,))
        for q in range(1, 19):
            shifted = self.neighbor(flipped, self.dirs[q])
            total += shifted[:, None] * self.cs[q] * self.w[q]
        total *= -self.cfg.coupling * rho[:, None]
        total[:, 2] -= rho * self.cfg.g
        return total

    def macros(self, f):
        rho = f.sum(1)
        force = self.sc_force(rho)
        j = torch.einsum("qi,kqzyx->kizyx", self.c, f)
        u = (j.sum(0) + 0.5 * force.sum(0)) / rho.sum(0)
        return rho, force, u

    def test_filter(self, a, odd=False):
        # Symmetric separable trapezoid filter [1,2,1]/4, ratio 2.
        for ax in range(3):
            d = [0, 0, 0]
            d[ax] = 1
            a = (
                self.neighbor(a, tuple(d), odd=odd)
                + 2 * a
                + self.neighbor(a, tuple(-v for v in d), odd=odd)
            ) / 4
        return a

    def strain(self, u):
        grads = []
        for dim in (2, 1, 0):  # derivative axes x,y,z
            d = [0, 0, 0]
            d[dim] = 1
            grads.append(
                (
                    self.neighbor(u, tuple(d), odd=True)
                    - self.neighbor(u, tuple(-v for v in d), odd=True)
                )
                / 2
            )
        g = torch.stack(grads, dim=1)
        return (g + g.transpose(0, 1)) / 2

    @staticmethod
    def dev(s):
        tr = (s[0, 0] + s[1, 1] + s[2, 2]) / 3
        return s - torch.eye(3, device=s.device, dtype=s.dtype).view(3, 3, 1, 1, 1) * tr

    @staticmethod
    def norm(s):
        return (2 * s.square().sum((0, 1))).sqrt()

    def dsm(self, u, phi):
        # Resolved lattice velocity is the grid-filtered field (Delta=1).
        # Spatial least squares is global as Eq.25; negative C clipped only.
        s = self.strain(u)
        st = self.test_filter(s)
        ut = self.test_filter(u, odd=True)
        leonard = self.dev(self.test_filter(u[:, None] * u[None, :]) - ut[:, None] * ut[None, :])
        m = -2 * (
            4 * self.norm(st)[None, None] * self.dev(st)
            - self.test_filter(self.norm(s)[None, None] * self.dev(s))
        )
        denom = m.square().mean()
        coeff = torch.where(
            denom > 0, (leonard * m).mean() / denom.clamp_min(torch.finfo(u.dtype).tiny), 0.0
        ).clamp_min(0)
        nut = torch.exp(-((1 - phi.square()) / self.cfg.eta).square()) * coeff * self.norm(s)
        return coeff, nut

    def collision(self, f, rho, force, u, nut):
        # Equilibrium uses mixture velocity as explicit pilot convention;
        # component momentum modes remain conserved during collision.
        feq = torch.stack([equilibrium3d(r, *u) for r in rho])
        cu = (self.cs * u[None]).sum(1)
        cf = torch.einsum("qi,kizyx->kqzyx", self.c, force)
        uf = (u[None] * force).sum(1)
        guo = self.wv * (3 * (cf - uf[:, None]) + 9 * cu * cf)
        m = f.flatten(2)  # component,q,n
        dm = self.m @ (m - feq.flatten(2))
        source = self.m @ guo.flatten(2)
        nu = torch.tensor(
            [self.cfg.nu, self.cfg.nu * self.cfg.viscosity_ratio],
            device=self.device,
            dtype=self.dtype,
        )
        shear = 1 / (0.5 + 3 * (nu[:, None] + nut.flatten()[None]))
        rates = self.s_fixed[None, :, None].expand(2, 19, shear.shape[-1]).clone()
        rates[:, list(SHEAR), :] = shear[:, None, :]
        return (f.flatten(2) + self.mi @ (-rates * dm + (1 - rates / 2) * source)).reshape_as(f)

    def stream(self, post):
        out = torch.empty_like(post)
        for q, d in enumerate(self.dirs):
            pull = torch.roll(post[:, q], d, self.axes)
            out[:, q] = torch.where(self.pull_masks[q], post[:, self.opp[q]], pull)
        return out

    def step(self, f):
        rho, force, u = self.macros(f)
        phi = (rho[0] - rho[1]) / rho.sum(0)
        c, nut = self.dsm(u, phi) if self.cfg.dsm else (u.new_zeros(()), torch.zeros_like(phi))
        self.last_c = float(c)
        self.last_nut = float(nut.max())
        return self.stream(self.collision(f, rho, force, u, nut))

    def diagnostic(self, f, step):
        rho, _, u = self.macros(f)
        nz, ny, nx = self.cfg.shape
        # Normalised concentration, explicitly distinct from Eq.26 SGS order parameter.
        a = rho[0] / (rho[0] + rho[1] / self.cfg.rho_light)
        z = torch.arange(nz, device=f.device, dtype=f.dtype) + 0.5
        inds_h = torch.where((a >= 0.5).any((1, 2)))[0]
        inds_l = torch.where((a < 0.5).any((1, 2)))[0]
        spike = float(z[inds_h.min()] / nx) if len(inds_h) else None
        bubble = float(z[inds_l.max()] / nx) if len(inds_l) else None
        q = max(1, nz // 8)
        hi = float(rho.sum(0)[-q:].mean())
        lo = float(rho.sum(0)[:q].mean())
        return dict(
            step=step,
            t_star=step * self.cfg.u_star / nx,
            mass_heavy=float(rho[0].sum()),
            mass_light=float(rho[1].sum()),
            rho_min=float(rho.min()),
            population_min=float(f.min()),
            ma_max=float(u.square().sum(0).sqrt().max() * math.sqrt(3)),
            kinetic=float((0.5 * rho.sum(0) * u.square().sum(0)).mean()),
            apparent_atwood=(hi - lo) / (hi + lo),
            spike_z_over_w=spike,
            bubble_z_over_w=bubble,
            mixing_width_over_w=float((4 * a.mean((1, 2)) * (1 - a.mean((1, 2)))).sum() / nx),
            c_dsm=self.last_c,
            nu_t_max=self.last_nut,
        )
