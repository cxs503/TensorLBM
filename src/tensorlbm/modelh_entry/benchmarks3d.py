"""Reference cases for the three-dimensional Model H solver.

V1  ``laplace_case3d``   static droplet: ``dp -> 2 sigma / R`` (Laplace, 3-D)
V2  ``hydrostatic_case3d``  hydrostatic balance with a free surface, spurious currents
V3  ``piston_case3d``    moving-plate compression of an enclosed gas pocket
V4  ``bubble_rise3d``    buoyant bubble: gas inventory, liquid volume and rise history

V1 is the case that actually discriminates: the 2-D solver returned
``dp -> sigma/R``, and a 3-D code that forgot the extra principal curvature
would return ``sigma/R`` again and look plausible in every picture.  The
criterion is the ratio ``dp * R / (2 sigma) -> 1`` for increasing ``R/eta``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

import torch

from .config import FluidConfig, GasEOSConfig, NumericsConfig
from .config3d import BodyConfig3D, CaseConfig3D
from .solver3d import ModelH3D


def hydrostatic_pressure3d(s: ModelH3D) -> torch.Tensor:
    """Initial pressure with ``dp/dz = -rho g``, integrated from the top wall."""
    rho = s.rho_g + 0.5 * (s.phi + 1.0) * (s.rho_l - s.rho_g)
    col = rho.mean(dim=(1, 2))
    p = torch.zeros_like(col)
    for j in range(s.nz - 2, -1, -1):
        p[j] = p[j + 1] + 0.5 * (col[j] + col[j + 1]) * s.g_acc
    return p.reshape(-1, 1, 1).expand(s.nz, s.ny, s.nx).clone()


# ---------------------------------------------------------------------------- V1
@dataclass(frozen=True)
class Laplace3DResult:
    radius: float
    eta: float
    nx: int
    dp: float
    reference: float
    ratio: float
    max_speed: float


def laplace_case3d(radius: float, eta: float, steps: int = 300, sigma: float = 0.02,
                   dt: float = 0.02, n: Optional[int] = None,
                   grid: Optional[Tuple[int, int, int]] = None) -> Laplace3DResult:
    """Static droplet in a closed box; measures ``dp / (2 sigma / R)``.

    Uniform density and viscosity on both sides, so the only pressure jump is the
    capillary one: in 3-D ``dp = sigma (1/R1 + 1/R2) = 2 sigma / R``.
    """
    if grid is None:
        n = n or int(6 * radius + 30)
        grid = (n, n, n)
    case = CaseConfig3D(nx=grid[2], ny=grid[1], nz=grid[0],
                        fluid=FluidConfig(rho_l=1.0, rho_g=1.0, nu_l=0.1, nu_g=0.1,
                                          sigma=sigma, eta=eta, mobility=0.05),
                        body=BodyConfig3D(radius=0.0, depth=2.0 * grid[0], z_start=1e6),
                        numerics=NumericsConfig(dt=dt, gravity=0.0))
    s = ModelH3D(case)
    cx, cy, cz = grid[2] / 2.0, grid[1] / 2.0, grid[0] / 2.0
    r = torch.sqrt((s.X - cx) ** 2 + (s.Y - cy) ** 2 + (s.Z - cz) ** 2)
    s.phi = torch.tanh((r - radius) / eta)
    s.p = torch.zeros_like(s.p)
    for _ in range(steps):
        s.step()
    r = torch.sqrt((s.X - cx) ** 2 + (s.Y - cy) ** 2 + (s.Z - cz) ** 2)
    pin = float(s.p[r < radius - 3 * eta - 1].mean())
    pout = float(s.p[r > radius + 3 * eta + 2].mean())
    dp = abs(pin - pout)
    ref = 2.0 * sigma / radius
    return Laplace3DResult(radius, eta, grid[0], dp, ref, dp / ref, s.max_speed())


# ---------------------------------------------------------------------------- V2
@dataclass(frozen=True)
class Hydrostatic3DResult:
    steps: List[int]
    max_speed: List[float]
    rms_speed: List[float]
    gas_volume: List[float]


def hydrostatic_case3d(steps: int = 600, every: int = 100,
                       grid: Tuple[int, int, int] = (32, 24, 24),
                       interface: int = 12) -> Hydrostatic3DResult:
    """Flat interface under gravity with a compressible gas on top."""
    nz, ny, nx = grid
    case = CaseConfig3D(nx=nx, ny=ny, nz=nz,
                        fluid=FluidConfig(rho_l=1.0, rho_g=0.5, nu_l=0.05, nu_g=0.05,
                                          sigma=0.02, eta=3.0, mobility=0.02),
                        body=BodyConfig3D(radius=0.0, depth=2.0 * nz, z_start=1e6),
                        gas=GasEOSConfig(enabled=True),
                        numerics=NumericsConfig(dt=0.05, gravity=1e-3))
    s = ModelH3D(case)
    s.phi = torch.ones(case.shape, dtype=s.dtype, device=s.device)
    s.phi[:interface - 2, :, :] = -1.0
    z = s.Z[interface - 3:interface + 3, :, :]
    s.phi[interface - 3:interface + 3, :, :] = torch.tanh((z - interface) / s.fluid.eta)
    s.enable_gas_eos()
    s.p = s.pg0 + 1e-3 * (nz - s.Z)
    ks, umax, urms, vgas = [], [], [], []
    for k in range(1, steps + 1):
        s.step()
        if k % every == 0:
            ucx = 0.5 * (s.ux[:, :, :-1] + s.ux[:, :, 1:])
            ucy = 0.5 * (s.uy[:, :-1, :] + s.uy[:, 1:, :])
            ucz = 0.5 * (s.uz[:-1, :, :] + s.uz[1:, :, :])
            u = torch.sqrt(ucx ** 2 + ucy ** 2 + ucz ** 2)
            ks.append(k)
            umax.append(float(u.max()))
            urms.append(float(torch.sqrt((u ** 2).mean())))
            vgas.append(s.gas_volume())
    return Hydrostatic3DResult(ks, umax, urms, vgas)


# ---------------------------------------------------------------------------- V3
@dataclass(frozen=True)
class PistonPoint3D:
    t: float
    lid: float
    gas_volume: float
    geometric_volume: float
    rho_g: float
    p_eos: float
    p_iso: float
    ratio: float
    ratio_iso: float
    bulk_speed: float
    gas_mass: float


@dataclass(frozen=True)
class Piston3DResult:
    points: List[PistonPoint3D]
    v0: float
    p0: float
    mg0: float
    mass_drift_percent: float


def piston_case3d(side: int = 6, lid_velocity: float = 0.06, steps: int = 2000,
                  every: int = 200, nz: int = 100, z_interface: float = 20.0,
                  z_lid: float = 70.0) -> Piston3DResult:
    """Compress an enclosed gas pocket with a moving plate in ``z``.

    Acceptance is the same as in 2-D but on ``side**2`` columns: the volume
    follows the plate geometry, ``p_EOS = cg2 rho_g`` rises, the gas inventory is
    constant, and ``p V / (p0 V0)`` stays near one.  Nothing here is a volume
    diagnostic: the pressure is the cell-local EOS field.
    """
    case = CaseConfig3D(nx=side, ny=side, nz=nz,
                        fluid=FluidConfig(rho_l=1.0, rho_g=0.5, nu_l=0.02, nu_g=0.02,
                                          sigma=0.0, eta=3.0, mobility=0.0),
                        body=BodyConfig3D(radius=0.0, depth=2.0 * nz, z_start=1e6,
                                          lid=(z_lid, -lid_velocity)),
                        gas=GasEOSConfig(enabled=True, couple=True, dirichlet=True, relax=0.3),
                        numerics=NumericsConfig(dt=0.05, gravity=0.0, solid_bc=1,
                                                no_prepcorr=True, phi_fix=True,
                                                phi_fix_mode="normal"))
    s = ModelH3D(case)
    s.phi = torch.tanh((s.Z - z_interface) / s.fluid.eta)
    s.enable_gas_eos()
    s.p = torch.full_like(s.p, s.pg0)
    zz = torch.arange(s.uz.shape[0], device=s.device).reshape(-1, 1, 1)
    s.uz = torch.where(zz >= z_interface, torch.full_like(s.uz, -lid_velocity),
                       torch.zeros_like(s.uz))
    columns = side * side
    v_ref = float(torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0).sum())

    def snap() -> PistonPoint3D:
        fg = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0)
        core = fg > 0.7
        v = float(fg.sum())
        ucz = 0.5 * (s.uz[:-1, :, :] + s.uz[1:, :, :])
        return PistonPoint3D(
            t=round(s.t * s.dt, 2), lid=round(s.lid_z, 2), gas_volume=round(v, 3),
            geometric_volume=round(v_ref - columns * lid_velocity * s.t * s.dt, 3),
            rho_g=round(float(s.rho_g[core].mean()), 6) if bool(core.any()) else float("nan"),
            p_eos=round(float(s.pg[core].mean()), 6) if bool(core.any()) else float("nan"),
            p_iso=round(s.gas_pressure_volume_average(), 6),
            ratio=float("nan"),
            ratio_iso=float("nan"),
            bulk_speed=round(float(ucz[45, side // 2, side // 2]), 5),
            gas_mass=round(float(s.mg.sum()), 4))

    hist = [snap()]
    v_init = hist[0].gas_volume
    p_init, p_iso0, m_init = hist[0].p_eos, hist[0].p_iso, hist[0].gas_mass
    for k in range(1, steps + 1):
        s.step()
        if k % every == 0:
            p = snap()
            isothermal = p_init * v_init / p.gas_volume
            hist.append(PistonPoint3D(**{**asdict(p),
                                         "ratio": round(p.p_eos / isothermal, 4),
                                         "ratio_iso": round(p.p_iso / (p_iso0 * v_init / p.gas_volume), 4)}))
            if p.gas_volume <= 0.05 * v_init:
                break
    return Piston3DResult(hist, v_init, p_init, m_init,
                          100.0 * (hist[-1].gas_mass - m_init) / m_init)


# ---------------------------------------------------------------------------- V4
@dataclass(frozen=True)
class BubblePoint3D:
    t: float
    zc: float
    vz: float
    volume: float
    gas_mass: float
    p_ratio: float


@dataclass(frozen=True)
class BubbleRise3DResult:
    radius: float
    dt: float
    points: List[BubblePoint3D]
    liquid_drift_percent: float
    gas_drift_percent: float
    slices: List[list] = field(default_factory=list)


def bubble_rise3d(radius: float = 6.0, steps: int = 1200, every: int = 100,
                  grid: Tuple[int, int, int] = (64, 24, 24),
                  rho_g: float = 0.5, nu: float = 0.02, sigma: float = 0.01,
                  gravity: float = 5e-4, dt: float = 0.05,
                  keep_slices: bool = True) -> BubbleRise3DResult:
    """Single buoyant bubble in a liquid column; records rise, volume and inventory.

    This case does not have a closed-form reference.  What it establishes is
    narrower and is stated as such: with gravity switched on and a real gas EOS,
    the liquid volume and the gas inventory stay constant to the printed digits,
    the bubble rises, and the pressure ratio follows the volume through the local
    EOS rather than through any volume average.
    """
    nz, ny, nx = grid
    case = CaseConfig3D(nx=nx, ny=ny, nz=nz,
                        fluid=FluidConfig(rho_l=1.0, rho_g=rho_g, nu_l=nu, nu_g=nu,
                                          sigma=sigma, eta=3.0, mobility=0.02),
                        body=BodyConfig3D(radius=0.0, depth=nz / 2.0, z_start=1e6),
                        # A *closed* pocket is coupled through the local EOS
                        # (``beta*p``), not through the ghost-fluid Dirichlet
                        # boundary: Dirichlet needs a gas/liquid interface that
                        # reaches a wall to set the pressure level, and a bubble
                        # floating in the middle has none.
                        gas=GasEOSConfig(enabled=True, couple=True, dirichlet=False, relax=0.3),
                        numerics=NumericsConfig(dt=dt, gravity=gravity, solid_bc=1,
                                                phi_fix=True, phi_fix_mode="normal",
                                                pressure_iters=20))
    s = ModelH3D(case)
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 3.0
    r = torch.sqrt((s.X - cx) ** 2 + (s.Y - cy) ** 2 + (s.Z - cz) ** 2)
    # A closed box with no free surface has no hydrostatic gradient, so a
    # uniform body force produces no buoyancy at all (the pocket just sits
    # there).  The column is therefore capped by a free surface above the
    # bubble, which is also what the 2-D bubble runs used.
    fg_free = 0.5 * (1.0 - torch.tanh((s.Z - 0.80 * nz) / s.fluid.eta))
    fg_bub = 0.5 * (1.0 - torch.tanh((r - radius) / s.fluid.eta))
    s.phi = 1.0 - 2.0 * torch.minimum(fg_free, fg_bub)
    s.enable_gas_eos()
    s.p = torch.zeros_like(s.p)
    s.phi0 = float(s.liquid_volume())
    mg0 = s.gas_mass()
    v0 = s.gas_volume()

    pts: List[BubblePoint3D] = []
    slices: List[list] = []
    for k in range(1, steps + 1):
        s.step()
        if k % every:
            continue
        fg = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0)
        vol = float(fg.sum())
        zc = float((fg * s.Z).sum() / max(vol, 1e-12))
        pts.append(BubblePoint3D(t=round(k * dt, 1), zc=round(zc, 3),
                                 vz=round((zc - pts[-1].zc) / (every * dt), 4) if pts else 0.0,
                                 volume=round(vol, 2), gas_mass=round(s.gas_mass(), 3),
                                 p_ratio=round(s.gas_pressure_volume_average() / s.pg0, 4)))
        if keep_slices:
            slices.append(fg[:, ny // 2, :].tolist())
    return BubbleRise3DResult(radius, dt, pts, s.mass_drift(),
                              100.0 * (s.gas_mass() - mg0) / mg0, slices)


def dump(obj, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(asdict(obj), fh, indent=1)
