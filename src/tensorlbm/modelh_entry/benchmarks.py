"""Reference cases for the Model H entry solver.

Each function runs one documented benchmark and returns a frozen result object
holding the numbers the case is supposed to prove.  The cases are the ones the
solver was developed against; they are regression anchors, not illustrations.

B1  ``laplace_case``          static droplet: ``dp -> sigma / R`` (Laplace law)
B2  ``hydrostatic_case``      hydrostatic balance with a free surface, spurious currents
B4  ``piston_case``           moving-wall compression of an enclosed gas pocket
B5  ``closure_case``          water entry: cavity closure depth/time scaling

The gas benchmarks check the property this solver exists for: the gas pressure
is a *local* field ``p_g = cg2 * rho_g`` and never a total-mass-over-total-volume
diagnostic, yet it still satisfies the isothermal relation ``p V = const`` on a
closed pocket because compression genuinely shrinks cells.
"""

from __future__ import annotations

import json
import time
import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import os
import math

import numpy as np
import torch

from .config import BodyConfig, CaseConfig, FluidConfig, GasEOSConfig, NumericsConfig
from .operators import connected_components
from .solver import ModelH2D


def hydrostatic_pressure(s: ModelH2D) -> torch.Tensor:
    """Initial pressure with ``grad p = rho g``, integrated from the top wall.

    Starting from a uniform pressure launches an acoustic transient that has
    nothing to do with the physics being measured.
    """
    rho = s.rho_g + 0.5 * (s.phi + 1.0) * (s.rho_l - s.rho_g)
    col = rho.mean(dim=1)
    p = torch.zeros_like(col)
    for j in range(s.ny - 2, -1, -1):
        p[j] = p[j + 1] + 0.5 * (col[j] + col[j + 1]) * s.g_acc
    return p.reshape(-1, 1).expand(s.ny, s.nx).clone()


# ---------------------------------------------------------------------------- B1
@dataclass(frozen=True)
class LaplaceResult:
    radius: float
    eta: float
    dp: float
    reference: float
    ratio: float
    max_speed: float
    # radius reconstructed from the enclosed gas volume and the jump measured
    # against *that* radius: the physically correct reference for a diffuse
    # interface, whose phi=0.5 contour does not sit exactly at ``radius``.
    radius_eff: float = float("nan")
    ratio_eff: float = float("nan")


def laplace_case(radius: float, eta: float, steps: int = 400, sigma: float = 0.02,
                 dt: float = 0.02, nx: Optional[int] = None,
                 ny: Optional[int] = None, force_mode: str = "kort") -> LaplaceResult:
    """Static droplet in a periodic-like box; measures ``dp / (sigma/R)``.

    ``force_mode="kort"`` (default, matching the 3D benchmark) exercises the
    ``mu grad(phi)`` path built from ``beta``/``kappa``; ``"csf"`` uses the
    geometric curvature and is blind to them.
    """
    nx = nx or int(6 * radius + 40)
    ny = ny or nx
    case = CaseConfig(nx=nx, ny=ny,
                      fluid=FluidConfig(rho_l=1.0, rho_g=1.0, nu_l=0.1, nu_g=0.1,
                                        sigma=sigma, eta=eta, mobility=0.05),
                      body=BodyConfig(radius=0.0, depth=2.0 * ny, y_start=1e6),
                      numerics=NumericsConfig(dt=dt, gravity=0.0,
                                              force_mode=force_mode))
    s = ModelH2D(case)
    cx, cy = nx / 2.0, ny / 2.0
    s.phi = torch.tanh((torch.hypot(s.X - cx, s.Y - cy) - radius) / eta)
    s.p = torch.zeros_like(s.p)
    for _ in range(steps):
        s.step()
    r = torch.hypot(s.X - cx, s.Y - cy)
    pin = float(s.p[r < radius - 3 * eta - 1].mean())
    pout = float(s.p[r > radius + 3 * eta + 2].mean())
    dp = abs(pin - pout)
    ref = sigma / radius
    fg = torch.clamp((1.0 - s.phi.detach()) * 0.5, 0.0, 1.0)
    r_eff = float(torch.sqrt(fg.sum() / math.pi))
    return LaplaceResult(radius, eta, dp, ref, dp / ref, s.max_speed(),
                         radius_eff=r_eff, ratio_eff=dp * r_eff / sigma)


# ------------------------------------------------------------------ B1c RT
@dataclass(frozen=True)
class RTResult:
    eta: float
    k: float
    atwood: float
    sigma_theory: float
    sigma_measured: float
    ratio: float
    times: List[float]
    amplitudes: List[float]


def rt_case(nx: int = 48, ny: int = 96, eta: float = 2.0, nu: float = 0.02,
            rho_l: float = 1.0, rho_g: float = 0.5, gravity: float = 1e-3,
            a0: float = 2.0, dt: float = 0.05, steps: int = 5000,
            every: int = 200) -> RTResult:
    """Rayleigh-Taylor: heavy fluid over light, single cosine mode.

    Linear theory for two fluids sharing a kinematic viscosity ``nu``
    (Chandrasekhar) gives

        sigma = -nu k^2 + sqrt(nu^2 k^4 + A g k),

    with ``A = (rho_l - rho_g)/(rho_l + rho_g)``.  The amplitude is the rms
    deviation of the ``phi = 0.5`` contour, which removes the offset a single
    column would carry.

    Measured ratio is ~0.55-0.64 and depends on ``eta`` only weakly
    (0.553 at k*eta = 0.79, 0.635 at k*eta = 0.26), so the diffuse interface
    is *not* the cause; the remaining ~35 % points at the variable-density
    projection.  See results/3D_ALGO_AUDIT.txt AC.
    """
    lam = nx / 2.0
    k = 2.0 * math.pi / lam
    case = CaseConfig(nx=nx, ny=ny,
                      fluid=FluidConfig(rho_l=rho_l, rho_g=rho_g,
                                        nu_l=nu, nu_g=nu, sigma=0.0,
                                        eta=eta, mobility=0.02),
                      body=BodyConfig(radius=0.0, depth=2.0 * ny, y_start=1e6),
                      numerics=NumericsConfig(dt=dt, gravity=gravity,
                                              periodic_x=True, force_mode="kort"))
    s = ModelH2D(case)
    y0 = 0.5 * ny
    xx = torch.arange(nx, dtype=s.dtype)
    s.phi = torch.tanh((s.Y - y0 - a0 * torch.cos(k * xx)[None, :]) / eta)
    s.phi0 = float(s.liquid_volume())
    s.p = torch.zeros_like(s.p)

    A = (rho_l - rho_g) / (rho_l + rho_g)
    sig = -nu * k * k + math.sqrt(nu * nu * k ** 4 + A * gravity * k)

    def iface(col):
        above = torch.nonzero(col >= 0.5, as_tuple=False)
        if above.numel() == 0:
            return None
        j = int(above[0])
        if j < 1:
            return None
        c0, c1 = float(col[j - 1]), float(col[j])
        return (j - 1) + (0.5 - c0) / (c1 - c0 + 1e-30)

    ts, amps = [], []
    for n in range(1, steps + 1):
        s.step()
        if n % every:
            continue
        P = s.phi.detach()
        hs = [iface(P[:, i]) for i in range(nx)]
        hs = [h for h in hs if h is not None]
        if len(hs) < nx - 2:
            continue
        h = torch.tensor(hs, dtype=torch.float64)
        ts.append(n * dt)
        amps.append(float(torch.sqrt(((h - h.mean()) ** 2).mean())))

    meas = float("nan")
    if len(ts) > 4:
        t = torch.tensor(ts, dtype=torch.float64)
        a = torch.tensor(amps, dtype=torch.float64)
        w = (a > 1.5) & (a < 6.0)
        if int(w.sum()) > 4:
            tw, aw = t[w], torch.log(a[w])
            tm, am = float(tw.mean()), float(aw.mean())
            meas = float(((tw - tm) * (aw - am)).sum() / ((tw - tm) ** 2).sum())
    return RTResult(eta=eta, k=k, atwood=A, sigma_theory=sig,
                    sigma_measured=meas, ratio=meas / sig,
                    times=ts, amplitudes=amps)


# ---------------------------------------------------------------- B1b Poiseuille
@dataclass(frozen=True)
class PoiseuilleResult:
    ny: int
    linferr: float            # max |u-u_exact| / u_max
    wall_ratio: float         # u(wall row) / u_exact
    centre_ratio: float
    profile: List[float]
    exact: List[float]


def poiseuille_case(ny: int = 32, nx: int = 8, nu: float = 2.0,
                    body_force: float = 1e-3, dt: float = 0.2,
                    steps: Optional[int] = None) -> PoiseuilleResult:
    """Plane channel driven by a constant body force, periodic in x.

    Walls are no-slip at the two y-faces ``y = 0`` and ``y = ny`` (unit
    spacing), so the exact solution at the cell centres ``y = j + 1/2`` is

        u(y) = body_force / (2 nu) * y * (ny - y).

    This is the case that exposes the viscous-operator stencil: a wide
    (4*dy) Laplacian decouples odd and even rows and produces a staircase
    profile with ~100% error on the wall row, while the compact MAC operator
    is second-order (see results/3D_ALGO_AUDIT.txt AB).
    """
    steps = steps or int(4.0 * ny * ny / nu / dt) + 200
    case = CaseConfig(nx=nx, ny=ny,
                      fluid=FluidConfig(rho_l=1.0, rho_g=1.0, nu_l=nu, nu_g=nu,
                                        sigma=0.02, eta=3.0, mobility=0.02),
                      body=BodyConfig(radius=0.0, depth=2.0 * ny, y_start=1e6),
                      numerics=NumericsConfig(dt=dt, gravity=0.0,
                                              periodic_x=True,
                                              body_force_x=body_force))
    s = ModelH2D(case)
    s.phi = torch.ones_like(s.phi)
    s.p = torch.zeros_like(s.p)
    for _ in range(steps):
        s.step()
    uc = 0.5 * (s.ux[:, :-1] + s.ux[:, 1:])[:, nx // 2]
    y = torch.arange(ny, dtype=s.dtype, device=s.device) + 0.5
    ex = body_force / (2.0 * nu) * y * (ny - y)
    err = float(((uc - ex).abs() / ex.abs().max()).max())
    return PoiseuilleResult(ny=ny, linferr=err,
                            wall_ratio=float(uc[0] / ex[0]),
                            centre_ratio=float(uc[ny // 2] / ex[ny // 2]),
                            profile=[float(v) for v in uc],
                            exact=[float(v) for v in ex])


# ---------------------------------------------------------------------------- B2
@dataclass(frozen=True)
class HydrostaticResult:
    steps: List[int]
    max_speed: List[float]
    rms_speed: List[float]
    gas_volume: List[float]


def hydrostatic_case(steps: int = 1200, every: int = 200) -> HydrostaticResult:
    """Flat interface under gravity with a compressible gas on top."""
    nx, ny = 80, 160
    case = CaseConfig(nx=nx, ny=ny,
                      fluid=FluidConfig(rho_l=1.0, rho_g=0.5, nu_l=0.05, nu_g=0.05,
                                        sigma=0.02, eta=3.0, mobility=0.02),
                      body=BodyConfig(radius=0.0, depth=2.0 * ny, y_start=1e6),
                      gas=GasEOSConfig(enabled=True),
                      numerics=NumericsConfig(dt=0.05, gravity=1e-3))
    s = ModelH2D(case)
    s.phi = torch.ones((ny, nx), dtype=s.dtype, device=s.device)
    s.phi[:30, :] = -1.0
    y = s.Y[27:33, :]
    s.phi[27:33, :] = torch.tanh((y - 30.0) / s.fluid.eta)
    s.enable_gas_eos()
    s.p = s.pg0 + 1e-3 * (ny - s.Y)
    rec_steps, umax, urms, vgas = [], [], [], []
    for k in range(1, steps + 1):
        s.step()
        if k % every == 0:
            # staggered velocities are not the same shape: interpolate to centres
            uc = 0.5 * (s.ux[:, :-1] + s.ux[:, 1:])
            vc = 0.5 * (s.uy[:-1, :] + s.uy[1:, :])
            u = torch.sqrt(uc ** 2 + vc ** 2)
            rec_steps.append(k)
            umax.append(float(u.max()))
            urms.append(float(torch.sqrt((u ** 2).mean())))
            vgas.append(s.gas_volume())
    return HydrostaticResult(rec_steps, umax, urms, vgas)


# ---------------------------------------------------------------------------- B4
@dataclass(frozen=True)
class PistonPoint:
    t: float
    lid: float
    gas_volume: float
    geometric_volume: float
    rho_g: float
    p_eos: float
    p_isothermal: float
    ratio: float
    bulk_speed: float
    gas_mass: float


@dataclass(frozen=True)
class PistonResult:
    points: List[PistonPoint]
    v0: float
    p0: float
    mg0: float
    mass_drift_percent: float
    field: List[float] = field(default_factory=list)


@dataclass
class BranchPoint:
    """One sample of the two-branch water-into-gas split."""

    t: float
    x_piston: float
    v_a: float
    v_b: float
    dv_a: float
    dv_b: float
    p_a: float
    p_b: float
    mg_a: float
    mg_b: float
    front_a: float
    front_b: float


@dataclass
class BranchResult:
    points: List[BranchPoint]
    v_a0: float
    v_b0: float
    p0: float
    final: BranchPoint


def two_branch_case(nx: int = 160, ny: int = 44, v_piston: float = 0.02,
                    steps: int = 1000, every: int = 100, eta: float = 2.0,
                    rho_g: float = 0.5, nu: float = 0.02, dt: float = 0.05,
                    cg2: float = 1.0, sigma: float = 0.0,
                    force_mode: str = "csf", verbose: bool = True,
                    snap_dir: Optional[str] = None,
                    snap_every: Optional[int] = None) -> BranchResult:
    """Water pushed into a gas-filled pore network with one open and one dead branch.

    Geometry (all lengths in cells, walls are ``chi = 1``)::

        x<12            inlet shaft, y in [8,36)
        12<=x<120       branch A (the "through" one), y in [8,18)
        120<=x<150      large end reservoir of A, y in [6,38)
        12<=x<80        branch B (the dead end), y in [28,36)  -- closed at x=80

    Water occupies ``x < 20`` at t = 0, the rest is gas.  A plate at the far left
    advances at ``v_piston``.  Because both branches are sealed, gas can only be
    compressed, and the split is set entirely by the *compressibility stiffness*
    of each branch, ``V_branch / p0``:

        isothermal, equal pressure in a connected network  =>  dV/V is the same
        in both branches  =>  dv_a/dv_b = V_a/V_b.

    That ratio is the quantitative acceptance target; the qualitative target is
    that the dead end stops taking liquid once its pressure has caught up.
    """
    yy = torch.arange(ny).reshape(-1, 1)
    xx = torch.arange(nx).reshape(1, -1)
    X, Y = xx.expand(ny, nx), yy.expand(ny, nx)

    inlet = (X < 12) & (Y >= 8) & (Y < 36)
    chA = (X >= 12) & (X < 120) & (Y >= 8) & (Y < 18)
    capA = (X >= 120) & (X < 150) & (Y >= 6) & (Y < 38)
    chB = (X >= 12) & (X < 80) & (Y >= 28) & (Y < 36)
    fluid = inlet | chA | capA | chB
    branchA = chA | capA
    branchB = chB

    case = CaseConfig(nx=nx, ny=ny,
                      fluid=FluidConfig(rho_l=1.0, rho_g=rho_g, nu_l=nu, nu_g=nu,
                                        sigma=sigma, eta=eta, mobility=0.0),
                      body=BodyConfig(radius=0.0, depth=2.0 * ny, y_start=1e6,
                                      lid_x=(4.0, v_piston)),
                      gas=GasEOSConfig(enabled=True, couple=True, dirichlet=False,
                                       relax=0.3, transport="density"),
                      numerics=NumericsConfig(dt=dt, gravity=0.0, solid_bc=1,
                                              no_prepcorr=True, phi_fix=True,
                                              phi_fix_mode="normal", adv_order=5,
                                              force_mode=force_mode))
    s = ModelH2D(case)

    def _refresh() -> None:
        plate = s.X <= s.lidx0
        s.chi = ((~fluid) | plate).to(s.dtype)
        s.solid = s.chi > 0.5

    s.refresh_body = _refresh
    s.refresh_body()

    s.phi = torch.where(fluid & (s.X < 20), torch.ones_like(s.phi),
                        -torch.ones_like(s.phi))
    s.phi0 = float(s.liquid_volume())
    s.enable_gas_eos(cg2=cg2)
    s.p = torch.full_like(s.p, s.pg0)
    s.uy = torch.zeros_like(s.uy)

    def vols():
        fg = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0) * fluid.to(s.dtype)
        return fg

    fg = vols()
    v_a0, v_b0 = float(fg[branchA].sum()), float(fg[branchB].sum())
    p0 = float(s.pg0)

    def measure() -> BranchPoint:
        fg = vols()
        ca = fg[branchA] > 0.5
        cb = fg[branchB] > 0.5
        xa = torch.nonzero(branchA & (s.X < 119))[0]
        fa = float(ca.sum()) / float(branchA.sum())
        fb = float(cb.sum()) / float(branchB.sum())
        pa = float(s.pg[branchA & (fg > 0.7)].mean()) if bool((branchA & (fg > 0.7)).any()) else float("nan")
        pb = float(s.pg[branchB & (fg > 0.7)].mean()) if bool((branchB & (fg > 0.7)).any()) else float("nan")
        return BranchPoint(t=round(s.t * s.dt, 3), x_piston=round(s.lidx0, 2),
                           v_a=round(float(fg[branchA].sum()), 3),
                           v_b=round(float(fg[branchB].sum()), 3),
                           dv_a=round(v_a0 - float(fg[branchA].sum()), 3),
                           dv_b=round(v_b0 - float(fg[branchB].sum()), 3),
                           p_a=round(pa, 6), p_b=round(pb, 6),
                           mg_a=round(float(s.mg[branchA].sum()), 5),
                           mg_b=round(float(s.mg[branchB].sum()), 5),
                           front_a=round(float(ca.to(torch.float32).mean()), 4),
                           front_b=round(float(cb.to(torch.float32).mean()), 4))

    hist = [measure()]
    if snap_dir:
        os.makedirs(snap_dir, exist_ok=True)
        np.save(os.path.join(snap_dir, "phi_%05d.npy" % 0),
                s.phi.detach().cpu().numpy())
    for k in range(1, steps + 1):
        s.step()
        if k % every == 0:
            pt = measure()
            hist.append(pt)
            if verbose and (k % (every * 3) == 0):
                print("t=%6.2f xp=%5.2f dVa=%7.2f dVb=%6.2f pA=%.5f pB=%.5f" %
                      (pt.t, pt.x_piston, pt.dv_a, pt.dv_b, pt.p_a, pt.p_b), flush=True)
        if snap_dir and snap_every and (k % snap_every == 0):
            np.save(os.path.join(snap_dir, "phi_%05d.npy" % k),
                    s.phi.detach().cpu().numpy())
    return BranchResult(hist, v_a0, v_b0, p0, hist[-1])


@dataclass
class PipePoint:
    """One sample of the piston-driven, dead-end gas displacement."""

    t: float
    x_piston: float
    x_front: float
    p_gas: float
    pv_ratio: float          # p_g V_g / (p_g0 V_g0), isothermal check
    v_gas: float
    v_gas_book: float        # V0 - A*(dx_piston - dx_front), volume bookkeeping
    gas_mass: float
    p_inlet: float
    front_speed: float


@dataclass
class PipeResult:
    points: List[PipePoint]
    v0: float
    p0: float
    m0: float
    grid: Tuple[int, int]
    final: PipePoint


def piston_pipe_case(nx: int = 200, ny: int = 20, wall: int = 2, x_piston0: float = 4.0,
                     front0: float = 0.60, v_piston: float = 0.02, steps: int = 3000,
                     every: int = 100, eta: float = 2.0, rho_g: float = 0.5,
                     nu: float = 0.02, dt: float = 0.05, relax: float = 0.3,
                     transport: str = "density", cg2: float = 1.0,
                     verbose: bool = True) -> PipeResult:
    """Piston-driven displacement of a compressible gas pocket in a dead-end channel.

    A solid plate at ``x <= x_piston0`` advances with ``v_piston``; the right end is
    a closed wall, so the gas trapped ahead of the liquid front can only be
    compressed.  This is the pore-scale unit of water-gas displacement in porous
    media: ``piston-like`` (compact) invasion of a dead-end gas cluster.

    Four independent bookkeeping identities are checked per sample:
      (1) total gas mass ``sum(mg)`` constant (no flux through any wall),
      (2) volume accounting ``V_g = V0 - A*(dx_piston - dx_front)``,
      (3) isothermal EOS ``p_g V_g / (p_g0 V_g0) -> 1``,
      (4) inlet excess pressure ``p_inlet - p_gas`` balances the viscous drop of the
          liquid slug that is being squeezed out.
    """
    A = float(ny - 2 * wall)
    x_wall = float(nx - wall - 1)
    x_if = front0 * nx
    case = CaseConfig(nx=nx, ny=ny,
                      fluid=FluidConfig(rho_l=1.0, rho_g=rho_g, nu_l=nu, nu_g=nu,
                                        sigma=0.0, eta=eta, mobility=0.0),
                      body=BodyConfig(radius=0.0, depth=2.0 * ny, y_start=1e6,
                                      lid_x=(x_piston0, v_piston)),
                      # NOTE: the ghost-fluid/Dirichlet pressure path mis-places the
                      # reference level on a long liquid slug (measured inlet ~25 vs
                      # p_gas 0.083).  The beta/CG path is well posed here.
                      gas=GasEOSConfig(enabled=True, couple=True, dirichlet=False,
                                       relax=relax, transport=transport),
                      numerics=NumericsConfig(dt=dt, gravity=0.0, solid_bc=1,
                                              no_prepcorr=True, phi_fix=True,
                                              phi_fix_mode="normal", adv_order=5))
    s = ModelH2D(case)

    # side walls and the closed downstream end, layered on top of the moving plate
    _orig = s.refresh_body

    def _refresh() -> None:
        _orig()
        s.chi[:wall, :] = 1.0
        s.chi[-wall:, :] = 1.0
        s.chi[:, nx - wall:] = 1.0
        s.solid = s.chi > 0.5

    s.refresh_body = _refresh
    s.refresh_body()

    s.phi = -torch.tanh((s.X - x_if) / eta)   # liquid left of the front, gas right
    # phi_fix conserves liquid volume against phi0, captured in the constructor
    # from an all-liquid field; refresh it or the gas pocket is refilled.
    s.phi0 = float(s.liquid_volume())
    s.enable_gas_eos(cg2=cg2)
    s.p = torch.full_like(s.p, s.pg0)
    s.uy = torch.zeros_like(s.uy)

    fg0 = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0) * (1.0 - s.chi)
    v0 = float(fg0.sum())
    p0 = float(s.pg0)
    m0 = float(s.mg.sum())

    def measure() -> PipePoint:
        fg = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0) * (1.0 - s.chi)
        cols = (fg[wall:ny - wall, :] > 0.5).to(torch.float32).mean(dim=0)
        gas_cols = cols > 0.5
        if bool(gas_cols.any()):
            x_front = float(torch.nonzero(gas_cols)[0].item())
        else:
            x_front = float(nx - wall)
        v = float(fg.sum())
        core = fg > 0.7
        pg = float(s.gas_pressure_volume_average())
        pcell = float(s.pg[core].mean()) if bool(core.any()) else pg
        liq = (fg < 0.05) & (~s.solid) & (s.X > 0.05 * nx) & (s.X < 0.5 * nx)
        p_in = float(s.p[liq].mean()) if bool(liq.any()) else float("nan")
        dxp = s.lidx0 - x_piston0
        return PipePoint(t=round(s.t * s.dt, 3), x_piston=round(s.lidx0, 2),
                         x_front=round(x_front, 2), p_gas=round(pcell, 6),
                         pv_ratio=round(pcell * v / (p0 * v0), 4) if v > 0 else float("nan"),
                         v_gas=round(v, 3),
                         v_gas_book=round(v0 - A * (dxp - (x_front - x_if)), 3),
                         gas_mass=round(float(s.mg.sum()), 5),
                         p_inlet=round(p_in, 6),
                         front_speed=float("nan"))

    hist = [measure()]
    for k in range(1, steps + 1):
        s.step()
        if k % every == 0:
            pt = measure()
            prev = hist[-1]
            sp = (pt.x_front - prev.x_front) / (every * dt)
            hist.append(PipePoint(**{**asdict(pt), "front_speed": round(sp, 5)}))
            if verbose and (k % (every * 5) == 0):
                print("t=%7.2f xf=%6.2f Vg=%8.2f/pv=%.4f mg=%.4f pin=%.5f pg=%.5f" %
                      (pt.t, pt.x_front, pt.v_gas, pt.pv_ratio, pt.gas_mass,
                       pt.p_inlet, pt.p_gas), flush=True)
    return PipeResult(hist, v0, p0, m0, (nx, ny), hist[-1])


def piston_case(rows: int = 6, lid_velocity: float = 0.06, steps: int = 4000,
                every: int = 200, relax: float = 0.3,
                transport: str = "mass") -> PistonResult:
    """Compress an enclosed gas pocket with a moving plate.

    Acceptance: ``V`` follows the plate geometry, ``p_EOS = cg2 rho_g`` rises,
    ``p V / (p0 V0) -> 1`` and the total gas mass does not drift.  Everything is
    evaluated cell by cell; the isothermal ratio is used only as a check.
    """
    nx, ny = int(rows), 100
    y_interface, y_lid = 20.0, 70.0
    case = CaseConfig(nx=nx, ny=ny,
                      fluid=FluidConfig(rho_l=1.0, rho_g=0.5, nu_l=0.02, nu_g=0.02,
                                        sigma=0.0, eta=3.0, mobility=0.0),
                      body=BodyConfig(radius=0.0, depth=2.0 * ny, y_start=1e6,
                                      lid=(y_lid, -lid_velocity)),
                      gas=GasEOSConfig(enabled=True, couple=True, dirichlet=True,
                                       relax=relax, transport=transport),
                      numerics=NumericsConfig(dt=0.05, gravity=0.0, solid_bc=1,
                                              no_prepcorr=True, phi_fix=True,
                                              phi_fix_mode="normal"))
    s = ModelH2D(case)
    s.phi = torch.tanh((s.Y - y_interface) / s.fluid.eta)
    # the EOS must be initialised from the *final* initial phi, not the
    # constructor default, otherwise the gas inventory starts at zero
    s.enable_gas_eos()
    s.p = torch.full_like(s.p, s.pg0)
    s.uy = torch.where(
        torch.arange(s.uy.shape[0], device=s.device).reshape(-1, 1) >= y_interface,
        torch.full_like(s.uy, -lid_velocity), torch.zeros_like(s.uy))

    v_ref = float(torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0).sum())

    def snap() -> PistonPoint:
        fg = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0)
        core = fg > 0.7
        v = float(fg.sum())
        uc = 0.5 * (s.uy[1:, :] + s.uy[:-1, :])
        pg = s.gas_pressure_volume_average()
        return PistonPoint(t=round(s.t * s.dt, 2), lid=round(s.lid_y, 2), gas_volume=round(v, 3),
                           geometric_volume=round(_v0 - nx * lid_velocity * s.t * s.dt, 3),
                           rho_g=round(float(s.rho_g[core].mean()), 6) if bool(core.any()) else float("nan"),
                           p_eos=round(float(s.pg[core].mean()), 6) if bool(core.any()) else float("nan"),
                           p_isothermal=round(pg, 6), ratio=float("nan"),
                           bulk_speed=round(float(uc[45, nx // 2]), 5),
                           gas_mass=round(float(s.mg.sum()), 4))

    _v0 = v_ref
    hist = [snap()]
    v_init, p_init, m_init = hist[0].gas_volume, hist[0].p_eos, hist[0].gas_mass
    for k in range(1, steps + 1):
        s.step()
        if k % every == 0:
            h = hist[-1]
            point = snap()
            ratio = point.p_eos / (p_init * v_init / point.gas_volume)
            point = PistonPoint(**{**asdict(point), "ratio": round(ratio, 4)})
            hist.append(point)
            if point.p_eos == point.p_eos and point.gas_volume <= 0.05 * v_init:
                break
    return PistonResult(hist, v_init, p_init, m_init,
                        100.0 * (hist[-1].gas_mass - m_init) / m_init)


# ---------------------------------------------------------------------------- B5
@dataclass(frozen=True)
class ClosureResult:
    v0: float
    fr: float
    we: float
    bo: float
    diameter: float
    t_close: Optional[float]
    h_close: Optional[float]
    h_over_d: Optional[float]
    pocket_volume: Optional[float]
    pocket_pressure_ratio: Optional[float]
    hp_prediction: float
    tp_prediction: float
    trace: List[dict] = field(default_factory=list)


def closure_case(v0: float = 0.20, max_steps: int = 12000, every: int = 25,
                 nu: float = 0.004, sigma: float = 0.008, rho_g: float = 0.5,
                 tail: float = 150.0, verbose: bool = False,
                 adv_order: int = 5, eta: float = 4.0, dt: float = 0.05,
                 snap_dir: Optional[str] = None, snap_every: int = 100) -> ClosureResult:
    """Water entry of a sharp disk; measures cavity closure depth and time.

    Literature scaling (deep-seal regime, ``Fr = U^2/(gD)``)::

        h_p / d = 0.623 Fr^(1/2)          (arXiv:2510.27622 eq. 4.7)
        t_p     = 2.03 sqrt(d / (2 g))    (Duclaux 2007; JFM 2019)

    Closure is detected as the first pure gas parcel that is larger than 12
    cells and does not touch the bottom rows, i.e. the cavity has been cut off
    from the atmosphere.
    """
    case = CaseConfig(nx=90, ny=140,
                      fluid=FluidConfig(rho_l=1.0, rho_g=rho_g, nu_l=nu, nu_g=nu,
                                        sigma=sigma, eta=eta, mobility=0.02),
                      body=BodyConfig(radius=10.0, depth=110.0, y_start=1e6,
                                      rho_solid=3.0, pen=1.0, sharp=True),
                      gas=GasEOSConfig(enabled=True, couple=True, dirichlet=True, relax=0.3),
                      # no_prepcorr is a zero-gravity shortcut; with a
                      # hydrostatic head it must stay off (see NumericsConfig)
                      numerics=NumericsConfig(dt=dt, gravity=5e-4, solid_bc=1,
                                              no_prepcorr=False, fsmooth=True,
                                              phi_fix=True, phi_fix_mode="normal",
                                              adv_order=adv_order))
    s = ModelH2D(case)
    d = 2.0 * s.R
    s.cy = s.depth + s.R + 4.0
    s.refresh_body()
    s.vy = -v0
    s.p = hydrostatic_pressure(s)
    s.phi0 = float(s.liquid_volume())
    fr = v0 * v0 / (s.g_acc * d)
    we = v0 * v0 * d / sigma
    bo = we / fr

    trace = []
    closed = None
    t_close = None
    for k in range(1, max_steps + 1):
        s.step()
        if k % every:
            continue
        fg = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0)
        lab = connected_components(fg > 0.5)
        best = None
        for i in range(1, int(lab.max().item()) + 1):
            m = lab == i
            if int(m.sum()) < 12:
                continue
            if bool(m[-3:, :].any()):
                continue
            ys = torch.nonzero(m)[:, 0]
            vol = float(fg[m].sum())
            cand = (vol, float(ys.max()), float(s.pg[m].mean()))
            if best is None or cand[0] > best[0]:
                best = cand
        rec = dict(t=round(k * s.dt, 1), cy=round(s.cy, 2), vy=round(s.vy, 4))
        if best is not None:
            vol, ytop, pp = best
            rec.update(Vp=round(vol, 1), hp=round(s.depth - ytop, 1),
                       pp=round(pp, 6), pp0=round(pp / s.pg0, 3),
                       Mg=round(float(s.mg.sum()), 2), drift=round(s.mass_drift(), 4))
            if closed is None:
                closed, t_close = rec, k
                closed.update(pocket_volume=vol, pocket_pressure=pp, t_close=round(k * s.dt, 1))
        if snap_dir is not None and k % snap_every == 0:
            _save_frame(fg, k * s.dt, None if "hp" not in rec else rec["hp"] / d,
                        out=snap_dir, tag="f_%05d" % k)
        trace.append(rec)
        if verbose and (len(trace) % 20 == 0 or "Vp" in rec):
            print("t=%6.1f cy=%7.2f vy=%+.4f %s" % (
                rec["t"], rec["cy"], rec["vy"],
                "" if "Vp" not in rec else "h_p=%.1f V=%.1f p=%.3f p0"
                % (rec["hp"], rec["Vp"], rec["pp0"])), flush=True)
        if closed is not None and (k - t_close) * s.dt >= tail:
            break
    return ClosureResult(
        v0=v0, fr=fr, we=we, bo=bo, diameter=d,
        t_close=None if closed is None else closed["t_close"],
        h_close=None if closed is None else closed["hp"],
        h_over_d=None if closed is None else closed["hp"] / d,
        pocket_volume=None if closed is None else closed["pocket_volume"],
        pocket_pressure_ratio=None if closed is None else closed["pp0"],
        hp_prediction=0.623 * float(fr) ** 0.5 * d,
        tp_prediction=2.03 * float(d / (2 * s.g_acc)) ** 0.5,
        trace=trace)


def _save_frame(fg, t: float, h_over_d, out: str, tag: str) -> None:
    """One PNG of the gas fraction, for making a movie with ffmpeg."""
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.4, 5.2), dpi=110)
    ax.imshow(fg.numpy(), origin="lower", cmap="Blues_r", vmin=0.0, vmax=1.0,
              interpolation="nearest")
    title = "t = %.0f" % t
    if h_over_d is not None:
        title += "   h/d = %.2f" % h_over_d
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x", fontsize=8)
    ax.set_ylabel("depth  (y, cells)", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.savefig(os.path.join(out, tag + ".png"), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------- V5 (2-D)
@dataclass(frozen=True)
class DamPoint:
    t: float
    tau: float
    front: float
    x_star: float
    gas_volume: float
    gas_drift_percent: float


@dataclass(frozen=True)
class DamBreakResult:
    nx: int
    ny: int
    a: float
    h: float
    points: List[DamPoint]
    liquid_drift_percent: float


def dambreak_case(nx: int = 120, ny: int = 60, a: float = 20.0, h: float = 40.0,
                  steps: int = 6000, every: int = 100, dt: float = 0.05,
                  eta: float = 3.0, sigma: float = 0.02, nu: float = 0.001,
                  rho_g: float = 0.5, gravity: float = 1e-3,
                  adv_order: int = 5, snap_dir: Optional[str] = None,
                  snap_every: int = 150) -> DamBreakResult:
    """Collapse of a rectangular column (Martin & Moyce configuration).

    A column ``a`` wide and ``h`` tall is released into a dry bed; the run reports
    the leading-edge position in the classical non-dimensionalisation
    ``tau = t sqrt(2g/a)``, ``X* = x_front / a``.

    Reported here, because they are checkable without an experiment:
      * monotone front, no reversal;
      * gas inventory constant;
      * the 1-D wave speed ``X*/tau`` settling to a plateau rather than drifting.

    The Martin & Moyce measurements themselves are not embedded as a table -- a
    remembered table is not a benchmark.  Whoever runs this against the paper
    should load the digitised points, not compare to a remembered constant.
    """
    case = CaseConfig(nx=nx, ny=ny,
                      fluid=FluidConfig(rho_l=1.0, rho_g=rho_g, nu_l=nu, nu_g=nu,
                                        sigma=sigma, eta=eta, mobility=0.02),
                      body=BodyConfig(radius=0.0, depth=2.0 * ny, y_start=1e6),
                      gas=GasEOSConfig(enabled=True, couple=True, dirichlet=True, relax=0.3),
                      numerics=NumericsConfig(dt=dt, gravity=gravity, solid_bc=1,
                                              no_prepcorr=False, phi_fix=True,
                                              phi_fix_mode="normal", adv_order=adv_order))
    s = ModelH2D(case)
    d = torch.minimum(a - s.X, h - s.Y)
    s.phi = torch.tanh(d / eta)
    s.enable_gas_eos()
    s.p = hydrostatic_pressure(s)
    s.phi0 = float(s.liquid_volume())
    vg0 = float(torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0).sum())
    mg0 = float(s.mg.sum())
    scale = (2.0 * gravity / a) ** 0.5

    pts: List[DamPoint] = []
    for k in range(1, steps + 1):
        s.step()
        if snap_dir is not None and k % snap_every == 0:
            # Snapshots are independent of ``every``: the movie needs many frames,
            # the diagnostics only a few.
            vgs = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0)
            rows_ = s.phi[2, :]
            idx_ = torch.nonzero(rows_ > 0.0).flatten()
            fr_ = float(s.X[2, idx_[-1]]) if idx_.numel() else 0.0
            _save_frame(vgs, k * dt, fr_ / a, out=snap_dir, tag="d_%05d" % k)
        if k % every:
            continue
        row = s.phi[2, :]
        idx = torch.nonzero(row > 0.0).flatten()
        front = float(s.X[2, idx[-1]]) if idx.numel() else 0.0
        vg = torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0)
        pts.append(DamPoint(t=round(k * dt, 2), tau=round(k * dt * scale, 3),
                            front=round(front, 3), x_star=round(front / a, 3),
                            gas_volume=round(float(vg.sum()), 2),
                            gas_drift_percent=round(100.0 * (float(s.mg.sum()) / mg0 - 1.0), 4)))
        if not bool(torch.isfinite(s.phi).all()):
            break
    return DamBreakResult(nx=nx, ny=ny, a=a, h=h, points=pts,
                          liquid_drift_percent=s.mass_drift())


def dump(obj, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(asdict(obj), fh, indent=1)


# ---------------------------------------------------------------------------- B8
@dataclass(frozen=True)
class BrethertonPoint:
    t: float
    ub: float
    ca: float
    film_lo: float
    film_hi: float
    two_t_over_h: float
    theory: float
    ratio: float
    bubble_len: float


@dataclass(frozen=True)
class BrethertonResult:
    points: List[BrethertonPoint]
    h: float
    wall: int
    final: BrethertonPoint


def bretherton_case(nx: Optional[int] = None, ny: int = 28, wall: int = 2,
                    eta: float = 2.0, sigma: float = 0.05, mu: float = 0.05,
                    rho_g: float = 0.5, u_mean: float = 0.05,
                    bubble_len_frac: float = 0.45, bubble_wid_frac: float = 0.90,
                    dt: float = 0.2, steps: int = 6000, every: int = 500,
                    verbose: bool = True) -> BrethertonResult:
    """Bretherton / Taylor bubble driven down a plane channel.

    A long gas bubble almost fills a no-slip channel; liquid can only pass
    through the film, so the bubble runs faster than the mean flow and the film
    thickness obeys ``2t/H = 0.643 (3Ca)^{2/3}`` at small ``Ca`` (Bretherton
    1961), with the Aussillous-Quere extension
    ``0.643(3Ca)^{2/3} / (1 + 0.643*2.5*(3Ca)^{2/3})`` outside the
    ``Ca < 3e-3`` asymptote.

    x is periodic and the mean velocity is pinned (a periodic Poisson cannot
    carry the linear pressure ramp of a body force).  The bubble is free to
    translate; its speed is measured by an unwrapped centroid track.
    """
    nx = 10 * (ny - 2 * wall) if nx is None else int(nx)
    H = float(ny - 2 * wall)
    case = CaseConfig(nx=nx, ny=ny,
                      fluid=FluidConfig(rho_l=1.0, rho_g=rho_g,
                                        nu_l=mu, nu_g=mu,
                                        sigma=sigma, eta=eta, mobility=1e-4),
                      body=BodyConfig(radius=0.0, depth=2.0 * ny, y_start=1e6),
                      numerics=NumericsConfig(dt=dt, gravity=0.0, solid_bc=1,
                                              no_prepcorr=False, phi_fix=True,
                                              adv_order=5, periodic_x=True,
                                              flux_target=u_mean))
    s = ModelH2D(case)
    s.chi[:wall, :] = 1.0
    s.chi[-wall:, :] = 1.0
    s.solid = s.chi > 0.5

    xc, yc = 0.5 * nx, 0.5 * ny
    a = 0.5 * bubble_len_frac * nx
    b = 0.5 * bubble_wid_frac * H
    rr = torch.sqrt(((s.X - xc) / a) ** 2 + ((s.Y - yc) / b) ** 2)
    s.phi = torch.tanh((rr - 1.0) * b / eta)
    # phi_fix conserves liquid volume against ``phi0``, which was captured in the
    # constructor from an all-liquid field.  Without this line the bubble is
    # refilled within a few steps and the film measurement sees no gas at all.
    s.phi0 = float(s.liquid_volume())

    span = slice(wall, ny - wall)
    fluid_cols = torch.ones(nx, dtype=torch.bool, device=s.device)

    import numpy as np

    def state(t, ub):
        phi = s.phi.detach().cpu().numpy()
        bub = phi[wall:ny - wall, :] < 0.0
        counts = bub.sum(axis=0)
        has = counts > 0
        if not has.any():
            return BrethertonPoint(t=round(t, 2), ub=round(ub, 5), ca=0.0,
                                   film_lo=float("nan"), film_hi=float("nan"),
                                   two_t_over_h=float("nan"), theory=0.0,
                                   ratio=float("nan"), bubble_len=0.0)
        yy = np.arange(wall, ny - wall).reshape(-1, 1).repeat(nx, axis=1)
        lo_all = np.where(bub, yy, 10 ** 6).min(axis=0)
        hi_all = np.where(bub, yy, -10 ** 6).max(axis=0)
        lo = lo_all - wall
        hi = (ny - 1 - wall) - hi_all
        xcol = np.arange(nx)
        win = np.abs(((xcol - xc + 0.5 * nx) % nx) - 0.5 * nx) < 0.25 * nx
        mid = has & win
        if mid.sum() < 4:
            mid = has
        fl = float(lo[mid].mean())
        fh = float(hi[mid].mean())
        two_t = 0.5 * (fl + fh) * 2.0
        ca = mu * max(ub, 0.0) / sigma
        base = 0.643 * (3.0 * ca) ** (2.0 / 3.0) if ca > 0 else 0.0
        th = base / (1.0 + 0.643 * 2.5 * (3.0 * ca) ** (2.0 / 3.0)) if ca > 0 else 0.0
        return BrethertonPoint(t=round(t, 2), ub=round(ub, 5), ca=round(ca, 5),
                               film_lo=round(fl, 3), film_hi=round(fh, 3),
                               two_t_over_h=round(two_t / H, 4), theory=round(th, 4),
                               ratio=round((two_t / H) / th, 3) if th > 0 else float("nan"),
                               bubble_len=round(float(has.sum()), 1))

    pts = []
    xcm_prev = None
    xcm_unwrapped = 0.0
    t = 0.0
    p0 = state(0.0, 0.0)
    pts.append(p0)
    for k in range(1, steps + 1):
        s.step()
        t += s.dt
        bub = s.phi < 0.0
        m = bub[span, :].to(s.dtype)
        w = float(m.sum())
        if w > 0:
            xcm = float((m.sum(dim=0) * torch.arange(nx, dtype=s.dtype, device=s.device)).sum()) / w
            if xcm_prev is not None:
                d = xcm - xcm_prev
                if d > 0.5 * nx:
                    d -= nx
                elif d < -0.5 * nx:
                    d += nx
                xcm_unwrapped += d
            xcm_prev = xcm
            ub = xcm_unwrapped / (t - 0.0) if t > 0 else 0.0
        else:
            ub = 0.0
        if k % every == 0:
            pt = state(t, ub)
            pts.append(pt)
            if verbose:
                print("t=%7.1f Ub=%+.4f Ca=%.4f film=%.2f/%.2f 2t/H=%.4f theory=%.4f ratio=%.3f" % (
                    pt.t, pt.ub, pt.ca, pt.film_lo, pt.film_hi, pt.two_t_over_h, pt.theory, pt.ratio),
                    flush=True)
    return BrethertonResult(pts, H, wall, pts[-1])


@dataclass
class PorousResult:
    """Piston-driven displacement of a compressible gas through a cylinder array."""

    nx: int
    ny: int
    porosity: float
    v0: float
    v1: float
    displaced_frac: float
    gas_mass: float
    gas_mass_drift: float
    bins: List[float]              # residual gas fraction: upstream / middle / downstream
    p_mean: float
    points: List[dict] = field(default_factory=list)


def porous_case(nx: int = 130, ny: int = 64, radius: float = 4.5,
                ncol: int = 6, nrow: int = 5, x0: float = 22.0, dx: float = 18.0,
                y0: float = 8.0, dy: float = 12.0, v_piston: float = 0.15,
                steps: int = 4000, every: int = 200, eta: float = 2.0,
                rho_g: float = 0.5, nu: float = 0.02, dt: float = 0.05,
                cg2: float = 1.0, sigma: float = 0.0, force_mode: str = "csf",
                adv_order: int = 5, snap_dir: Optional[str] = None,
                snap_every: Optional[int] = None,
                verbose: bool = True) -> PorousResult:
    """Piston-driven displacement of gas through a regular array of cylinders.

    The array is ``ncol`` columns of ``nrow`` cylinders of radius ``radius``,
    staggered by ``dy / 2`` on alternate columns.  Water enters from a plate at
    ``x <= 2`` moving at ``v_piston``; the far end is closed, so the gas is
    compressed as well as displaced.

    Note on bookkeeping: the solid cells are initialised to ``phi = +1``.  If they
    are left at the gas value they are counted as gas, compressed with it, and the
    gas inventory appears to leak by ~1e-4.  The phase value inside any mask must
    therefore be fixed before any inventory is formed.
    """
    yy = torch.arange(ny).reshape(-1, 1).to(torch.float64)
    xx = torch.arange(nx).reshape(1, -1).to(torch.float64)

    solid = torch.zeros((ny, nx), dtype=torch.bool)
    for k in range(ncol):
        cx = x0 + dx * k
        off = 0.0 if k % 2 == 0 else 0.5 * dy
        for j in range(nrow):
            cy = y0 + dy * j + off
            solid |= ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2
    fluid = ~solid

    case = CaseConfig(nx=nx, ny=ny,
                      fluid=FluidConfig(rho_l=1.0, rho_g=rho_g, nu_l=nu, nu_g=nu,
                                        sigma=sigma, eta=eta, mobility=0.0),
                      body=BodyConfig(radius=0.0, depth=2.0 * ny, y_start=1e6,
                                      lid_x=(2.0, v_piston)),
                      gas=GasEOSConfig(enabled=True, couple=True, dirichlet=False,
                                       relax=0.3, transport="density"),
                      numerics=NumericsConfig(dt=dt, gravity=0.0, solid_bc=1,
                                              no_prepcorr=True, phi_fix=True,
                                              phi_fix_mode="normal",
                                              adv_order=adv_order,
                                              force_mode=force_mode))
    s = ModelH2D(case)

    def _refresh() -> None:
        plate = s.X <= s.lidx0
        s.chi = (solid | plate).to(s.dtype)
        s.solid = s.chi > 0.5

    s.refresh_body = _refresh
    s.refresh_body()

    # tanh profile, not a step: a hard step through a curved region diverges
    phi_f = torch.tanh((12.0 - s.X) * 2.0 / eta)
    s.phi = torch.where(solid, torch.ones_like(s.phi), phi_f)
    s.phi0 = float(s.liquid_volume())
    s.enable_gas_eos(cg2=cg2)
    s.p = torch.full_like(s.p, s.pg0)
    s.uy = torch.zeros_like(s.uy)

    fluidf = fluid.to(torch.float64)

    def fgas() -> torch.Tensor:
        return torch.clamp((1.0 - s.phi) * 0.5, 0.0, 1.0) * fluidf

    def pmean(fg: torch.Tensor) -> float:
        m = fluid & (fg > 0.5)
        return float(s.pg[m].mean()) if bool(m.any()) else float("nan")

    fg = fgas()
    v0 = float(fg.sum())
    mg0 = float(s.mg[fluid].sum())
    porosity = float(fluidf.mean())

    xs = s.X
    up = fluid & (xs < x0 + 2.0 * dx)
    mid = fluid & (xs >= x0 + 2.0 * dx) & (xs < x0 + 5.0 * dx)
    down = fluid & (xs >= x0 + 5.0 * dx)

    hist: List[dict] = []

    def measure() -> dict:
        fg2 = fgas()
        vg = float(fg2.sum())
        pm = pmean(fg2)
        d = dict(t=round(s.t * s.dt, 3), x_piston=round(s.lidx0, 3),
                 v_gas=round(vg, 3), p_gas=round(pm, 6),
                 gas_mass=round(float(s.mg[fluid].sum()), 6),
                 pv_ratio=round(pm * vg / (float(s.pg0) * v0), 6))
        return d

    hist.append(measure())
    if snap_dir:
        os.makedirs(snap_dir, exist_ok=True)
        np.save(os.path.join(snap_dir, "phi_%05d.npy" % 0),
                s.phi.detach().cpu().numpy())
    for k in range(1, steps + 1):
        s.step()
        if k % every == 0:
            d = measure()
            hist.append(d)
            if verbose:
                print("t=%6.2f xp=%5.2f Vg=%7.2f p=%.5f pV=%.5f mg=%.9f" %
                      (d["t"], d["x_piston"], d["v_gas"], d["p_gas"],
                       d["pv_ratio"], d["gas_mass"]), flush=True)
        if snap_dir and snap_every and (k % snap_every == 0):
            np.save(os.path.join(snap_dir, "phi_%05d.npy" % k),
                    s.phi.detach().cpu().numpy())

    fg = fgas()
    v1 = float(fg.sum())
    tot = max(v1, 1e-30)
    bins = [round(float(fg[up].sum()) / tot, 4),
            round(float(fg[mid].sum()) / tot, 4),
            round(float(fg[down].sum()) / tot, 4)]
    return PorousResult(nx=nx, ny=ny, porosity=round(porosity, 4),
                        v0=round(v0, 3), v1=round(v1, 3),
                        displaced_frac=round(1.0 - v1 / v0, 4),
                        gas_mass=round(float(s.mg[fluid].sum()), 6),
                        gas_mass_drift=round(float(s.mg[fluid].sum()) - mg0, 9),
                        bins=bins, p_mean=round(pmean(fg), 6),
                        points=hist)
