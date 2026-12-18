"""Immutable configuration objects for the two-phase Model H entry solver.

Model H (Hohenberg-Halperin) couples a Cahn-Hilliard order parameter ``phi`` to
an incompressible Navier-Stokes flow.  This package solves it on a *staggered*
(MAC) grid with a projection step, and treats the gas phase as a real,
locally-compressible medium: the gas pressure is an equation of state evaluated
**cell by cell** from the local gas density ``p_g = c_g^2 rho_g``.  No diagnostic
based on a total gas volume or a total gas mass exists anywhere in the solver.

Why these knobs exist (each one is a measured, not a stylistic, decision)
-------------------------------------------------------------------------
``solid_bc``
    ``0``: Brinkman penalty only.  ``1``: additionally pin the face velocity of
    faces touching a solid to the solid-side wall velocity and drop those faces
    from the pressure coupling.  Without it a moving piston never enters ``u*``
    and the liquid column stalls at exactly ``U/2``.
``no_prepcorr``
    Legal **only** at zero gravity.  Skipping the removal of the old pressure
    gradient is equivalent to resetting the pressure reference each step, so a
    hydrostatic head has to be rebuilt every step and blows up.  The solver
    asserts this.
``gas_relax``
    Quasi-static acoustic relaxation of the gas density *inside each connected
    gas parcel*.  A global relaxation would clamp a closed pocket to the open
    atmosphere value, which is the same "reference-volume" error in disguise.
``phi_fix`` / ``phi_fix_mode``
    Conservative liquid-volume bookkeeping.  ``"normal"`` shifts the interface
    along its normal (``dphi = c |grad phi|``); the legacy ``"band"`` adds
    ``w = 1 - phi^2`` in place, which thickens the band instead of moving it.

Supported use
-------------
Two-dimensional, unit lattice spacing, explicit time stepping, density ratio up
to about 2:1 (higher ratios overflow the explicit scheme), Mach number kept low
by the projection.  Not a general compressible flow solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple


# Discrete interface-energy calibration.
#
# ``gamma = 8 beta delta / 3`` is the *continuum* surface tension.  On a finite
# lattice the same profile measured as
#     E = sum[ beta (phi^2-1)^2 + kappa/2 |grad phi|^2 ]
# with a centre-difference gradient returns slightly less than sigma*A.  The
# measured deficit is
#     d(eta) = 1 - E_discrete / (sigma A) = {0.0305, 0.0142, 0.0081}
# for eta = {2, 3, 4}, i.e. d ~ 0.128 / eta^2 (second-order scheme).
# Scaling both beta and kappa by the same factor keeps
# delta = sqrt(kappa/(2 beta)) = eta exactly, because gamma ~ sqrt(beta kappa)
# so gamma -> cal * gamma.  With this factor the discrete interface energy
# equals the requested ``sigma`` and the discrete Laplace jump lands within
# 1% for R/eta >= 6 (results/3D_ALGO_AUDIT.txt AA).
def _discrete_sigma_cal(eta: float) -> float:
    d = min(0.128 / (eta * eta), 0.05)
    return 1.0 / (1.0 - d)


@dataclass(frozen=True)
class FluidConfig:
    """Bulk fluid properties.  ``nu_*`` are **kinematic** viscosities."""

    rho_l: float = 1.0
    rho_g: float = 0.1
    nu_l: float = 0.1
    nu_g: float = 0.002
    sigma: float = 0.01
    eta: float = 3.0
    mobility: float = 0.02

    @property
    def beta(self) -> float:
        """Double-well coefficient; ``beta`` and ``kappa`` together fix the profile.

        with ``phi = tanh(s/eta)`` and
        ``F = beta (phi^2 - 1)^2 + kappa |grad phi|^2 / 2`` the equilibrium
        profile width is ``delta = sqrt(kappa / (2 beta))`` and the surface energy
        is ``gamma = int F ds``.  Integrating the tanh profile numerically gives

        ==================  ==================  =========
        beta                kappa               gamma/sigma
        ==================  ==================  =========
        3 sigma/(4 eta)     3 sigma eta/2       2.00   <- old pair
        3 sigma/(4 eta)     3 sigma eta/4       1.50
        3 sigma/(8 eta)     3 sigma eta/2       1.50
        3 sigma/(8 eta)     3 sigma eta/4       1.00   <- correct
        ==================  ==================  =========

        The old pair therefore carried **twice** the surface tension it claimed.
        The CSF force uses ``sigma`` and the geometric curvature directly and is
        blind to this; only the chemical-potential form ``mu grad(phi)``, which is
        built from ``beta`` and ``kappa``, exposes it (Laplace jump 1.94x).
        """
        return _discrete_sigma_cal(self.eta) * 3.0 * self.sigma / (8.0 * self.eta)

    @property
    def kappa(self) -> float:
        """Gradient coefficient; see :attr:`beta` for the normalisation table.

        Kept in the ratio ``kappa / beta = 2 eta^2`` so that the equilibrium
        width stays ``delta = sqrt(kappa / (2 beta)) = eta``.
        """
        return _discrete_sigma_cal(self.eta) * 3.0 * self.sigma * self.eta / 4.0

    @property
    def mu_l(self) -> float:
        return self.rho_l * self.nu_l

    @property
    def mu_g(self) -> float:
        return self.rho_g * self.nu_g


@dataclass(frozen=True)
class BodyConfig:
    """Immersed body / piston geometry.  ``radius <= 0`` means no body."""

    radius: float = 10.0
    depth: float = 70.0
    y_start: float = 1e6
    rho_solid: float = 3.0
    pen: float = 1.0
    sharp: bool = False
    lid: Optional[Tuple[float, float]] = None  # (y0, vy): plate at Y >= y0
    lid_x: Optional[Tuple[float, float]] = None  # (x0, vx): plate at X <= x0, moves +x

    @property
    def area(self) -> float:
        return 3.141592653589793 * self.radius ** 2


@dataclass(frozen=True)
class GasEOSConfig:
    """Gas equation of state and how it is coupled to the projection."""

    enabled: bool = False
    rho_ref: Optional[float] = None   # defaults to FluidConfig.rho_g
    cg2: Optional[float] = None       # defaults to rho_ref / 3
    couple: bool = False              # add beta_eos * dp to the Poisson operator
    dirichlet: bool = False           # ghost-fluid: p = p_g on the gas side
    relax: float = 0.0                # per-parcel quasi-static relaxation rate
    transport: str = "density"        # "density": transport rho itself; "mass": legacy mg then rho=mg/fg
    refresh_in_phi: bool = True       # advect gas inside advance_phi


@dataclass(frozen=True)
class NumericsConfig:
    dt: float = 0.05
    gravity: float = 1e-4
    clip_u: float = 2.0
    solid_bc: int = 0
    no_prepcorr: bool = False
    phi_fix: bool = True
    phi_fix_mode: str = "normal"      # {"normal", "band"}
    force_mode: str = "csf"           # {"csf", "kort"}
    adv_order: int = 5
    periodic_x: bool = False          # periodic in x (channel flows); y stays walled
    body_force_x: float = 0.0         # uniform acceleration in +x
    flux_target: Optional[float] = None  # pin the mean x-velocity (periodic channel drive)
                # 5 = WENO5 face reconstruction, 1 = old upwind
    fsmooth: bool = False
    ksmooth: int = 0
    mask_div: bool = True
    pen_before: bool = False
    csf_sign: float = 1.0
    compress: float = 0.0             # interface-compression (anti-diffusion) strength
    compress_smooth: float = 0.25     # band smoothing weight that damps the sawtooth mode
    kappa_band: float = 0.0           # zero the curvature where |grad phi| is below this
    pressure_iters: int = 8
    dirichlet_iters: int = 600
    dirichlet_tol: float = 1e-10


@dataclass(frozen=True)
class CaseConfig:
    """Complete description of one run."""

    nx: int = 90
    ny: int = 140
    fluid: FluidConfig = field(default_factory=FluidConfig)
    body: BodyConfig = field(default_factory=BodyConfig)
    gas: GasEOSConfig = field(default_factory=GasEOSConfig)
    numerics: NumericsConfig = field(default_factory=NumericsConfig)
    dtype: str = "float64"
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.numerics.no_prepcorr and abs(self.numerics.gravity) > 1e-14:
            raise ValueError(
                "no_prepcorr=True is only valid at zero gravity: skipping the "
                "old pressure gradient resets the reference level and the "
                "hydrostatic head grows without bound"
            )
        if self.numerics.phi_fix_mode not in ("normal", "band"):
            raise ValueError(f"unknown phi_fix_mode {self.numerics.phi_fix_mode!r}")
        if self.numerics.force_mode not in ("csf", "kort"):
            raise ValueError(f"unknown force_mode {self.numerics.force_mode!r}")

    @property
    def rho_g0(self) -> float:
        ref = self.gas.rho_ref
        return float(self.fluid.rho_g if ref is None else ref)

    @property
    def cg2(self) -> float:
        return float(self.rho_g0 / 3.0 if self.gas.cg2 is None else self.gas.cg2)

    @property
    def pg0(self) -> float:
        return self.cg2 * self.rho_g0

    def dimensionless(self, speed: float) -> dict:
        """Re, Fr, We, Bo for a body of diameter ``2*radius`` moving at ``speed``."""
        d = 2.0 * self.body.radius
        g = self.numerics.gravity
        fr = speed ** 2 / (g * d) if g > 0 else float("inf")
        we = speed ** 2 * d / self.fluid.sigma if self.fluid.sigma > 0 else float("inf")
        re = speed * d / self.fluid.nu_l if self.fluid.nu_l > 0 else float("inf")
        bo = we / fr if fr not in (0.0, float("inf")) else float("inf")
        return {"Re": re, "Fr": fr, "We": we, "Bo": bo}
