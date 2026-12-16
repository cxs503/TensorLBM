"""Configuration objects for the three-dimensional Model H solver.

The bulk-fluid, gas and numerics blocks are shared with the 2-D solver
(:mod:`tensorlbm.modelh_entry.config`); only the grid and the body geometry need
a 3-D analogue, because the body is a sphere and the piston is a plate in ``z``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from .config import FluidConfig, GasEOSConfig, NumericsConfig


@dataclass(frozen=True)
class BodyConfig3D:
    """Immersed sphere / plate.  ``radius <= 0`` means no body.

    ``depth`` is the initial free-surface height, ``z_start`` the sphere centre
    (ignored when ``radius <= 0``).
    """

    radius: float = 8.0
    depth: float = 40.0
    z_start: float = 1e6
    rho_solid: float = 3.0
    pen: float = 1.0
    sharp: bool = False
    lid: Optional[Tuple[float, float]] = None  # (z0, vz): plate at Z >= z0

    @property
    def volume(self) -> float:
        return 4.0 / 3.0 * 3.141592653589793 * self.radius ** 3


@dataclass(frozen=True)
class CaseConfig3D:
    """Complete description of one 3-D run."""

    nx: int = 32
    ny: int = 32
    nz: int = 48
    fluid: FluidConfig = field(default_factory=FluidConfig)
    body: BodyConfig3D = field(default_factory=BodyConfig3D)
    gas: GasEOSConfig = field(default_factory=GasEOSConfig)
    numerics: NumericsConfig = field(default_factory=NumericsConfig)
    dtype: str = "float64"
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.numerics.no_prepcorr and abs(self.numerics.gravity) > 1e-14:
            raise ValueError(
                "no_prepcorr=True is only valid at zero gravity (see NumericsConfig)")
        if self.numerics.phi_fix_mode not in ("normal", "band"):
            raise ValueError(f"unknown phi_fix_mode {self.numerics.phi_fix_mode!r}")
        if self.numerics.force_mode not in ("csf", "kort"):
            raise ValueError(f"unknown force_mode {self.numerics.force_mode!r}")

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.nz, self.ny, self.nx)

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
        d = 2.0 * self.body.radius
        g = self.numerics.gravity
        fr = speed ** 2 / (g * d) if g > 0 else float("inf")
        we = speed ** 2 * d / self.fluid.sigma if self.fluid.sigma > 0 else float("inf")
        re = speed * d / self.fluid.nu_l if self.fluid.nu_l > 0 else float("inf")
        bo = we / fr if fr not in (0.0, float("inf")) else float("inf")
        return {"Re": re, "Fr": fr, "We": we, "Bo": bo}
