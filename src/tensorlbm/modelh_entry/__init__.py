"""Two-phase Model H (Cahn-Hilliard + Navier-Stokes) solver with a real gas EOS.

This package holds the air-pocket / water-entry solver that was developed
against the ``phase-field-entry`` benchmark suite.  It is deliberately *not* an
LBM module: the free surface and the gas pressure are the hard part, and a MAC
projection gives ``div u = 0`` exactly, which no lattice-Boltzmann variant in
this repository achieved at the density ratios needed here.

Public surface
--------------
``CaseConfig`` / ``FluidConfig`` / ``BodyConfig`` / ``GasEOSConfig`` / ``NumericsConfig``
    Immutable run description; invalid combinations raise at construction.
``ModelH2D``
    Stateful solver, one instance per run.
``laplace_case``, ``hydrostatic_case``, ``piston_case``, ``closure_case``
    Reference cases returning frozen result objects.
"""

from .benchmarks import (ClosureResult, HydrostaticResult, LaplaceResult, PistonPoint,
                         PistonResult, closure_case, dump, hydrostatic_case,
                         hydrostatic_pressure, laplace_case, piston_case,
                         poiseuille_case)
from .config import (BodyConfig, CaseConfig, FluidConfig, GasEOSConfig, NumericsConfig)
from .solver import ModelH2D

__all__ = [
    "BodyConfig",
    "CaseConfig",
    "ClosureResult",
    "FluidConfig",
    "GasEOSConfig",
    "HydrostaticResult",
    "LaplaceResult",
    "ModelH2D",
    "NumericsConfig",
    "PistonPoint",
    "PistonResult",
    "closure_case",
    "dump",
    "hydrostatic_case",
    "hydrostatic_pressure",
    "laplace_case",
    "poiseuille_case",
    "piston_case",
]
