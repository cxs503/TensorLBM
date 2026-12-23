"""Compressible LBM module for high-Mach-number flow verification.

Provides:
- Rankine-Hugoniot exact shock relations
- Godunov solver for 1D shock verification
- D2Q16 lattice for compressible flow initialization
- Sod shock tube verification (1D)
- Prandtl-Meyer expansion fan verification (2D)
- Sphere transonic flow verification (3D)
- NACA0012 airfoil simulation (subsonic/transonic)
- Sonic boom N-wave simulation (supersonic wedge)
- Verification utilities
- Case configurations
"""

from .cases import (
    NORMAL_SHOCK_SCAN,
    DoubleMachReflectionConfig,
    ForwardStepConfig,
    NormalShockConfig,
)
from .expansion_fan import (
    ExpansionFanConfig,
    ExpansionFanResult,
    analytical_expansion_field,
    compute_expansion_fan_errors,
    prandtl_meyer_expansion,
    run_expansion_fan,
    run_expansion_fan_verification,
)
from .naca0012 import (
    GridConvergenceResult,
    ackeret_pressure_coefficient,
    ackeret_sonic_boom_dp,
    grid_convergence_study,
    naca0012_coordinates,
    naca0012_thickness,
    simulate_naca0012,
    thin_airfoil_theory_C_L,
    thin_airfoil_theory_slope,
)
from .shock_tube import (
    SodExactSolution,
    SodShockTubeConfig,
    compute_sod_errors,
    exact_sod_solution,
    run_sod_shock_tube,
    run_sod_verification,
)
from .solver import (
    D2Q16Lattice,
    GodunovSolver1D,
    NormalShockResult,
    normal_shock_relations,
    oblique_shock_relations,
)
from .sonic_boom import (
    SonicBoomResult,
    create_wedge_mask,
    oblique_shock_angle,
    oblique_shock_pressure_ratio,
    simulate_sonic_boom,
)
from .sphere_transonic import (
    SphereTransonicConfig,
    SphereTransonicResult,
    ackeret_drag,
    compute_sphere_errors,
    experimental_shock_standoff,
    experimental_sphere_drag,
    newton_theory_drag,
    normal_shock_drag,
    run_sphere_family_verification,
    run_sphere_transonic,
    run_sphere_verification,
)
from .verification import (
    compute_shock_profile_error,
    extract_shock_position,
)

__all__ = [
    # Solver
    "normal_shock_relations",
    "oblique_shock_relations",
    "GodunovSolver1D",
    "D2Q16Lattice",
    "NormalShockResult",
    # Cases
    "NormalShockConfig",
    "DoubleMachReflectionConfig",
    "ForwardStepConfig",
    "NORMAL_SHOCK_SCAN",
    # Verification
    "compute_shock_profile_error",
    "extract_shock_position",
    # Sod shock tube
    "SodShockTubeConfig",
    "SodExactSolution",
    "exact_sod_solution",
    "run_sod_shock_tube",
    "compute_sod_errors",
    "run_sod_verification",
    # Expansion fan
    "ExpansionFanConfig",
    "ExpansionFanResult",
    "prandtl_meyer_expansion",
    "analytical_expansion_field",
    "run_expansion_fan",
    "compute_expansion_fan_errors",
    "run_expansion_fan_verification",
    # Sphere transonic
    "SphereTransonicConfig",
    "SphereTransonicResult",
    "normal_shock_drag",
    "ackeret_drag",
    "newton_theory_drag",
    "experimental_sphere_drag",
    "experimental_shock_standoff",
    "run_sphere_transonic",
    "compute_sphere_errors",
    "run_sphere_verification",
    "run_sphere_family_verification",
    # NACA0012
    "naca0012_thickness",
    "naca0012_coordinates",
    "simulate_naca0012",
    "thin_airfoil_theory_C_L",
    "thin_airfoil_theory_slope",
    "ackeret_pressure_coefficient",
    "ackeret_sonic_boom_dp",
    "grid_convergence_study",
    "GridConvergenceResult",
    # Sonic boom
    "create_wedge_mask",
    "simulate_sonic_boom",
    "SonicBoomResult",
    "oblique_shock_angle",
    "oblique_shock_pressure_ratio",
]
