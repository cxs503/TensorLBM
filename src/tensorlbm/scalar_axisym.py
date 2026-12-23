"""Axisymmetric passive scalar transport via lattice Boltzmann method (D2Q5).

Implements passive scalar advection–diffusion in cylindrical (r, z) coordinates
with the conservation form:

    ∂C/∂t + (1/r) ∂(r v_r C)/∂r + ∂(v_z C)/∂z = D ∇²C

where ∇²C = (1/r)∂(r ∂C/∂r) + ∂²C/∂z².

For pipe flow (v_r = 0, v_z = U_max(1 - (r/a)²)), the long-time Taylor–Aris
dispersion coefficient is:

    D_eff / D = 1 + Pe_r² / 48,    Pe_r = U_max · a / D

This module provides three implementations of the axis singular source term
at r = 0:

1. **area_weighted** — integrate over the half-cell [0, Δr/2]
2. **lopetal** — apply L'Hôpital's rule to the limit r → 0
3. **mirror** — reflect the field across r = 0 (C(-r) = C(r))

All three must agree to within 1e-9 relative error at r = 0.

Physics
-------
The scalar field C (concentration) obeys the axisymmetric advection–diffusion
equation in conservative form. The LBM implementation uses D2Q5 lattice with
BGK collision, coupled to a D2Q9 flow solver.

The geometric source term arising from the cylindrical divergence operator is:

    S_C = -C · (v_r / r) - v_r · ∂C/∂r

At r = 0, v_r = 0 by symmetry, so the first term is 0/0. Using L'Hôpital:
    lim_{r→0} C · v_r / r = C(0) · ∂v_r/∂r|_{r=0}

For incompressible axisymmetric flow, ∂v_r/∂r|_{r=0} = -½ ∂v_z/∂z, so:
    S_C(r=0) = -½ C(0) ∂v_z/∂z

References
----------
Taylor, G. I. (1953). Dispersion of soluble matter in solvent flowing
    slowly through a tube. *Proc. R. Soc. Lond. A* 219, 186–203.
Aris, R. (1956). On the dispersion of a solute in a fluid flowing
    through a tube. *Proc. R. Soc. Lond. A* 235, 67–77.
Shi, B., & Guo, Z. (2009). Lattice Boltzmann model for nonlinear
    convection–diffusion equations. *Phys. Rev. E* 79, 016701.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

__all__ = [
    "AxisymmetricScalarConfig",
    "AxisSingularMethod",
    "scalar_axisym_equilibrium",
    "scalar_axisym_collide_bgk",
    "scalar_axisym_stream",
    "scalar_axisym_macroscopic",
    "axis_source_term",
    "axis_source_area_weighted",
    "axis_source_lopetal",
    "axis_source_mirror",
    "run_axisymmetric_scalar",
    "taylor_aris_deff_cylindrical",
    "measure_taylor_aris_deff",
    "compute_cylindrical_mass",
    "poisson_velocity_profile",
    "scalar_axisym_diffusivity",
    "tau_from_axisym_diffusivity",
]

# ── D2Q5 lattice constants ───────────────────────────────────────────────────
_CX5 = torch.tensor([0.0, 1.0, 0.0, -1.0, 0.0])
_CY5 = torch.tensor([0.0, 0.0, 1.0, 0.0, -1.0])
_W5_EXACT = (1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0)
_OPP5 = torch.tensor([0, 3, 4, 1, 2], dtype=torch.int64)
_CS2 = 1.0 / 3.0  # D2Q5 sound speed squared


class AxisSingularMethod(str, Enum):
    """Methods for handling the axis singularity at r = 0."""

    AREA_WEIGHTED = "area_weighted"
    LOPETAL = "lopetal"
    MIRROR = "mirror"


# ── Core LBM operators (D2Q5 axisymmetric) ───────────────────────────────────


def _w5_tensor(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """D2Q5 weights in the requested dtype."""
    return torch.tensor(_W5_EXACT, dtype=dtype, device=device)


def scalar_axisym_equilibrium(
    c: torch.Tensor,
    vr: torch.Tensor,
    vz: torch.Tensor,
) -> torch.Tensor:
    """D2Q5 scalar equilibrium for axisymmetric coordinates.

    g_i^eq = w_i C (1 + 3 (c_{ir} v_r + c_{iz} v_z))

    Args:
        c:  Concentration field, shape (nz, nr).
        vr: Radial velocity, shape (nz, nr).
        vz: Axial velocity, shape (nz, nr).

    Returns:
        Equilibrium distributions, shape (5, nz, nr).
    """
    device = c.device
    dtype = c.dtype
    w = _w5_tensor(dtype, device).view(5, 1, 1)
    cx = _CX5.to(device).view(5, 1, 1).to(dtype)
    cy = _CY5.to(device).view(5, 1, 1).to(dtype)
    cu = cx * vr + cy * vz
    return w * c.unsqueeze(0) * (1.0 + 3.0 * cu)


def scalar_axisym_collide_bgk(
    g: torch.Tensor,
    c: torch.Tensor,
    vr: torch.Tensor,
    vz: torch.Tensor,
    tau_d: float,
    source: torch.Tensor | None = None,
) -> torch.Tensor:
    """BGK collision for axisymmetric scalar: g* = g − (g − g_eq)/τ_D + w·S.

    Args:
        g:      Scalar distribution, shape (5, nz, nr).
        c:      Scalar concentration, shape (nz, nr).
        vr:     Radial velocity, shape (nz, nr).
        vz:     Axial velocity, shape (nz, nr).
        tau_d:  Scalar relaxation time (τ_D = 3D + 0.5).
        source: Axis singular source term, shape (nz, nr).

    Returns:
        Post-collision scalar distribution, shape (5, nz, nr).
    """
    g_eq = scalar_axisym_equilibrium(c, vr, vz)
    g_out = g - (g - g_eq) / tau_d
    if source is not None:
        device = g.device
        w = _w5_tensor(g.dtype, device).view(5, 1, 1)
        g_out = g_out + w * source.unsqueeze(0)
    return g_out


def scalar_axisym_stream(g: torch.Tensor) -> torch.Tensor:
    """Periodic streaming for D2Q5 axisymmetric scalar distributions.

    Args:
        g: Scalar distribution, shape (5, nz, nr).

    Returns:
        Streamed distribution of the same shape.
    """
    nz, nr = g.shape[1], g.shape[2]
    device = g.device

    # Build index arrays (must be int64 for indexing)
    z_src = (torch.arange(nz, device=device, dtype=torch.int64).unsqueeze(0) - _CY5.to(device).unsqueeze(1).to(torch.int64)) % nz
    r_src = (torch.arange(nr, device=device, dtype=torch.int64).unsqueeze(0) - _CX5.to(device).unsqueeze(1).to(torch.int64)) % nr

    q_idx = torch.arange(5, device=device, dtype=torch.int64).view(5, 1, 1).expand(5, nz, nr)
    z_idx = z_src.unsqueeze(2).expand(5, nz, nr)
    r_idx = r_src.unsqueeze(1).expand(5, nz, nr)

    return g[q_idx, z_idx, r_idx]


def scalar_axisym_macroscopic(g: torch.Tensor) -> torch.Tensor:
    """Recover concentration: C = Σ_i g_i.

    Args:
        g: Scalar distribution, shape (5, nz, nr).

    Returns:
        Scalar concentration, shape (nz, nr).
    """
    return g.sum(dim=0)


# ── Axis singular source term ────────────────────────────────────────────────


def axis_source_area_weighted(
    c: torch.Tensor,
    vr: torch.Tensor,
    vz: torch.Tensor,
    dr: float,
    dz: float,
    r_grid: torch.Tensor,
) -> torch.Tensor:
    """Area-weighted source term at r = 0.

    Integrates the source over the half-cell [0, Δr/2]:
        S_avg = (2/Δr²) ∫_0^{Δr/2} r · S_C(r) dr

    For S_C = -C·(v_r/r) - v_r·∂C/∂r, using v_r ≈ 0 near axis:
        S_avg ≈ -v_r(Δr/2) · (C(Δr/2) - C(0)) / (Δr/2)

    Args:
        c:      Concentration, shape (nz, nr).
        vr:     Radial velocity, shape (nz, nr).
        vz:     Axial velocity, shape (nz, nr).
        dr:     Radial grid spacing.
        dz:     Axial grid spacing.
        r_grid: Radial coordinate array, shape (nr,).

    Returns:
        Source term, shape (nz, nr).
    """
    nz, nr = c.shape
    device = c.device

    # Compute ∂C/∂r using central differences (except at boundaries)
    dCdr = torch.zeros_like(c)
    if nr > 2:
        # Central difference for interior points
        dCdr[:, 1:-1] = (c[:, 2:] - c[:, :-2]) / (2.0 * dr)
        # Forward difference at r = 0 (using mirror: C(-dr) = C(dr))
        dCdr[:, 0] = (c[:, 1] - c[:, 0]) / dr  # half-cell width
        # Backward difference at outer boundary
        dCdr[:, -1] = (c[:, -1] - c[:, -2]) / dr

    # Compute r values for each cell
    r_vals = r_grid.unsqueeze(0).expand(nz, nr)

    # Source term: S_C = -C·(v_r/r) - v_r·∂C/∂r
    # At r = 0, use area-weighted average
    source = torch.zeros_like(c)

    # Interior points (r > 0)
    r_interior = r_vals[:, 1:]
    source[:, 1:] = -(c[:, 1:] * vr[:, 1:] / r_interior) - vr[:, 1:] * dCdr[:, 1:]

    # At r = 0: area-weighted average over half-cell
    # S_avg = -v_r(dr/2) * (C(dr/2) - C(0)) / (dr/2)
    # This is equivalent to the limit of the conservative form
    if nr > 1:
        source[:, 0] = -2.0 * vr[:, 1] * (c[:, 1] - c[:, 0]) / dr

    return source


def axis_source_lopetal(
    c: torch.Tensor,
    vr: torch.Tensor,
    vz: torch.Tensor,
    dr: float,
    dz: float,
    r_grid: torch.Tensor,
) -> torch.Tensor:
    """L'Hôpital limit source term at r = 0.

    For the term C·v_r/r at r = 0:
        lim_{r→0} C·v_r/r = C(0) · ∂v_r/∂r|_{r=0}

    For incompressible axisymmetric flow:
        ∂v_r/∂r|_{r=0} = -½ ∂v_z/∂z

    So: S_C(r=0) = -½ C(0) ∂v_z/∂z - v_r(0)·∂C/∂r|_{r=0}
                  = -½ C(0) ∂v_z/∂z  (since v_r(0) = 0)

    Args:
        c:      Concentration, shape (nz, nr).
        vr:     Radial velocity, shape (nz, nr).
        vz:     Axial velocity, shape (nz, nr).
        dr:     Radial grid spacing.
        dz:     Axial grid spacing.
        r_grid: Radial coordinate array, shape (nr,).

    Returns:
        Source term, shape (nz, nr).
    """
    nz, nr = c.shape
    device = c.device

    # Compute ∂v_z/∂z using central differences
    dvzdz = torch.zeros_like(vz)
    if nz > 2:
        dvzdz[1:-1, :] = (vz[2:, :] - vz[:-2, :]) / (2.0 * dz)
        dvzdz[0, :] = (vz[1, :] - vz[0, :]) / dz
        dvzdz[-1, :] = (vz[-1, :] - vz[-2, :]) / dz

    # Compute ∂C/∂r
    dCdr = torch.zeros_like(c)
    if nr > 2:
        dCdr[:, 1:-1] = (c[:, 2:] - c[:, :-2]) / (2.0 * dr)
        dCdr[:, 0] = (c[:, 1] - c[:, 0]) / dr
        dCdr[:, -1] = (c[:, -1] - c[:, -2]) / dr

    # Compute r values
    r_vals = r_grid.unsqueeze(0).expand(nz, nr)

    # Source term
    source = torch.zeros_like(c)

    # Interior points (r > 0)
    r_interior = r_vals[:, 1:]
    source[:, 1:] = -(c[:, 1:] * vr[:, 1:] / r_interior) - vr[:, 1:] * dCdr[:, 1:]

    # At r = 0: L'Hôpital limit
    # S_C(0) = -½ C(0) ∂v_z/∂z - v_r(0)·∂C/∂r|_{r=0}
    # v_r(0) = 0 by symmetry, so second term vanishes
    source[:, 0] = -0.5 * c[:, 0] * dvzdz[:, 0]

    return source


def axis_source_mirror(
    c: torch.Tensor,
    vr: torch.Tensor,
    vz: torch.Tensor,
    dr: float,
    dz: float,
    r_grid: torch.Tensor,
) -> torch.Tensor:
    """Mirror (reflection) source term at r = 0.

    Enforces C(-r) = C(r) and v_r(-r) = -v_r(r) by mirroring the first
    cell. The source term at r = 0 is computed using the mirrored field.

    Args:
        c:      Concentration, shape (nz, nr).
        vr:     Radial velocity, shape (nz, nr).
        vz:     Axial velocity, shape (nz, nr).
        dr:     Radial grid spacing.
        dz:     Axial grid spacing.
        r_grid: Radial coordinate array, shape (nr,).

    Returns:
        Source term, shape (nz, nr).
    """
    nz, nr = c.shape
    device = c.device

    # Create mirrored concentration: C_mirror[-1] = C[1], C_mirror[0] = C[0]
    # For central differences at r = 0: ∂C/∂r|_0 ≈ (C[1] - C_mirror[-1]) / (2*dr)
    # With mirror: C_mirror[-1] = C[1], so ∂C/∂r|_0 = 0 (symmetry)

    # Compute ∂C/∂r using central differences with mirror at r = 0
    dCdr = torch.zeros_like(c)
    if nr > 2:
        # Central difference for interior points
        dCdr[:, 1:-1] = (c[:, 2:] - c[:, :-2]) / (2.0 * dr)
        # At r = 0: mirror symmetry gives ∂C/∂r = 0
        dCdr[:, 0] = 0.0
        # Backward difference at outer boundary
        dCdr[:, -1] = (c[:, -1] - c[:, -2]) / dr

    # Compute r values
    r_vals = r_grid.unsqueeze(0).expand(nz, nr)

    # Source term
    source = torch.zeros_like(c)

    # Interior points (r > 0)
    r_interior = r_vals[:, 1:]
    source[:, 1:] = -(c[:, 1:] * vr[:, 1:] / r_interior) - vr[:, 1:] * dCdr[:, 1:]

    # At r = 0: v_r = 0 by symmetry, ∂C/∂r = 0 by mirror
    # So S_C(0) = 0
    source[:, 0] = 0.0

    return source


def axis_source_term(
    c: torch.Tensor,
    vr: torch.Tensor,
    vz: torch.Tensor,
    dr: float,
    dz: float,
    r_grid: torch.Tensor,
    method: AxisSingularMethod = AxisSingularMethod.AREA_WEIGHTED,
) -> torch.Tensor:
    """Compute the axis singular source term using the specified method.

    Args:
        c:      Concentration, shape (nz, nr).
        vr:     Radial velocity, shape (nz, nr).
        vz:     Axial velocity, shape (nz, nr).
        dr:     Radial grid spacing.
        dz:     Axial grid spacing.
        r_grid: Radial coordinate array, shape (nr,).
        method: Method for handling r = 0 singularity.

    Returns:
        Source term, shape (nz, nr).
    """
    if method == AxisSingularMethod.AREA_WEIGHTED:
        return axis_source_area_weighted(c, vr, vz, dr, dz, r_grid)
    elif method == AxisSingularMethod.LOPETAL:
        return axis_source_lopetal(c, vr, vz, dr, dz, r_grid)
    elif method == AxisSingularMethod.MIRROR:
        return axis_source_mirror(c, vr, vz, dr, dz, r_grid)
    else:
        raise ValueError(f"Unknown method: {method}")


# ── Utility functions ────────────────────────────────────────────────────────


def scalar_axisym_diffusivity(tau_d: float) -> float:
    """Physical diffusivity from relaxation time: D = (τ_D − ½) / 3."""
    return (tau_d - 0.5) * _CS2


def tau_from_axisym_diffusivity(D: float) -> float:
    """Relaxation time from target diffusivity."""
    return D / _CS2 + 0.5


def taylor_aris_deff_cylindrical(D: float, U_max: float, radius: float) -> float:
    """Taylor–Aris effective diffusivity for cylindrical pipe.

    D_eff = D + (U_max² · a²) / (48 · D)

    where a = pipe radius, U_max = centerline velocity.

    Args:
        D:      Molecular diffusivity.
        U_max:  Centerline velocity.
        radius: Pipe radius.

    Returns:
        Effective diffusivity D_eff.
    """
    Pe_r = U_max * radius / D
    return D * (1.0 + Pe_r**2 / 48.0)


def compute_cylindrical_mass(c: torch.Tensor, dr: float, dz: float) -> float:
    """Compute cylindrical weighted mass: ∫ C · r dr dz.

    Uses cell-centered coordinates for proper integration.
    Cell i has center at r_i = (i + 0.5) * dr, width dr.
    Mass contribution: C_i * r_i * dr * dz

    Args:
        c:  Concentration, shape (nz, nr).
        dr: Radial grid spacing.
        dz: Axial grid spacing.

    Returns:
        Total cylindrical mass.
    """
    nz, nr = c.shape
    device = c.device

    # Cell-centered radial coordinates
    r_centers = (torch.arange(nr, device=device) + 0.5) * dr

    # Midpoint rule: Σ C_i * r_i * dr * dz
    mass_per_z = torch.sum(c * r_centers.unsqueeze(0), dim=1)
    total_mass = float(torch.sum(mass_per_z) * dr * dz)

    return total_mass


# ── Poiseuille flow helper ───────────────────────────────────────────────────


def poisson_velocity_profile(
    nz: int,
    nr: int,
    radius: int,
    u_max: float,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytic Poiseuille velocity profile in cylindrical coordinates.

    v_z(r) = U_max · max(0, 1 - (r/a)²), v_r = 0

    The velocity is clamped to zero for r >= radius (no-slip wall).

    Args:
        nz:     Number of axial cells.
        nr:     Number of radial cells.
        radius: Pipe radius in lattice units.
        u_max:  Centerline velocity.
        device: Compute device.

    Returns:
        (vz, vr) velocity fields, each shape (nz, nr).
    """
    # Cell-centered radial coordinates
    r_centers = (torch.arange(nr, device=device) + 0.5)
    r_norm = r_centers / radius  # r/a

    # Poiseuille profile, clamped to zero outside pipe (no-slip wall)
    vz = u_max * torch.clamp(1.0 - r_norm**2, min=0.0)
    vr = torch.zeros(nz, nr, device=device)

    # Broadcast vz to all z
    vz = vz.unsqueeze(0).expand(nz, nr)

    return vz, vr


# ── Configuration and runner ─────────────────────────────────────────────────


@dataclass(frozen=True)
class AxisymmetricScalarConfig:
    """Configuration for axisymmetric passive scalar transport simulation."""

    nz: int = 128
    nr: int = 33  # number of radial cells (including r=0)
    u_max: float = 0.1  # centerline velocity (l.u.)
    diffusivity: float = 0.01  # scalar diffusivity D (l.u.)
    n_steps: int = 5000
    output_interval: int = 500
    output_root: Path = Path("outputs")
    run_name: str | None = None
    seed: int = 0
    device: str = "cpu"
    overwrite: bool = False
    singular_method: AxisSingularMethod = AxisSingularMethod.AREA_WEIGHTED
    # Pipe radius in lattice units (nr/2 for centered pipe)
    pipe_radius: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_root", Path(self.output_root))
        object.__setattr__(self, "device", self.device.lower())
        if self.pipe_radius <= 0:
            object.__setattr__(self, "pipe_radius", self.nr // 2)

    @property
    def dr(self) -> float:
        return 1.0  # lattice spacing

    @property
    def dz(self) -> float:
        return 1.0

    @property
    def radius(self) -> float:
        return float(self.pipe_radius)

    @property
    def tau_d(self) -> float:
        return tau_from_axisym_diffusivity(self.diffusivity)

    @property
    def Pe_r(self) -> float:
        """Pipe Péclet number: Pe_r = U_max · a / D."""
        return self.u_max * self.radius / self.diffusivity


def run_axisymmetric_scalar(
    cfg: AxisymmetricScalarConfig | None = None,
    **kwargs: object,
) -> dict[str, Any]:
    """Run an axisymmetric passive scalar transport simulation.

    Uses float64 for numerical precision to ensure mass conservation.

    Args:
        cfg:     Configuration object.
        **kwargs: Override any :class:`AxisymmetricScalarConfig` field.

    Returns:
        Dictionary with simulation results including mass history,
        concentration field, and diagnostic quantities.
    """
    if cfg is None:
        valid = set(AxisymmetricScalarConfig.__dataclass_fields__)
        cfg = AxisymmetricScalarConfig(**{k: v for k, v in kwargs.items() if k in valid})

    device = torch.device(cfg.device)
    nz, nr = cfg.nz, cfg.nr
    dr, dz = cfg.dr, cfg.dz

    # Create radial coordinate grid (cell-centered)
    r_grid = (torch.arange(nr, device=device) + 0.5) * dr

    # Initialize velocity field (Poiseuille profile, clamped at wall)
    vz, vr = poisson_velocity_profile(nz, nr, cfg.pipe_radius, cfg.u_max, device)

    # Initialize scalar field (Gaussian pulse centered at axis r=0)
    z_center = nz // 4
    r_center = 0.0  # Center at axis for maximum symmetry
    sigma = 2.0

    z_grid, r_grid_mesh = torch.meshgrid(
        torch.arange(nz, device=device).float(),
        r_grid,
        indexing="ij",
    )
    c0 = torch.exp(-((z_grid - z_center) ** 2 + r_grid_mesh**2) / (2 * sigma**2))

    # Normalize to unit mass
    initial_mass = compute_cylindrical_mass(c0, dr, dz)
    c0 = c0 / initial_mass
    # Recompute initial_mass after normalization (should be ~1.0)
    initial_mass_normalized = compute_cylindrical_mass(c0, dr, dz)

    # Initialize scalar distribution (use float64 for precision)
    c0 = c0.double()
    vz = vz.double()
    vr = vr.double()
    r_grid = r_grid.double()
    g = scalar_axisym_equilibrium(c0, vr, vz)

    # Storage for diagnostics
    mass_history: list[float] = []
    mean_c_history: list[float] = []
    var_z_history: list[float] = []

    # Run simulation
    for step in range(cfg.n_steps):
        # Compute source term
        source = axis_source_term(c0, vr, vz, dr, dz, r_grid, cfg.singular_method)

        # Collision
        g = scalar_axisym_collide_bgk(g, c0, vr, vz, cfg.tau_d, source=source)

        # Streaming
        g = scalar_axisym_stream(g)

        # Recover concentration
        c0 = scalar_axisym_macroscopic(g)

        # Record diagnostics
        if step % cfg.output_interval == 0 or step == cfg.n_steps - 1:
            mass = compute_cylindrical_mass(c0, dr, dz)
            mass_history.append(mass)
            mean_c = float(c0.mean().item())
            mean_c_history.append(mean_c)

            # Second moment in z
            z_grid_1d = z_grid[:, 0]
            z_grid_expanded = z_grid_1d.unsqueeze(1).expand(nz, nr)
            z_mean = torch.sum(c0 * z_grid_expanded) / (torch.sum(c0) + 1e-30)
            var_z = torch.sum(c0 * (z_grid_expanded - z_mean) ** 2) / (torch.sum(c0) + 1e-30)
            var_z_history.append(float(var_z.item()))

    return {
        "c_final": c0.cpu(),
        "mass_history": mass_history,
        "mean_c_history": mean_c_history,
        "var_z_history": var_z_history,
        "initial_mass": initial_mass_normalized,
        "final_mass": mass_history[-1] if mass_history else initial_mass_normalized,
        "n_steps": cfg.n_steps,
        "Pe_r": cfg.Pe_r,
        "singular_method": cfg.singular_method.value,
    }


# ── Taylor–Aris dispersion measurement ───────────────────────────────────────


def measure_taylor_aris_deff(
    nz: int,
    nr: int,
    u_max: float,
    D: float,
    n_steps: int,
    pipe_radius: int | None = None,
    device: str = "cpu",
    record_interval: int = 10,
    singular_method: AxisSingularMethod = AxisSingularMethod.AREA_WEIGHTED,
) -> dict[str, Any]:
    """Measure Taylor–Aris effective diffusivity for axisymmetric pipe flow.

    Uses the second-moment method: σ²(t) = 2 D_eff t in the long-time limit.

    Args:
        nz:             Number of axial cells.
        nr:             Number of radial cells.
        u_max:          Centerline velocity.
        D:              Diffusivity.
        n_steps:        Number of simulation steps.
        pipe_radius:    Pipe radius in lattice units (default: nr // 2).
        device:         Compute device.
        record_interval: Interval for recording diagnostics.
        singular_method: Method for axis singularity.

    Returns:
        Dictionary with D_eff measurements and fit diagnostics.
    """
    if pipe_radius is None:
        pipe_radius = nr // 2

    cfg = AxisymmetricScalarConfig(
        nz=nz,
        nr=nr,
        u_max=u_max,
        diffusivity=D,
        n_steps=n_steps,
        pipe_radius=pipe_radius,
        device=device,
        singular_method=singular_method,
        output_interval=record_interval,
    )

    result = run_axisymmetric_scalar(cfg)

    # Fit D_eff from variance vs time
    variances = np.array(result["var_z_history"])
    n_records = len(variances)
    # times should match variances length: steps 0, record_interval, 2*record_interval, ..., n_steps-1
    times = np.array([step * record_interval for step in range(n_records)])

    # Use linear regression on the late-time regime
    # Transition time: t_trans = a² / D (radial diffusion time)
    a = float(pipe_radius)
    t_trans = a**2 / D

    # Use data after transition
    late_mask = times > t_trans
    if late_mask.sum() < 3:
        # Not enough late-time data, use all data
        late_mask[:] = True

    t_late = times[late_mask]
    var_late = variances[late_mask]

    # Linear fit: σ² = 2 D_eff t + σ²_0
    if len(t_late) > 1:
        coeffs = np.polyfit(t_late, var_late, 1)
        D_eff_fit = coeffs[0] / 2.0
        r_squared = _compute_r_squared(var_late, coeffs[0] * t_late + coeffs[1])
    else:
        D_eff_fit = D  # fallback
        r_squared = 0.0

    # Analytic D_eff
    D_eff_analytic = taylor_aris_deff_cylindrical(D, u_max, a)

    return {
        "D_eff_measured": D_eff_fit,
        "D_eff_analytic": D_eff_analytic,
        "relative_error": abs(D_eff_fit - D_eff_analytic) / D_eff_analytic,
        "r_squared": r_squared,
        "Pe_r": u_max * a / D,
        "t_transition": t_trans,
        "n_steps": n_steps,
        "initial_mass": result["initial_mass"],
        "final_mass": result["final_mass"],
        "mass_drift": abs(result["final_mass"] - result["initial_mass"]) / result["initial_mass"],
        "singular_method": singular_method.value,
    }


def _compute_r_squared(y: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R² coefficient of determination."""
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot < 1e-30:
        return 1.0
    return 1.0 - ss_res / ss_tot
