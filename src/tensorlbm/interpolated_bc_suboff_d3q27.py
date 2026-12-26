"""Bouzidi interpolated BC q-field computation for the SUBOFF hull (D3Q27).

D3Q27 counterpart of :func:`tensorlbm.interpolated_bc_suboff.compute_q_suboff`:
computes the fractional wall-distance *q* for every D3Q27 lattice link
crossing the SUBOFF bare-hull surface via bisection ray-marching against the
analytical axisymmetric profile.

The geometry predicates are shared with the D3Q19 module (the SUBOFF radius
profile and the inside-hull test are lattice-independent); only the velocity
set, the number of channels and the output shapes differ (27 instead of 19).

Reference
---------
Bouzidi, M., Firdaouss, M., & Lallemand, P. (2001).
"Momentum transfer of a Boltzmann-lattice fluid with boundaries."
*Physics of Fluids*, 13(11), 3452–3459.

Groves, N.C., Huang, T.T., Chang, M.S. (1989).
"Geometric Characteristics of DARPA SUBOFF Models", DTRC/SHD-1298-01.
"""

from __future__ import annotations

import torch

from .d3q27 import C as C27
from .interpolated_bc_suboff import _compute_q_suboff_lattice
from .suboff_cad import SuboffConfig

__all__ = ["compute_q_suboff_27"]


def compute_q_suboff_27(
    nx: int,
    ny: int,
    nz: int,
    cx: float,
    cy: float,
    cz: float,
    hull_length: float,
    hull_type: str = "bare_hull",
    config: SuboffConfig | None = None,
    device: torch.device | str = "cpu",
    n_bisect: int = 10,
    solid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the BFL fractional-distance field *q* for a SUBOFF hull (D3Q27).

    Identical algorithm to :func:`compute_q_suboff` (D3Q19) — for every fluid
    node adjacent to the SUBOFF surface, bisection ray-marches along each of
    the 27 D3Q27 lattice links against the analytical axisymmetric radius
    profile to find the fractional distance *q ∈ (0, 1]* to the hull surface.
    The 8 corner links (|c| = √3) of D3Q27 are included.

    Parameters
    ----------
    nx, ny, nz : int
        Grid dimensions (x = axial/flow, y = transverse, z = vertical).
    cx, cy, cz : float
        Hull axis midpoint (cells).  Same convention as
        :func:`~tensorlbm.suboff_cad.build_suboff_mask`.
    hull_length : float
        Total hull length (lattice units).
    hull_type : str
        SUBOFF variant: ``\"bare_hull\"``, ``\"with_sail\"``, or ``\"full\"``.
    config : SuboffConfig, optional
        Parametric geometry; uses :class:`SuboffConfig` defaults when *None*.
    device : torch.device or str
        PyTorch device.
    n_bisect : int
        Number of bisection iterations (10 → ~1/1024 lu precision).
    solid_mask : torch.Tensor, optional
        Existing boolean SUBOFF mask with shape ``(nz, ny, nx)``.  Reusing the
        solver's CAD mask avoids a second full-domain geometry construction.

    Returns
    -------
    fluid_boundary_mask : torch.Tensor of bool, shape (27, nz, ny, nx)
        True where fluid node (k,j,i) has the hull boundary in direction d.
    q_field : torch.Tensor of float32, shape (27, nz, ny, nx)
        Fractional distance q for each (direction, fluid node) pair.
        Non-boundary entries are 0.5.
    """
    return _compute_q_suboff_lattice(
        nx,
        ny,
        nz,
        cx,
        cy,
        cz,
        hull_length,
        hull_type,
        config,
        device,
        n_bisect,
        solid_mask,
        velocities=C27,
    )
