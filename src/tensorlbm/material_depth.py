"""Measure penetration of an explicitly source-tagged material mass field.

This is a diagnostic, not a tracer transport solver. A total liquid density
field is not a valid substitute for source-tagged mass.
"""

import math

import torch


def material_penetration(
    tagged_mass: torch.Tensor,
    *,
    surface: float,
    diameter: float,
    quantile: float = 0.99,
    solid: torch.Tensor | None = None,
) -> dict:
    """Row-positive-down 2D depth, weighted by tagged mass below the surface."""
    if (
        tagged_mass.ndim != 2
        or not math.isfinite(surface)
        or not math.isfinite(diameter)
        or diameter <= 0
    ):
        raise ValueError("expected 2D tagged mass and finite geometry")
    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in (0,1]")
    if not bool(torch.isfinite(tagged_mass).all()) or bool((tagged_mass < 0).any()):
        raise ValueError("tagged mass must be finite and nonnegative")
    mass = tagged_mass.to(torch.float64)
    if solid is not None:
        if solid.shape != mass.shape or solid.dtype != torch.bool:
            raise ValueError("invalid solid mask")
        mass = mass.masked_fill(solid, 0)
    rows = torch.arange(mass.shape[0], device=mass.device, dtype=mass.dtype)
    profile = mass.sum(dim=1)
    below = torch.where(rows > surface, profile, 0.0)
    total = float(profile.sum())
    submerged = float(below.sum())
    depth = 0.0
    if submerged > 0:
        cumulative = below.cumsum(0)
        idx = int(torch.searchsorted(cumulative, cumulative[-1] * quantile))
        depth = (idx - surface) / diameter
    return {
        "tagged_mass": total,
        "submerged_mass": submerged,
        "submerged_fraction": submerged / total if total else 0.0,
        "depth_quantile_D": depth,
        "quantile": quantile,
    }
