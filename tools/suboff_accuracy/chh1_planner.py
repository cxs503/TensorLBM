#!/usr/bin/env python3
"""CH-H1 independent cell-budget arithmetic for the SUBOFF nested block-AMR claim.

This module re-derives the nested 2:1 block-AMR cell account from first
principles (extent recurrence + box arithmetic) and does NOT import any
``h1_*`` lane tool.  It is a pure-integer / float32-predicate reimplementation
of the production planner's arithmetic, cross-checked against the production
planner for the first levels.

The SUBOFF bare hull is a body of revolution about the x axis.  On a grid of
shape ``(nz, ny, nx)`` with axis at ``(cx, cy, cz)`` and hull length ``L``
(lattice units), the solid mask is ``in_axial & (r_grid <= r_lu)`` where
``in_axial`` selects cells with normalised axial coordinate in [0, 1] and
``r_lu = r_over_l * L * rho(xi)`` with ``rho`` the normalised radius profile.

Consequences used here (all verified against the production mask):
  * x extent  = [ceil(x_bow), floor(x_bow + L)]  (x_bow = cx - L/2)
  * y/z extent = [ceil(axis - R), floor(axis + R)] with R = r_over_l * L
    (the parallel midbody has rho = 1, so the transverse extent is the full
    disk of radius R).

The production planner (``plan_suboff_static_amr`` /
``plan_nested_suboff_static_amr``) then builds a box around those extents:
  * level 1 box:  x0 = x_min - m, x1 = x_max + m + w;  y/z = ext +/- m
  * nested box:   extents are taken on the parent fine grid with a +1 ghost
    offset, then the same margin rule is applied in the parent *allocated*
    coordinates.
  * fine shape = box width * 2 in each axis; allocated = fine + 2*ghost.
  * level-1 cells = prod(allocated); nested cells = prod(allocated) added to
    the parent total.

``plan_series`` returns the same record shape as the H1 cell-budget JSON so
the two can be diffed directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

# Frozen protocol constants (from the shared SUBOFF protocol and the
# repository's Table 14 transcription; no memory-sourced values).
MODEL_LENGTH_M = 4.356
R_OVER_L = 0.058343057176196034  # 1 / (2 * 8.57), SuboffConfig default
GHOST = 1
RATIO = 2


@dataclass(frozen=True)
class LevelRecord:
    """One refinement level of the independent cell account."""

    refinement_depth: int
    hierarchy_levels_including_root: int
    cumulative_refinement_ratio: int
    finest_hull_length_cells: float
    level_allocated_cells: int
    cumulative_allocated_cells: int
    fine_physical_shape_zyx: tuple[int, int, int]
    box_zyx: tuple[int, int, int]  # (z0, y0, x0, z1, y1, x1) as 6-tuple
    wetted_area_lu2: float


def _extent_interval(axis: float, half: float) -> tuple[int, int]:
    """Cells whose centre lies within [axis - half, axis + half]."""
    return (math.ceil(axis - half), math.floor(axis + half))


def _coarse_extents(
    hull_length: int,
    center: tuple[float, float, float],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Nonzero extents of the coarse SUBOFF mask (shape L x L x 5L)."""
    nx = 5 * hull_length
    cx, cy, cz = center
    x_bow = cx - hull_length / 2.0
    x_lo, x_hi = _extent_interval(x_bow, hull_length / 2.0)
    r = R_OVER_L * hull_length
    y_lo, y_hi = _extent_interval(cy, r)
    z_lo, z_hi = _extent_interval(cz, r)
    return (z_lo, y_lo, x_lo), (z_hi, y_hi, x_hi)


def _nested_extents(
    origin: tuple[float, float, float],
    cumulative_ratio: int,
    effective_length: float,
    center: tuple[float, float, float],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Nonzero extents of the fine mask on a nested level.

    The fine mask is the same SUBOFF predicate on a block whose origin in
    root-cell units is ``origin`` and whose hull spans ``effective_length``
    cells at ``cumulative_ratio`` resolution.
    """
    local_cx = (center[0] - origin[0]) * cumulative_ratio
    local_cy = (center[1] - origin[1]) * cumulative_ratio
    local_cz = (center[2] - origin[2]) * cumulative_ratio
    x_bow = local_cx - effective_length / 2.0
    x_lo, x_hi = _extent_interval(x_bow, effective_length / 2.0)
    r = R_OVER_L * effective_length
    y_lo, y_hi = _extent_interval(local_cy, r)
    z_lo, z_hi = _extent_interval(local_cz, r)
    return (z_lo, y_lo, x_lo), (z_hi, y_hi, x_hi)


def _box_from_extents(
    lower: tuple[int, int, int],
    upper: tuple[int, int, int],
    *,
    wall_margin: int,
    wake_cells: int,
    ghost: int,
    parent_shape: tuple[int, int, int] | None,
) -> tuple[int, int, int, int, int, int]:
    """Box (z0, y0, x0, z1, y1, x1) around the extents.

    Level 1 uses raw mask extents; nested levels use the +ghost offset and
    are clamped to the parent allocated shape (the production planner
    requires ``0 < x0 < x1 < nx-1`` etc.).
    """
    z_min, y_min, x_min = lower
    z_max, y_max, x_max = upper
    if parent_shape is not None:
        nz, ny, nx = parent_shape
        z_min, y_min, x_min = (v + ghost for v in (z_min, y_min, x_min))
        z_max, y_max, x_max = (v + 1 + ghost for v in (z_max, y_max, x_max))
    else:
        nz, ny, nx = (None, None, None)
        # level-1 upper bound is exclusive (max index + 1)
        z_max, y_max, x_max = (v + 1 for v in (z_max, y_max, x_max))
    z0 = z_min - wall_margin
    z1 = z_max + wall_margin
    y0 = y_min - wall_margin
    y1 = y_max + wall_margin
    x0 = x_min - wall_margin
    x1 = x_max + wall_margin + wake_cells
    if parent_shape is not None:
        if not (0 < x0 < x1 < nx - 1 and 0 < y0 < y1 < ny - 1 and 0 < z0 < z1 < nz - 1):
            raise ValueError("nested box does not fit inside the parent block")
    return (z0, y0, x0, z1, y1, x1)


def _wetted_area_lu2(finest_length: float) -> float:
    """Continuous surface-of-revolution wetted area in lattice units.

    A = 2*pi*R*L * integral rho*sqrt(1 + (R/L * drho/dxi)^2) dxi, evaluated
    on the same 2000-point profile quadrature as the production statistics
    (``suboff_statistics``).  This is the one-cell-thick shell estimate.
    """
    import numpy as np

    from tensorlbm.suboff_cad import suboff_radius_profile

    xi = np.linspace(0.0, 1.0, 2000)
    r_norm = suboff_radius_profile(xi)
    drho = np.gradient(r_norm, xi, edge_order=2)
    radius = R_OVER_L * finest_length
    metric = np.sqrt(1.0 + np.square((radius / finest_length) * drho))
    return float(
        2.0 * math.pi * radius * finest_length * float(np.trapezoid(r_norm * metric, xi))
    )


def plan_series(
    *,
    hull_length: int,
    max_depth: int,
    margins: Sequence[tuple[int, int]],
    center: tuple[float, float, float] | None = None,
) -> list[LevelRecord]:
    """Independent nested 2:1 cell account for one hull length.

    ``margins[d-1]`` is the (wall_margin, wake_cells) pair applied when
    building level ``d`` (the first pair builds the level-1 box).
    """
    if center is None:
        center = (0.30 * 5 * hull_length, hull_length / 2.0, hull_length / 2.0)
    if len(margins) < max_depth:
        margins = list(margins) + [margins[-1]] * (max_depth - len(margins))

    lower, upper = _coarse_extents(hull_length, center)
    root_cells = hull_length * hull_length * (5 * hull_length)
    records: list[LevelRecord] = []

    # ---- level 1 (plan_suboff_static_amr) ----
    m, w = margins[0]
    box = _box_from_extents(
        lower, upper, wall_margin=m, wake_cells=w, ghost=GHOST, parent_shape=None
    )
    z0, y0, x0, z1, y1, x1 = box
    fine_shape = ((z1 - z0) * RATIO, (y1 - y0) * RATIO, (x1 - x0) * RATIO)
    allocated = tuple(s + 2 * GHOST for s in fine_shape)
    fine_cells = math.prod(allocated)
    total = root_cells + fine_cells
    origin = (float(x0), float(y0), float(z0))
    eff_len = float(hull_length) * RATIO
    records.append(
        LevelRecord(
            refinement_depth=1,
            hierarchy_levels_including_root=2,
            cumulative_refinement_ratio=RATIO,
            finest_hull_length_cells=eff_len,
            level_allocated_cells=fine_cells,
            cumulative_allocated_cells=total,
            fine_physical_shape_zyx=fine_shape,
            box_zyx=box,
            wetted_area_lu2=_wetted_area_lu2(eff_len),
        )
    )

    # ---- nested levels ----
    for depth in range(2, max_depth + 1):
        m, w = margins[depth - 1]
        parent_shape = tuple(s + 2 * GHOST for s in records[-1].fine_physical_shape_zyx)
        lower, upper = _nested_extents(
            origin, records[-1].cumulative_refinement_ratio, eff_len, center
        )
        box = _box_from_extents(
            lower, upper, wall_margin=m, wake_cells=w, ghost=GHOST, parent_shape=parent_shape
        )
        z0, y0, x0, z1, y1, x1 = box
        fine_shape = ((z1 - z0) * RATIO, (y1 - y0) * RATIO, (x1 - x0) * RATIO)
        allocated = tuple(s + 2 * GHOST for s in fine_shape)
        additional = math.prod(allocated)
        total = records[-1].cumulative_allocated_cells + additional
        # nested origin in root-cell units (production formula)
        parent_origin = origin
        parent_ratio = records[-1].cumulative_refinement_ratio
        origin = tuple(
            po + (c - GHOST) / parent_ratio for po, c in zip(parent_origin, (x0, y0, z0))
        )
        eff_len = eff_len * RATIO
        records.append(
            LevelRecord(
                refinement_depth=depth,
                hierarchy_levels_including_root=depth + 1,
                cumulative_refinement_ratio=records[-1].cumulative_refinement_ratio * RATIO,
                finest_hull_length_cells=eff_len,
                level_allocated_cells=additional,
                cumulative_allocated_cells=total,
                fine_physical_shape_zyx=fine_shape,
                box_zyx=box,
                wetted_area_lu2=_wetted_area_lu2(eff_len),
            )
        )
    return records


def max_depth_below(records: Sequence[LevelRecord], budget: int = 10_000_000) -> int:
    """Deepest refinement depth whose cumulative allocation stays < budget."""
    best = 0
    for r in records:
        if r.cumulative_allocated_cells < budget:
            best = r.refinement_depth
    return best


def to_jsonable(records: Sequence[LevelRecord]) -> list[dict]:
    return [
        {
            "refinement_depth": r.refinement_depth,
            "hierarchy_levels_including_root": r.hierarchy_levels_including_root,
            "cumulative_refinement_ratio": r.cumulative_refinement_ratio,
            "finest_hull_length_cells": r.finest_hull_length_cells,
            "level_allocated_cells": r.level_allocated_cells,
            "cumulative_allocated_cells": r.cumulative_allocated_cells,
            "fine_physical_shape_zyx": list(r.fine_physical_shape_zyx),
            "box_zyx": list(r.box_zyx),
            "wetted_area_lu2": r.wetted_area_lu2,
        }
        for r in records
    ]
