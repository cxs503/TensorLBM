#!/usr/bin/env python3
"""X01 - geometry fidelity and C_T normalisation audit for the SUBOFF bare hull.

CFD-free, exact accounting of the deterministic geometry terms that enter the
SUBOFF bare-hull (AFF-1) error budget:

* the analytic wetted area / displacement of the in-repo DARPA profile,
  recomputed with two independent quadratures (conical-frustum summation and
  panel Gauss-Legendre with an analytic slope) and compared with the in-repo
  trapezoid + finite-difference quadrature that supplies the frozen
  normalisation area;
* the voxel geometry the fluid actually sees (production mask path), per hull
  length in cells: displacement, axis-aligned staircase face-count area,
  normal-corrected area ``sum 1/||n||_1`` (the raw estimator behind
  ``surface_area_weights.bfl_surface_area_weights``), staircase roughness and
  axial truncation of the stern tail;
* the axis-phase sensitivity of all of the above;
* the recomputation of the frozen experimental anchor under every wetted-area
  convention found in the repository.

No solver step is executed: every number is a deterministic function of the
geometry definition, so the audit runs in seconds on one core.

Usage::

    PYTHONPATH=src python3 tools/suboff_accuracy/x01_geometry_fidelity.py \
        --json docs/suboff_accuracy/X01_geometry_fidelity.json \
        --markdown docs/suboff_accuracy/X01_geometry_fidelity.md
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tensorlbm.suboff_cad import (
    _BOW_END_FT,
    _MID_END_FT,
    _STERN_END_FT,
    _SUBOFF_L_FT,
    _SUBOFF_RMAX_FT,
    SuboffConfig,
    SuboffHullType,
    build_suboff_mask,
    suboff_analytic_wetted_area,
    suboff_statistics,
)
from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points

LANE = "X01"
TASK_KEY = "theme-suboff-1229-1538-55"

# In-repo physical conventions of the frozen benchmark case
# (benchmarks/LBM-SUBOFF-BENCH/case.json: reference_recomputation_paths.conventions).
MODEL_LENGTH_M = 4.356
MODEL_DIAMETER_M = 0.508
FROZEN_WSA_M2 = 5.998
RHO_WATER = 1000.0
NU_WATER = 1.139e-06
KN_TO_MS = 0.514444
FROZEN_CT_EXP = 0.003142
FROZEN_RE = 1.1647e7
# Experimental Table 1 geometry of the same case file
# (benchmarks/LBM-SUBOFF-BENCH/case.json: geometry_inputs.experimental_table1).
TABLE1_DISPLACEMENT_M3 = 0.708
TABLE1_CB_NOMINAL = 0.8
TABLE1_L_OVER_D_RECORDED = 8.57

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(24)


# --------------------------------------------------------------------------- #
# Analytic profile with an exact derivative
# --------------------------------------------------------------------------- #
def profile_ft(x_ft: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised radius ``rho`` and ``d rho / d x_ft`` of the DARPA profile.

    Re-implementation of the four-segment hull formula with an *analytic*
    derivative.  The in-repo area quadrature differentiates the same profile
    numerically (``numpy.gradient``), so this closes an independent path.
    """
    x = np.asarray(x_ft, dtype=np.float64)
    rho = np.zeros_like(x)
    slope = np.zeros_like(x)

    bow = (x >= 0.0) & (x < _BOW_END_FT)
    if bow.any():
        xb = x[bow]
        t = 0.3 * xb - 1.0
        t2 = t * t
        t3 = t2 * t
        t4 = t2 * t2
        a1 = 1.126395101 * xb * t4 + 0.442874707 * xb * xb * t3 + 1.0 - t4 * (1.2 * xb + 1.0)
        da1 = (
            1.126395101 * (t4 + xb * 4.0 * t3 * 0.3)
            + 0.442874707 * (2.0 * xb * t3 + xb * xb * 3.0 * t2 * 0.3)
            - (4.0 * t3 * 0.3 * (1.2 * xb + 1.0) + t4 * 1.2)
        )
        a1c = np.maximum(a1, 0.0)
        rho[bow] = a1c ** (1.0 / 2.1)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope[bow] = np.where(a1c > 0.0, (1.0 / 2.1) * a1c ** (1.0 / 2.1 - 1.0) * da1, np.inf)

    mid = (x >= _BOW_END_FT) & (x <= _MID_END_FT)
    rho[mid] = 1.0
    slope[mid] = 0.0

    taper = (x > _MID_END_FT) & (x <= _STERN_END_FT)
    if taper.any():
        xt = x[taper]
        r1 = 0.1175
        k0 = 10.0
        k1 = 44.6244
        ksi = (13.979167 - xt) / 3.333333
        c2 = r1 * k0
        c3 = 20.0 - 20.0 * r1 * r1 - 4.0 * r1 * k0 - k1 / 3.0
        c4 = -45.0 + 45.0 * r1 * r1 + 6.0 * r1 * k0 + k1
        c5 = 36.0 - 36.0 * r1 * r1 - 4.0 * r1 * k0 - k1
        c6 = -10.0 + 10.0 * r1 * r1 + r1 * k0 + k1 / 3.0
        a3 = r1 * r1 + c2 * ksi**2 + c3 * ksi**3 + c4 * ksi**4 + c5 * ksi**5 + c6 * ksi**6
        da3 = 2.0 * c2 * ksi + 3.0 * c3 * ksi**2 + 4.0 * c4 * ksi**3 + 5.0 * c5 * ksi**4 + 6.0 * c6 * ksi**5
        a3c = np.maximum(a3, 0.0)
        rho[taper] = np.sqrt(a3c)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope[taper] = np.where(a3c > 0.0, 0.5 * da3 / np.sqrt(a3c) * (-1.0 / 3.333333), np.inf)

    tail = (x > _STERN_END_FT) & (x <= _SUBOFF_L_FT)
    if tail.any():
        xt = x[tail]
        u = 3.2 * xt - 44.733333
        val = np.maximum(1.0 - u * u, 0.0)
        rho[tail] = 0.1175 * np.sqrt(val)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope[tail] = np.where(val > 0.0, 0.1175 * (-u * 3.2) / np.sqrt(val), -np.inf)

    return rho, slope


def _graded_edges(
    a: float,
    b: float,
    n_uniform: int,
    n_geo: int,
    ratio: float = 2.0,
    geo_at: str = "none",
) -> np.ndarray:
    """Panel edges on ``[a, b]``.

    Uniform panels of width ``(b-a)/n_uniform`` plus, at the requested end, a
    geometric cascade whose panel widths grow from ``(b-a)/n_uniform *
    ratio**-n_geo`` up to exactly one uniform panel.  The cascade removes the
    weak endpoint singularity of the hull profile (``r ~ x**(1/2.1)`` at the
    bow tip, an elliptical closure at the stern tip) without leaving a coarse
    panel next to the tip.
    """
    if n_uniform < 3:
        raise ValueError("n_uniform must be >= 3")
    h = (b - a) / n_uniform
    if n_geo <= 0 or geo_at == "none":
        return np.linspace(a, b, n_uniform + 1)
    if geo_at == "low":
        geo = a + 2.0 * h * ratio ** (-np.arange(n_geo, -1, -1))
        rest = np.linspace(geo[-1], b, n_uniform - 1)
        return np.concatenate([[a], geo, rest[1:]])
    if geo_at == "high":
        geo = b - 2.0 * h * ratio ** (-np.arange(0, n_geo + 1))
        rest = np.linspace(a, geo[0], n_uniform - 1)
        return np.concatenate([rest[:-1], geo, [b]])
    raise ValueError("geo_at must be 'low', 'high' or 'none'")


def _segment_edges(n_uniform: int, n_geo: int, ratio: float) -> np.ndarray:
    """Panel edges on [0, L_ft]: uniform panels plus cascades at both tips."""
    parts = [
        _graded_edges(0.0, _BOW_END_FT, n_uniform, n_geo, ratio, "low"),
        _graded_edges(_BOW_END_FT, _MID_END_FT, 3, 0, ratio, "none"),
        _graded_edges(_MID_END_FT, _STERN_END_FT, n_uniform, 0, ratio, "none"),
        _graded_edges(_STERN_END_FT, _SUBOFF_L_FT, n_uniform, n_geo, ratio, "high"),
    ]
    return np.unique(np.concatenate(parts))


def _gl_nodes_on_panels(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = edges[:-1]
    b = edges[1:]
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    nodes = mid[:, None] + half[:, None] * _GL_NODES[None, :]
    return nodes, half


def analytic_quantities(
    length: float,
    r_over_l: float,
    *,
    n_uniform: int = 2000,
    n_geo: int = 40,
    ratio: float = 2.0,
) -> dict[str, float]:
    """Independent area / volume / lateral integrals of the bare hull.

    ``length`` and ``r_over_l`` are in any consistent unit system (lattice or
    physical); the slope is dimensionless, so the shape terms are scale free.
    """
    radius = r_over_l * length
    ft_to_lu = length / _SUBOFF_L_FT
    edges = _segment_edges(n_uniform, n_geo, ratio)

    # --- panel Gauss-Legendre with the analytic slope --------------------- #
    nodes, half = _gl_nodes_on_panels(edges)
    rho, slope_ft = profile_ft(nodes)
    slope_lu = slope_ft * r_over_l * _SUBOFF_L_FT
    w = _GL_WEIGHTS[None, :] * (half * ft_to_lu)[:, None]
    metric = np.sqrt(1.0 + slope_lu**2)
    # At the two tips the radius vanishes while the slope diverges; the surface
    # element r*sqrt(1+r'^2) tends to zero there, so a zero-radius node carries
    # no area instead of the 0*inf = nan product.
    live = rho > 0.0
    with np.errstate(invalid="ignore"):
        area_gl = float(np.sum(np.where(live, 2.0 * np.pi * (rho * radius) * metric, 0.0) * w))
        abs_slope_int = float(np.sum(np.where(live, (rho * radius) * np.abs(slope_lu), 0.0) * w))
    volume_gl = float(np.sum(np.pi * (rho * radius) ** 2 * w))
    lateral_gl = float(np.sum((rho * radius) * w))

    # --- conical-frustum summation (no derivative needed) ----------------- #
    rho_e, _ = profile_ft(edges)
    r_e = rho_e * radius
    dx = np.diff(edges) * ft_to_lu
    dr = np.diff(r_e)
    area_frustum = float(np.sum(np.pi * (r_e[1:] + r_e[:-1]) * np.sqrt(dx * dx + dr * dr)))
    volume_frustum = float(
        np.sum((np.pi / 3.0) * dx * (r_e[:-1] ** 2 + r_e[:-1] * r_e[1:] + r_e[1:] ** 2))
    )

    return {
        "area_gauss": area_gl,
        "area_frustum": area_frustum,
        "volume_gauss": volume_gl,
        "volume_frustum": volume_frustum,
        "lateral_int_r_dx": lateral_gl,
        "abs_slope_integral": abs_slope_int,
        "closed_form_face_area": 8.0 * lateral_gl + 2.0 * np.pi * radius**2,
        "radius": radius,
        "panels": int(edges.size - 1),
    }


def segment_area_fraction(
    length: float,
    r_over_l: float,
    x0_ft: float,
    x1_ft: float,
    *,
    n_uniform: int = 2000,
    n_geo: int = 40,
    ratio: float = 2.0,
) -> tuple[float, float]:
    """(area, volume) of the profile between two axial stations, in lu^2 / lu^3."""
    radius = r_over_l * length
    ft_to_lu = length / _SUBOFF_L_FT
    geo_at = "none"
    if x0_ft <= 0.0:
        geo_at = "low"
    elif x1_ft >= _SUBOFF_L_FT:
        geo_at = "high"
    edges = _graded_edges(x0_ft, x1_ft, n_uniform, n_geo, ratio, geo_at)
    nodes, half = _gl_nodes_on_panels(edges)
    rho, slope_ft = profile_ft(nodes)
    slope_lu = slope_ft * r_over_l * _SUBOFF_L_FT
    w = _GL_WEIGHTS[None, :] * (half * ft_to_lu)[:, None]
    with np.errstate(invalid="ignore"):
        area = float(
            np.sum(
                np.where(rho > 0.0, 2.0 * np.pi * (rho * radius) * np.sqrt(1.0 + slope_lu**2), 0.0) * w
            )
        )
    volume = float(np.sum(np.pi * (rho * radius) ** 2 * w))
    return area, volume


# --------------------------------------------------------------------------- #
# Voxel accounting on the production mask path
# --------------------------------------------------------------------------- #
def _digital_disk_boundary_faces(cy: float, cz: float, radius: float) -> int:
    """Exact axis-aligned boundary-face count of a digital disk.

    A digital disk is row- and column-convex, so the number of exposed faces in
    the +y direction equals the number of rows it intersects, and likewise for
    the other three directions.  The count therefore depends only on the
    transverse extents::

        B = 2 * (y-extent) + 2 * (z-extent)

    which is exact for any axis phase.
    """
    y_ext = math.floor(cy + radius) - math.ceil(cy - radius) + 1
    z_ext = math.floor(cz + radius) - math.ceil(cz - radius) + 1
    return 2 * (y_ext + z_ext)


def _face_weight(slope: float, azimuth: np.ndarray) -> np.ndarray:
    """1/||n||_1 for a face with analytic slope and azimuthal L1 factor.

    ``||n||_1 = (|r'| + f) / sqrt(1+r'^2)`` with ``f = |cos|+|sin|`` of the
    face azimuth; the limit ``|r'| -> inf`` (tip columns) is 1.
    """
    if not math.isfinite(slope):
        return np.ones_like(azimuth)
    return math.sqrt(1.0 + slope * slope) / (abs(slope) + azimuth)


def _azimuth_factor(l1: np.ndarray, rad: np.ndarray) -> np.ndarray:
    """(|dy|+|dz|)/rho with the degenerate on-axis limit replaced by 4/pi."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(rad > 1e-12, l1 / np.maximum(rad, 1e-30), 4.0 / np.pi)
    return out


def voxel_metrics(
    length: float,
    *,
    nx: int,
    ny: int,
    nz: int,
    cx: float,
    cy: float,
    cz: float,
    config: SuboffConfig | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Exact geometric accounting of the voxelised bare hull.

    Returns displacement, staircase face-count area, normal-corrected area
    (``sum 1/||n||_1`` with the analytic normal), staircase roughness and axial
    truncation metrics for the production mask built by
    :func:`tensorlbm.suboff_cad.build_suboff_mask`.
    """
    cfg = config or SuboffConfig()
    r_over_l = cfg.r_over_l
    radius = r_over_l * length
    mask_t, stats = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=cx,
        cy=cy,
        cz=cz,
        length=length,
        device=device,
        config=cfg,
    )
    solid = mask_t.numpy()
    counts = solid.sum(axis=(0, 1)).astype(np.int64)
    solid_cols = np.nonzero(counts)[0]
    if solid_cols.size == 0:
        raise ValueError("empty mask")

    # --- analytic reference along the axis -------------------------------- #
    x_bow = cx - length / 2.0
    x_lu = np.arange(nx, dtype=np.float64)
    xi = (x_lu - x_bow) / length
    rho_col, slope_col_ft = profile_ft(xi * _SUBOFF_L_FT)
    r_col = rho_col * radius
    slope_col = slope_col_ft * r_over_l * _SUBOFF_L_FT
    xi_half = (x_lu + 0.5 - x_bow) / length
    rho_half, slope_half_ft = profile_ft(xi_half * _SUBOFF_L_FT)
    r_half = rho_half * radius
    slope_half = slope_half_ft * r_over_l * _SUBOFF_L_FT

    # --- transverse geometry (index order [z, y]) ------------------------- #
    dy = np.arange(ny, dtype=np.float64) - cy
    dz = np.arange(nz, dtype=np.float64) - cz
    rad_cell = np.sqrt(dy[None, :] ** 2 + dz[:, None] ** 2)
    l1_cell = np.abs(dy)[None, :] + np.abs(dz)[:, None]
    dy_f = dy + 0.5
    dz_f = dz + 0.5
    rad_yf = np.sqrt(dy_f[None, :] ** 2 + dz[:, None] ** 2)[:, :-1]
    l1_yf = (np.abs(dy_f)[None, :] + np.abs(dz)[:, None])[:, :-1]
    rad_zf = np.sqrt(dy[None, :] ** 2 + dz_f[:, None] ** 2)[:-1, :]
    l1_zf = (np.abs(dy)[None, :] + np.abs(dz_f)[:, None])[:-1, :]
    az_cell = _azimuth_factor(l1_cell, rad_cell)
    az_yf = _azimuth_factor(l1_yf, rad_yf)
    az_zf = _azimuth_factor(l1_zf, rad_zf)

    n_lat = 0
    n_ax = 0
    mid_lat_per_col: list[int] = []
    w_sum = 0.0
    d_sum = 0.0
    d2_sum = 0.0
    d_max = 0.0
    n_gt_quarter = 0
    mid_env = 0.0

    x_lo = max(0, int(solid_cols[0]) - 1)
    x_hi = min(nx - 1, int(solid_cols[-1]) + 1)
    for x in range(x_lo, x_hi + 1):
        s = solid[:, :, x]
        sl = float(slope_col[x])
        rr = float(r_col[x])
        lat_this_col = 0
        for a, b, rad_f, az_f in (
            (s[:, :-1], s[:, 1:], rad_yf, az_yf),
            (s[:-1, :], s[1:, :], rad_zf, az_zf),
        ):
            m = a != b
            k = int(m.sum())
            if k == 0:
                continue
            n_lat += k
            lat_this_col += k
            rad = rad_f[m]
            w = _face_weight(sl, az_f[m])
            w_sum += float(w.sum())
            delta = rad - rr
            d_sum += float(delta.sum())
            d2_sum += float((delta * delta).sum())
            d_max = max(d_max, float(np.abs(delta).max()))
            n_gt_quarter += int((np.abs(delta) > 0.25).sum())
            if rr > 0.0 and abs(rr - radius) < 1e-9 * max(radius, 1.0):
                mid_env = max(mid_env, float(rad.max()) - radius)
        if rr > 0.0 and abs(rr - radius) < 1e-9 * max(radius, 1.0):
            mid_lat_per_col.append(lat_this_col)
        if x + 1 <= nx - 1:
            s2 = solid[:, :, x + 1]
            m = s != s2
            k = int(m.sum())
            if k:
                n_ax += k
                slh = float(slope_half[x])
                rrh = float(r_half[x])
                rad = rad_cell[m]
                w = _face_weight(slh, az_cell[m])
                w_sum += float(w.sum())
                delta = rad - rrh
                d_sum += float(delta.sum())
                d2_sum += float((delta * delta).sum())
                d_max = max(d_max, float(np.abs(delta).max()))
                n_gt_quarter += int((np.abs(delta) > 0.25).sum())

    n_faces = n_lat + n_ax
    area_face = float(n_faces)
    area_proj = w_sum

    # --- analytic reference at the same length --------------------------- #
    ana = analytic_quantities(length, r_over_l)
    area_an = ana["area_gauss"]
    vol_an = ana["volume_gauss"]
    cells = int(counts.sum())

    # --- parallel-midbody effective radius -------------------------------- #
    mid_cols = np.nonzero(np.isclose(r_col, radius, rtol=0.0, atol=1e-9 * max(radius, 1.0)))[0]
    mid_cols = mid_cols[(mid_cols >= x_lo) & (mid_cols <= x_hi)]
    if mid_cols.size:
        r_eq = np.sqrt(counts[mid_cols] / np.pi)
        dr_mid = r_eq - radius
        mid_dr_mean = float(dr_mid.mean())
        mid_dr_max = float(np.abs(dr_mid).max())
        mid_ratio = float(r_eq.mean() / radius)
        mid_cells_mean = float(counts[mid_cols].mean())
    else:
        mid_dr_mean = float("nan")
        mid_dr_max = float("nan")
        mid_ratio = float("nan")
        mid_cells_mean = float("nan")

    # --- stern tail representation ---------------------------------------- #
    tail_cols = np.nonzero((xi > _STERN_END_FT / _SUBOFF_L_FT) & (xi <= 1.0))[0]
    tail_cells = int(counts[tail_cols].sum()) if tail_cols.size else 0
    tail_cols_solid = int((counts[tail_cols] > 0).sum()) if tail_cols.size else 0
    tail_cols_multi = int((counts[tail_cols] > 1).sum()) if tail_cols.size else 0
    tail_area, tail_volume = segment_area_fraction(
        length, r_over_l, _STERN_END_FT, _SUBOFF_L_FT
    )

    return {
        "length_lu": float(length),
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "cx": float(cx),
        "cy": float(cy),
        "cz": float(cz),
        "radius_lu": float(radius),
        "diameter_cells": float(2.0 * radius),
        "cells": cells,
        "repo_stats_solid_cells": int(stats["solid_cells"]),
        "volume_analytic_lu3": vol_an,
        "volume_cells_lu3": float(cells),
        "volume_ratio": float(cells / vol_an),
        "area_analytic_lu2": area_an,
        "area_face_lu2": area_face,
        "area_face_ratio": float(area_face / area_an),
        "area_face_ratio_closed_form": float(ana["closed_form_face_area"] / area_an),
        "area_proj_lu2": area_proj,
        "area_proj_ratio": float(area_proj / area_an),
        "faces_lateral": n_lat,
        "faces_axial": n_ax,
        "rough_mean_lu": float(d_sum / n_faces),
        "rough_rms_lu": float(math.sqrt(d2_sum / n_faces)),
        "rough_max_abs_lu": d_max,
        "rough_rms_over_diameter": float(math.sqrt(d2_sum / n_faces) / (2.0 * radius)),
        "rough_frac_gt_quarter_cell": float(n_gt_quarter / n_faces),
        "midbody_radius_ratio": mid_ratio,
        "midbody_lateral_faces_mean": (
            float(np.mean(mid_lat_per_col)) if mid_lat_per_col else float("nan")
        ),
        "midbody_lateral_faces_closed_form": float(8.0 * radius),
        "midbody_lateral_faces_ratio": (
            float(np.mean(mid_lat_per_col) / (8.0 * radius)) if mid_lat_per_col else float("nan")
        ),
        "midbody_lateral_faces_exact": float(_digital_disk_boundary_faces(cy, cz, radius)),
        "midbody_lateral_faces_exact_match": bool(
            mid_lat_per_col
            and all(v == _digital_disk_boundary_faces(cy, cz, radius) for v in mid_lat_per_col)
        ),
        "midbody_cells_mean": mid_cells_mean,
        "midbody_cells_analytic": float(np.pi * radius**2),
        "midbody_dr_mean_lu": mid_dr_mean,
        "midbody_dr_max_abs_lu": mid_dr_max,
        "midbody_envelope_excess_lu": mid_env,
        "first_solid_x": int(solid_cols[0]),
        "last_solid_x": int(solid_cols[-1]),
        "bow_tip_x": float(x_bow),
        "stern_tip_x": float(x_bow + length),
        "solid_columns": int(solid_cols.size),
        "tail_columns_available": int(tail_cols.size),
        "tail_columns_solid": tail_cols_solid,
        "tail_columns_with_more_than_one_cell": tail_cols_multi,
        "tail_analytic_max_radius_lu": float(0.1175 * radius),
        "tail_cells": tail_cells,
        "tail_area_fraction_analytic": float(tail_area / area_an),
        "tail_volume_fraction_analytic": float(tail_volume / vol_an),
        "repo_stats_wetted_area_lu2": float(stats["wetted_area_lu2"]),
        "repo_stats_displacement_lu3": float(stats["displacement_lu3"]),
    }


# --------------------------------------------------------------------------- #
# Frozen-anchor recomputation under every in-repo area convention
# --------------------------------------------------------------------------- #
def anchor_recomputation(
    area_analytic_m2: float,
    extra_areas_m2: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Recompute C_T_exp from the in-repo Table 14 transcription.

    Only values transcribed inside the repository are used: the bare-hull rows
    of ``suboff_reference_data.SUBOFF_TOW_TANK_RESISTANCE_TABLE14`` and the
    conventions declared in ``benchmarks/LBM-SUBOFF-BENCH/case.json``.
    """
    points = get_tow_tank_resistance_points("bare_hull")
    anchor = next(p for p in points if abs(p.speed_knots - 5.92) < 1e-9)
    speed = anchor.speed_knots * KN_TO_MS
    reynolds = speed * MODEL_LENGTH_M / NU_WATER
    dyn = 0.5 * RHO_WATER * speed * speed

    solver_diameter_m = 2.0 * SuboffConfig().r_over_l * MODEL_LENGTH_M
    conventions: dict[str, float] = {
        "frozen_wsa_5.998_m2": FROZEN_WSA_M2,
        "analytic_profile_m2": area_analytic_m2,
        "pi_D_L_darpa_m2": math.pi * MODEL_DIAMETER_M * MODEL_LENGTH_M,
        "pi_D_L_solver_radius_m2": math.pi * solver_diameter_m * MODEL_LENGTH_M,
    }
    if extra_areas_m2:
        conventions.update(extra_areas_m2)

    rows = []
    for name, area in conventions.items():
        ct = anchor.resistance_n / (dyn * area)
        rows.append(
            {
                "convention": name,
                "area_m2": float(area),
                "ct_exp": float(ct),
                "rel_to_frozen_pct": float((ct / FROZEN_CT_EXP - 1.0) * 100.0),
                "area_rel_to_analytic_pct": float((area / area_analytic_m2 - 1.0) * 100.0),
            }
        )

    implied_area = anchor.resistance_n / (dyn * FROZEN_CT_EXP)

    ladder = []
    for p in points:
        u = p.speed_knots * KN_TO_MS
        ladder.append(
            {
                "speed_knots": p.speed_knots,
                "resistance_n": p.resistance_n,
                "reynolds": float(u * MODEL_LENGTH_M / NU_WATER),
                "ct_exp_frozen_wsa": float(p.resistance_n / (0.5 * RHO_WATER * u * u * FROZEN_WSA_M2)),
                "ct_exp_analytic_wsa": float(
                    p.resistance_n / (0.5 * RHO_WATER * u * u * area_analytic_m2)
                ),
            }
        )

    return {
        "anchor_speed_knots": anchor.speed_knots,
        "anchor_resistance_n": anchor.resistance_n,
        "speed_mps": float(speed),
        "reynolds_length": float(reynolds),
        "reynolds_frozen": FROZEN_RE,
        "reynolds_rel_diff_pct": float((reynolds / FROZEN_RE - 1.0) * 100.0),
        "dynamic_pressure_pa": float(dyn),
        "ct_frozen": FROZEN_CT_EXP,
        "implied_area_m2_for_frozen_ct": float(implied_area),
        "implied_area_rel_to_5.998_pct": float((implied_area / FROZEN_WSA_M2 - 1.0) * 100.0),
        "conventions": rows,
        "table14_bare_hull_ladder": ladder,
    }


# --------------------------------------------------------------------------- #
# Audit orchestration
# --------------------------------------------------------------------------- #
LADDER = (30.0, 40.0, 60.0, 90.0, 120.0, 180.0, 240.0)
PHASE_LENGTHS = (40.0, 120.0, 240.0)
PHASE_OFFSETS = (0.0, 0.25, 0.5, 0.75)


def _ladder_row(length: float) -> dict[str, Any]:
    nx = int(round(2.0 * length))
    ny = nz = int(round(length))
    return voxel_metrics(
        length,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=0.35 * nx,
        cy=ny / 2.0,
        cz=nz / 2.0,
    )


def _phase_rows(length: float) -> list[dict[str, Any]]:
    nx = int(round(2.0 * length))
    ny = nz = int(round(length))
    rows = []
    for off in PHASE_OFFSETS:
        m = voxel_metrics(
            length,
            nx=nx,
            ny=ny,
            nz=nz,
            cx=0.35 * nx,
            cy=ny / 2.0 + off,
            cz=nz / 2.0 + off,
        )
        m["phase_offset"] = off
        rows.append(m)
    return rows


def _radius_convention_audit() -> dict[str, Any]:
    cfg = SuboffConfig()
    r_over_l_cfg = cfg.r_over_l
    r_over_l_darpa = _SUBOFF_RMAX_FT / _SUBOFF_L_FT
    a_cfg = analytic_quantities(MODEL_LENGTH_M, r_over_l_cfg)
    a_darpa = analytic_quantities(MODEL_LENGTH_M, r_over_l_darpa)
    return {
        "r_over_l_config": float(r_over_l_cfg),
        "r_over_l_darpa_constants": float(r_over_l_darpa),
        "radius_ratio": float(r_over_l_cfg / r_over_l_darpa),
        "radius_inflation_pct": float((r_over_l_cfg / r_over_l_darpa - 1.0) * 100.0),
        "area_m2_config": a_cfg["area_gauss"],
        "area_m2_darpa": a_darpa["area_gauss"],
        "area_rel_diff_pct": float((a_cfg["area_gauss"] / a_darpa["area_gauss"] - 1.0) * 100.0),
        "volume_rel_diff_pct": float(
            (a_cfg["volume_gauss"] / a_darpa["volume_gauss"] - 1.0) * 100.0
        ),
        "ct_bias_pct": float((a_darpa["area_gauss"] / a_cfg["area_gauss"] - 1.0) * 100.0),
    }


def run_audit(*, quick: bool = False) -> dict[str, Any]:
    cfg = SuboffConfig()
    r_over_l = cfg.r_over_l

    # --- analytic reference at the benchmark reference length ------------- #
    ref_len = 240.0
    ana = analytic_quantities(ref_len, r_over_l)
    ana_fine = analytic_quantities(ref_len, r_over_l, n_uniform=4000, n_geo=60)
    repo_area = float(suboff_analytic_wetted_area(ref_len))
    repo_stats = suboff_statistics(SuboffHullType.BARE_HULL, ref_len, r_over_l * ref_len)
    phys = analytic_quantities(MODEL_LENGTH_M, r_over_l)
    repo_area_phys = float(suboff_analytic_wetted_area(MODEL_LENGTH_M))

    analytic_block = {
        "reference_length_lu": ref_len,
        "r_over_l": float(r_over_l),
        "area_gauss_lu2": ana["area_gauss"],
        "area_frustum_lu2": ana["area_frustum"],
        "area_repo_trapezoid_lu2": repo_area,
        "area_repo_statistics_lu2": float(repo_stats["wetted_area_lu2"]),
        "volume_gauss_lu3": ana["volume_gauss"],
        "volume_frustum_lu3": ana["volume_frustum"],
        "volume_repo_statistics_lu3": float(repo_stats["displacement_lu3"]),
        "lateral_int_r_dx_lu2": ana["lateral_int_r_dx"],
        "abs_slope_integral_lu2": ana["abs_slope_integral"],
        "abs_slope_integral_over_radius_sq": float(
            ana["abs_slope_integral"] / (r_over_l * ref_len) ** 2
        ),
        "closed_form_face_area_lu2": ana["closed_form_face_area"],
        "closed_form_face_ratio": float(ana["closed_form_face_area"] / ana["area_gauss"]),
        "rel_diff_gauss_vs_repo": float(ana["area_gauss"] / repo_area - 1.0),
        "rel_diff_frustum_vs_repo": float(ana["area_frustum"] / repo_area - 1.0),
        "rel_diff_gauss_vs_frustum": float(ana["area_gauss"] / ana["area_frustum"] - 1.0),
        "rel_diff_volume_gauss_vs_frustum": float(ana["volume_gauss"] / ana["volume_frustum"] - 1.0),
        "rel_diff_volume_gauss_vs_repo_stats": float(
            ana["volume_gauss"] / float(repo_stats["displacement_lu3"]) - 1.0
        ),
        "self_convergence_area": float(ana_fine["area_gauss"] / ana["area_gauss"] - 1.0),
        "self_convergence_volume": float(ana_fine["volume_gauss"] / ana["volume_gauss"] - 1.0),
        "panels": ana["panels"],
        "area_over_length_sq": float(ana["area_gauss"] / ref_len**2),
        "physical": {
            "length_m": MODEL_LENGTH_M,
            "area_gauss_m2": phys["area_gauss"],
            "area_repo_trapezoid_m2": repo_area_phys,
            "area_frozen_wsa_m2": FROZEN_WSA_M2,
            "area_rel_diff_vs_frozen_wsa_pct": float(
                (phys["area_gauss"] / FROZEN_WSA_M2 - 1.0) * 100.0
            ),
            "volume_gauss_m3": phys["volume_gauss"],
            "displacement_table1_m3": TABLE1_DISPLACEMENT_M3,
            "displacement_rel_diff_vs_table1_pct": float(
                (phys["volume_gauss"] / TABLE1_DISPLACEMENT_M3 - 1.0) * 100.0
            ),
            "prismatic_coefficient": float(
                phys["volume_gauss"]
                / (math.pi * (r_over_l * MODEL_LENGTH_M) ** 2 * MODEL_LENGTH_M)
            ),
            "cb_nominal_table1": TABLE1_CB_NOMINAL,
            "cb_rel_diff_vs_nominal_pct": float(
                (
                    phys["volume_gauss"]
                    / (math.pi * (r_over_l * MODEL_LENGTH_M) ** 2 * MODEL_LENGTH_M)
                    / TABLE1_CB_NOMINAL
                    - 1.0
                )
                * 100.0
            ),
            "l_over_d_solver": float(1.0 / (2.0 * r_over_l)),
            "l_over_d_recorded_table1": TABLE1_L_OVER_D_RECORDED,
            "l_over_d_darpa_exact": float(MODEL_LENGTH_M / MODEL_DIAMETER_M),
        },
    }

    # --- voxel ladder ------------------------------------------------------ #
    lengths = LADDER[:2] if quick else LADDER
    ladder = [_ladder_row(length) for length in lengths]

    phase: dict[str, list[dict[str, Any]]] = {}
    if not quick:
        for length in PHASE_LENGTHS:
            phase[f"L{int(length)}"] = _phase_rows(length)

    # --- anchor ------------------------------------------------------------ #
    dx40 = MODEL_LENGTH_M / 40.0
    row40 = next((r for r in ladder if abs(r["length_lu"] - 40.0) < 1e-9), None)
    extra: dict[str, float] = {}
    if row40 is not None:
        extra["voxel_face_area_L40_m2"] = row40["area_face_lu2"] * dx40 * dx40
        extra["voxel_proj_area_L40_m2"] = row40["area_proj_lu2"] * dx40 * dx40
    anchor = anchor_recomputation(phys["area_gauss"], extra)
    radius_audit = _radius_convention_audit()

    verdicts = _verdicts(analytic_block, ladder, phase, anchor)

    return {
        "lane": LANE,
        "task_key": TASK_KEY,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "quick": quick,
        "analytic": analytic_block,
        "radius_convention": radius_audit,
        "voxel_ladder": ladder,
        "phase_scan": phase,
        "anchor": anchor,
        "verdicts": verdicts,
    }


def _verdicts(
    analytic_block: dict[str, Any],
    ladder: list[dict[str, Any]],
    phase: dict[str, list[dict[str, Any]]],
    anchor: dict[str, Any],
) -> list[dict[str, Any]]:
    """Machine evaluation of the preregistered blind predictions."""
    out: list[dict[str, Any]] = []

    def add(pid: str, statement: str, measured: Any, threshold: str, ok: bool) -> None:
        out.append(
            {
                "id": pid,
                "statement": statement,
                "measured": measured,
                "threshold": threshold,
                "confirmed": bool(ok),
            }
        )

    add(
        "P1",
        "independent quadratures reproduce the in-repo trapezoid area",
        analytic_block["rel_diff_gauss_vs_repo"],
        "|rel diff| <= 1e-5",
        abs(analytic_block["rel_diff_gauss_vs_repo"]) <= 1e-5,
    )
    add(
        "P1b",
        "in-repo suboff_statistics (2000-point) area agrees with the independent area",
        float(analytic_block["area_repo_statistics_lu2"] / analytic_block["area_gauss_lu2"] - 1.0),
        "|rel diff| <= 1e-4",
        abs(analytic_block["area_repo_statistics_lu2"] / analytic_block["area_gauss_lu2"] - 1.0)
        <= 1e-4,
    )
    row240 = next((r for r in ladder if abs(r["length_lu"] - 240.0) < 1e-9), None)
    if row240 is not None:
        err = row240["area_face_ratio"] / row240["area_face_ratio_closed_form"] - 1.0
        add(
            "P2",
            "staircase face-count area ratio converges to the closed form at L=240",
            err,
            "|rel diff| <= 0.01",
            abs(err) <= 0.01,
        )
    row240b = next((r for r in ladder if abs(r["length_lu"] - 240.0) < 1e-9), None)
    if row240b is not None:
        err = row240b["midbody_lateral_faces_mean"] - row240b["midbody_lateral_faces_exact"]
        add(
            "P2b",
            "parallel-midbody lateral face count per column matches the exact digital-disk count",
            err,
            "== 0",
            abs(err) <= 1e-9,
        )
        err_continuum = row240b["midbody_lateral_faces_ratio"] - 1.0
        add(
            "P2c",
            "the continuum closed form 8R is within 1% of the digital count at L=240",
            err_continuum,
            "|rel diff| <= 0.01",
            abs(err_continuum) <= 0.01,
        )
    coarse = [r for r in ladder if r["length_lu"] <= 40.0 + 1e-9]
    fine = [r for r in ladder if r["length_lu"] >= 120.0 - 1e-9]
    if fine:
        worst = max(abs(r["area_proj_ratio"] - 1.0) for r in fine)
        add("P3a", "normal-corrected area within 1% for L>=120", worst, "|ratio-1| <= 0.01", worst <= 0.01)
    if coarse:
        worst = max(abs(r["area_proj_ratio"] - 1.0) for r in coarse)
        add("P3b", "normal-corrected area off by >2% for L<=40", worst, "|ratio-1| > 0.02", worst > 0.02)
    if fine:
        worst = max(abs(r["volume_ratio"] - 1.0) for r in fine)
        add("P4a", "displacement within 2% for L>=120", worst, "|ratio-1| <= 0.02", worst <= 0.02)
    if coarse:
        worst = max(abs(r["volume_ratio"] - 1.0) for r in coarse)
        add("P4b", "displacement off by >=5% for L<=40", worst, "|ratio-1| >= 0.05", worst >= 0.05)
    small = [r for r in ladder if r["length_lu"] <= 60.0 + 1e-9]
    if small:
        tail_cells = max(r["tail_cells"] for r in small)
        add("P5", "stern tail segment carries no solid cell at L<=60", tail_cells, "== 0", tail_cells == 0)
    conv = {c["convention"]: c for c in anchor["conventions"]}
    frozen = conv["frozen_wsa_5.998_m2"]
    add(
        "P6a",
        "anchor recomputed with the frozen WSA reproduces 0.003142",
        frozen["rel_to_frozen_pct"] / 100.0,
        "|rel diff| <= 1e-4",
        abs(frozen["rel_to_frozen_pct"] / 100.0) <= 1e-4,
    )
    ana_ct = conv["analytic_profile_m2"]["rel_to_frozen_pct"]
    add(
        "P6b",
        "anchor recomputed with the analytic area is higher by 0.09-0.13%",
        ana_ct,
        "0.09 <= pct <= 0.13",
        0.09 <= ana_ct <= 0.13,
    )
    rows = phase.get("L40", [])
    if len(rows) >= 2:
        base = next(r for r in rows if abs(r["phase_offset"]) < 1e-12)
        spread = max(abs(r["cells"] / base["cells"] - 1.0) for r in rows)
        add("P7", "half-cell axis shift changes the displacement by >2% at L=40", spread, "> 0.02", spread > 0.02)
    return out


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}g}"


def write_markdown(audit: dict[str, Any], path: Path) -> None:
    an = audit["analytic"]
    lines: list[str] = []
    lines.append("# X01 - SUBOFF bare-hull geometry fidelity and C_T normalisation audit")
    lines.append("")
    lines.append(f"Generated {audit['generated_utc']} by `tools/suboff_accuracy/x01_geometry_fidelity.py`.")
    lines.append("Every number below is produced by that script; nothing is transcribed by hand.")
    lines.append("")
    lines.append("## 1. Analytic reference quantities (in-repo DARPA profile)")
    lines.append("")
    lines.append("| quantity | value |")
    lines.append("|---|---:|")
    lines.append(f"| reference hull length (lu) | {_fmt(an['reference_length_lu'])} |")
    lines.append(f"| r_over_l used by the solver | {_fmt(an['r_over_l'], 9)} |")
    lines.append(f"| area, panel Gauss-Legendre (lu^2) | {_fmt(an['area_gauss_lu2'], 10)} |")
    lines.append(f"| area, conical-frustum sum (lu^2) | {_fmt(an['area_frustum_lu2'], 10)} |")
    lines.append(f"| area, in-repo trapezoid + finite difference (lu^2) | {_fmt(an['area_repo_trapezoid_lu2'], 10)} |")
    lines.append(f"| area, in-repo `suboff_statistics` (lu^2) | {_fmt(an['area_repo_statistics_lu2'], 10)} |")
    lines.append(f"| area / L^2 | {_fmt(an['area_over_length_sq'], 9)} |")
    lines.append(f"| rel diff Gauss vs in-repo trapezoid | {_fmt(an['rel_diff_gauss_vs_repo'], 3)} |")
    lines.append(f"| rel diff frustum vs in-repo trapezoid | {_fmt(an['rel_diff_frustum_vs_repo'], 3)} |")
    lines.append(f"| rel diff Gauss vs frustum | {_fmt(an['rel_diff_gauss_vs_frustum'], 3)} |")
    lines.append(f"| self-convergence of the area (panel doubling) | {_fmt(an['self_convergence_area'], 3)} |")
    lines.append(f"| volume, Gauss (lu^3) | {_fmt(an['volume_gauss_lu3'], 10)} |")
    lines.append(f"| volume, frustum (lu^3) | {_fmt(an['volume_frustum_lu3'], 10)} |")
    lines.append(f"| volume, in-repo `suboff_statistics` (lu^3) | {_fmt(an['volume_repo_statistics_lu3'], 10)} |")
    lines.append(f"| rel diff volume Gauss vs in-repo statistics | {_fmt(an['rel_diff_volume_gauss_vs_repo_stats'], 3)} |")
    lines.append(f"| int r|r'| dx / R^2 (closed-form identity, exact = 1) | {_fmt(an['abs_slope_integral_over_radius_sq'], 12)} |")
    lines.append(f"| closed-form staircase face area ratio | {_fmt(an['closed_form_face_ratio'], 9)} |")
    lines.append("")
    ph = an["physical"]
    lines.append("Physical hull (L = 4.356 m):")
    lines.append("")
    lines.append("| quantity | value |")
    lines.append("|---|---:|")
    lines.append(f"| analytic wetted area (m^2) | {_fmt(ph['area_gauss_m2'], 10)} |")
    lines.append(f"| in-repo trapezoid area (m^2) | {_fmt(ph['area_repo_trapezoid_m2'], 10)} |")
    lines.append(f"| frozen benchmark WSA (m^2) | {_fmt(ph['area_frozen_wsa_m2'], 6)} |")
    lines.append(f"| analytic vs frozen WSA (%) | {_fmt(ph['area_rel_diff_vs_frozen_wsa_pct'], 4)} |")
    lines.append(f"| analytic displacement (m^3) | {_fmt(ph['volume_gauss_m3'], 8)} |")
    lines.append(f"| Table 1 displacement (m^3) | {_fmt(ph['displacement_table1_m3'], 6)} |")
    lines.append(f"| analytic vs Table 1 displacement (%) | {_fmt(ph['displacement_rel_diff_vs_table1_pct'], 4)} |")
    lines.append(f"| analytic prismatic coefficient | {_fmt(ph['prismatic_coefficient'], 6)} |")
    lines.append(f"| Table 1 nominal Cb | {_fmt(ph['cb_nominal_table1'], 4)} |")
    lines.append(f"| analytic vs nominal Cb (%) | {_fmt(ph['cb_rel_diff_vs_nominal_pct'], 4)} |")
    lines.append(f"| L/D from the solver configuration | {_fmt(ph['l_over_d_solver'], 7)} |")
    lines.append(f"| L/D recorded in Table 1 | {_fmt(ph['l_over_d_recorded_table1'], 5)} |")
    lines.append(f"| L/D from L = 4.356 m, D = 0.508 m | {_fmt(ph['l_over_d_darpa_exact'], 7)} |")
    lines.append("")
    rc = audit["radius_convention"]
    lines.append("## 2. Radius convention")
    lines.append("")
    lines.append(
        "The solver builds the hull with `SuboffConfig.r_over_l`; the same module also "
        "carries the DARPA offset constants (`_SUBOFF_RMAX_FT`, `_SUBOFF_L_FT`)."
    )
    lines.append("")
    lines.append("| quantity | value |")
    lines.append("|---|---:|")
    lines.append(f"| r_over_l from the configuration | {_fmt(rc['r_over_l_config'], 9)} |")
    lines.append(f"| r_over_l from the DARPA constants | {_fmt(rc['r_over_l_darpa_constants'], 9)} |")
    lines.append(f"| radius inflation (%) | {_fmt(rc['radius_inflation_pct'], 4)} |")
    lines.append(f"| area inflation (%) | {_fmt(rc['area_rel_diff_pct'], 4)} |")
    lines.append(f"| volume inflation (%) | {_fmt(rc['volume_rel_diff_pct'], 4)} |")
    lines.append(f"| induced C_T bias (%) | {_fmt(rc['ct_bias_pct'], 4)} |")
    lines.append("")
    lines.append("## 3. Voxel geometry per hull length (production mask, production placement)")
    lines.append("")
    lines.append(
        "| L (lu) | D (cells) | cells | V_vox/V_an | A_face/A_an | A_face closed form | "
        "A_proj/A_an | rough RMS (lu) | rough RMS/D | tail cells | tail area frac |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in audit["voxel_ladder"]:
        lines.append(
            f"| {r['length_lu']:.0f} | {r['diameter_cells']:.3f} | {r['cells']} | "
            f"{r['volume_ratio']:.6f} | {r['area_face_ratio']:.6f} | "
            f"{r['area_face_ratio_closed_form']:.6f} | {r['area_proj_ratio']:.6f} | "
            f"{r['rough_rms_lu']:.4f} | {r['rough_rms_over_diameter']:.5f} | "
            f"{r['tail_cells']} | {r['tail_area_fraction_analytic']:.5f} |"
        )
    lines.append("")
    lines.append(
        "`A_face` counts axis-aligned solid-fluid faces; `A_proj` is the normal-corrected "
        "estimator `sum 1/||n||_1` (the raw area behind `bfl_surface_area_weights`)."
    )
    lines.append("")
    lines.append("Axial representation:")
    lines.append("")
    lines.append("| L (lu) | first solid x | last solid x | bow tip x | stern tip x | solid columns | tail columns solid / available |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for r in audit["voxel_ladder"]:
        lines.append(
            f"| {r['length_lu']:.0f} | {r['first_solid_x']} | {r['last_solid_x']} | "
            f"{r['bow_tip_x']:.3f} | {r['stern_tip_x']:.3f} | {r['solid_columns']} | "
            f"{r['tail_columns_solid']} / {r['tail_columns_available']} |"
        )
    lines.append("")
    if audit["phase_scan"]:
        lines.append("## 4. Axis-phase sensitivity")
        lines.append("")
        lines.append("| L (lu) | offset (cells) | cells | V_vox/V_an | A_face/A_an | A_proj/A_an |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for key, rows in audit["phase_scan"].items():
            for r in rows:
                lines.append(
                    f"| {r['length_lu']:.0f} | {r['phase_offset']:.2f} | {r['cells']} | "
                    f"{r['volume_ratio']:.6f} | {r['area_face_ratio']:.6f} | {r['area_proj_ratio']:.6f} |"
                )
        lines.append("")
    an2 = audit["anchor"]
    lines.append("## 5. Frozen-anchor recomputation (in-repo Table 14 transcription)")
    lines.append("")
    lines.append(
        f"Anchor: {an2['anchor_speed_knots']} kn, {an2['anchor_resistance_n']} N, "
        f"U = {_fmt(an2['speed_mps'], 8)} m/s, Re_L = {_fmt(an2['reynolds_length'], 7)} "
        f"(frozen {_fmt(an2['reynolds_frozen'], 7)}, diff {_fmt(an2['reynolds_rel_diff_pct'], 3)} %)."
    )
    lines.append("")
    lines.append("| area convention | area (m^2) | C_T_exp | rel to frozen 0.003142 (%) |")
    lines.append("|---|---:|---:|---:|")
    for c in an2["conventions"]:
        lines.append(
            f"| {c['convention']} | {_fmt(c['area_m2'], 8)} | {_fmt(c['ct_exp'], 8)} | "
            f"{_fmt(c['rel_to_frozen_pct'], 4)} |"
        )
    lines.append("")
    lines.append(
        f"Area implied by the frozen C_T_exp = {_fmt(an2['implied_area_m2_for_frozen_ct'], 8)} m^2 "
        f"({_fmt(an2['implied_area_rel_to_5.998_pct'], 4)} % vs the declared 5.998 m^2)."
    )
    lines.append("")
    lines.append("Table 14 bare-hull ladder under both area conventions:")
    lines.append("")
    lines.append("| speed (kn) | R (N) | Re_L | C_T (frozen WSA) | C_T (analytic WSA) |")
    lines.append("|---:|---:|---:|---:|---:|")
    for row in an2["table14_bare_hull_ladder"]:
        lines.append(
            f"| {row['speed_knots']} | {row['resistance_n']} | {_fmt(row['reynolds'], 7)} | "
            f"{_fmt(row['ct_exp_frozen_wsa'], 8)} | {_fmt(row['ct_exp_analytic_wsa'], 8)} |"
        )
    lines.append("")
    lines.append("## 6. Preregistered blind predictions")
    lines.append("")
    lines.append("| id | statement | measured | threshold | confirmed |")
    lines.append("|---|---|---:|---|---:|")
    for v in audit["verdicts"]:
        lines.append(
            f"| {v['id']} | {v['statement']} | {_fmt(float(v['measured']), 6)} | "
            f"{v['threshold']} | {'yes' if v['confirmed'] else 'NO'} |"
        )
    lines.append("")
    lines.append("## 7. Scope and limits")
    lines.append("")
    lines.append(
        "- No solver step is executed; the audit covers the deterministic geometry and "
        "normalisation terms only. The conversion of the staircase roughness amplitude "
        "into a friction penalty needs a hydrodynamics model and belongs to the "
        "staircase-versus-smooth force ladder."
    )
    lines.append(
        "- The profile itself is taken as the reference: the audit verifies the quadrature "
        "and the voxelisation of the in-repo definition, not the transcription of the DARPA "
        "offset tables."
    )
    lines.append(
        "- Only the bare hull (AFF-1) is audited; sail and stern appendages are out of scope."
    )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, default=None, help="output JSON path")
    parser.add_argument("--markdown", type=Path, default=None, help="output markdown path")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="only the two coarsest lengths, no phase scan (smoke mode)",
    )
    args = parser.parse_args(argv)

    audit = run_audit(quick=args.quick)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(audit, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        write_markdown(audit, args.markdown)

    an = audit["analytic"]
    print(f"area_gauss={an['area_gauss_lu2']:.10f} repo={an['area_repo_trapezoid_lu2']:.10f}")
    print(f"rel_diff_gauss_vs_repo={an['rel_diff_gauss_vs_repo']:.3e}")
    print(f"closed_form_face_ratio={an['closed_form_face_ratio']:.6f}")
    for r in audit["voxel_ladder"]:
        print(
            f"L={r['length_lu']:.0f} cells={r['cells']} V={r['volume_ratio']:.6f} "
            f"Af={r['area_face_ratio']:.6f} Ap={r['area_proj_ratio']:.6f} "
            f"rms={r['rough_rms_lu']:.4f} tail={r['tail_cells']}"
        )
    for v in audit["verdicts"]:
        print(f"{v['id']}: confirmed={v['confirmed']} measured={float(v['measured']):.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
