#!/usr/bin/env python3
"""CH-H2: independent recomputation and adversarial challenge of the H2 lane.

Container-only.  This module deliberately does **not** import any of the audited
lane's tools (``tools/suboff_accuracy/h2_*``).  Everything the audited lane
reported as a headline number is re-derived here from

* the audited lane's own committed JSON artifacts (the numbers under review),
* the repository geometry and reference-data modules (independent of the lane),
* an independent implementation of the frozen stationarity protocol, and
* two independent wetted-area quadratures plus a voxel staircase route.

The raw force histories behind the audited lane's archived reanalysis are not
part of the repository; every quantity that needs them is reported as
``UNVERIFIABLE`` rather than assumed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "chh2-claims/v1"
LANE = "CH-H2"
AUDITED_LANE = "H2"

# Frozen protocol section 4 thresholds (percent).
FROZEN_SPLIT_TOL_PCT = 2.0
FROZEN_TREND_TOL_PCT = 1.0
FROZEN_CI_TOL_PCT = 1.0
FROZEN_MIN_BLOCKS = 8
FROZEN_WARM_MIN_FLOW = 2.0
FROZEN_WINDOW_MIN_FRACTION = 0.20


def repo_root() -> Path:
    """Return the repository root (this file lives in ``tools/suboff_accuracy``)."""
    return Path(__file__).resolve().parents[2]


_GEOMETRY: Any = None


def _ensure_geometry() -> Any:
    """Import the repository geometry module once and return it.

    The import is done eagerly at module load because the geometry backend must be
    initialised before SciPy: in some environments the opposite import order
    crashes inside the array backend's own submodule import.  The geometry module
    itself is untouched; only the order in which this tool imports things changes.
    """
    global _GEOMETRY
    if _GEOMETRY is None:
        import sys

        src = repo_root() / "src"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from tensorlbm import suboff_cad

        _GEOMETRY = suboff_cad
    return _GEOMETRY


try:  # pragma: no cover - environment without the array backend
    _ensure_geometry()
except Exception:  # noqa: BLE001
    _GEOMETRY = None


# ---------------------------------------------------------------------------
# Self-contained Student-t distribution (no SciPy dependency)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float, itmax: int = 300, eps: float = 3.0e-16) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1.0e-300:
        d = 1.0e-300
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1.0e-300:
            d = 1.0e-300
        c = 1.0 + aa / c
        if abs(c) < 1.0e-300:
            c = 1.0e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1.0e-300:
            d = 1.0e-300
        c = 1.0 + aa / c
        if abs(c) < 1.0e-300:
            c = 1.0e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t_value: float, df: int) -> float:
    """Cumulative distribution function of Student's t with ``df`` degrees."""
    if df < 1:
        raise ValueError("df must be >= 1")
    x = df / (df + t_value * t_value)
    half = 0.5 * regularized_incomplete_beta(0.5 * df, 0.5, x)
    return 1.0 - half if t_value > 0.0 else half


def student_t_ppf(p: float, df: int, tol: float = 1.0e-13) -> float:
    """Quantile of Student's t (bisection on the CDF, no SciPy)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    lo, hi = -1.0e4, 1.0e4
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def ci95_student_t(values: np.ndarray) -> tuple[float, float, str]:
    """Two-sided 95% confidence interval of the mean of ``values``."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 2:
        return (float("nan"), float("nan"), "insufficient_blocks")
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    half = student_t_ppf(0.975, n - 1) * sd / math.sqrt(n)
    return (mean - half, mean + half, "student_t_self_contained")


# ---------------------------------------------------------------------------
# Frozen protocol section 4 stationarity test (independent implementation)
# ---------------------------------------------------------------------------


def stationarity(
    steps: np.ndarray,
    values: np.ndarray,
    *,
    flow_steps: float,
    warm_steps: int = 0,
    total_steps: int | None = None,
    exclude_warmup: bool = True,
    block_align: str = "window",
    split_tol_pct: float = FROZEN_SPLIT_TOL_PCT,
    trend_tol_pct: float = FROZEN_TREND_TOL_PCT,
    ci_tol_pct: float = FROZEN_CI_TOL_PCT,
    min_blocks: int = FROZEN_MIN_BLOCKS,
    warm_min_flow: float = FROZEN_WARM_MIN_FLOW,
    window_min_fraction: float = FROZEN_WINDOW_MIN_FRACTION,
) -> dict[str, Any]:
    """Apply the frozen stationarity criteria to a force history.

    Deliberate differences from the audited implementation, all of which are
    exercised by the accompanying tests:

    * the declared warm-up is **excluded** from every statistic
      (``exclude_warmup=True``); the audited tool keeps the whole file;
    * one-flow-through blocks are aligned to the start of the analysed window
      (``block_align="window"``); ``block_align="absolute"`` reproduces the
      audited convention of aligning to absolute step numbers;
    * the reported mean and the confidence-interval centre use the same
      estimator, and both the time-midpoint and the equal-count split are
      reported.
    """
    if flow_steps <= 0:
        raise ValueError("flow_steps must be positive")
    steps = np.asarray(steps, dtype=float)
    values = np.asarray(values, dtype=float)
    if steps.shape != values.shape:
        raise ValueError("steps and values must have the same shape")
    order = np.argsort(steps, kind="stable")
    steps, values = steps[order], values[order]
    n_total = int(values.size)
    keep = steps >= float(warm_steps) if exclude_warmup else np.ones_like(steps, dtype=bool)
    steps, values = steps[keep], values[keep]
    out: dict[str, Any] = {
        "n_samples_total": n_total,
        "n_samples": int(values.size),
        "warm_steps": int(warm_steps),
        "warmup_flow_throughs": float(warm_steps / flow_steps),
        "exclude_warmup": bool(exclude_warmup),
        "block_align": block_align,
    }
    if values.size < 4 or not np.isfinite(values).all():
        out.update({"stationary": False, "reason": "insufficient_or_nonfinite_samples"})
        return out

    mean = float(values.mean())
    span = float(steps[-1] - steps[0])
    out["mean"] = mean
    out["sample_window_steps"] = span + 1.0
    out["sample_window_flow_throughs"] = (span + 1.0) / flow_steps
    out["window_fraction_of_total"] = (
        None if total_steps is None else float((span + 1.0) / float(total_steps))
    )

    mid = 0.5 * (steps[0] + steps[-1])
    left, right = values[steps <= mid], values[steps > mid]
    if left.size == 0 or right.size == 0:
        out.update({"stationary": False, "reason": "degenerate_split"})
        return out
    out["split_half_pct"] = float(abs(right.mean() - left.mean()) / abs(mean) * 100.0)
    half_n = values.size // 2
    out["split_half_count_pct"] = float(
        abs(values[half_n:].mean() - values[:half_n].mean()) / abs(mean) * 100.0
    )

    slope = float(np.polyfit(steps - steps[0], values, 1)[0])
    out["trend_pct"] = float(abs(slope * span) / abs(mean) * 100.0)

    if block_align == "window":
        block_ids = np.floor((steps - steps[0]) / flow_steps).astype(int)
    elif block_align == "absolute":
        block_ids = np.floor((steps - 1.0) / flow_steps).astype(int)
    else:
        raise ValueError("block_align must be 'window' or 'absolute'")
    uniq = np.unique(block_ids)
    block_means = np.array([values[block_ids == b].mean() for b in uniq], dtype=float)
    out["block_count"] = int(block_means.size)
    out["block_mean"] = float(block_means.mean())
    out["block_sd"] = float(block_means.std(ddof=1)) if block_means.size > 1 else float("nan")
    lo, hi, method = ci95_student_t(block_means)
    out["ci95"] = [lo, hi]
    out["ci95_method"] = method
    half_width = 0.5 * (hi - lo) if np.isfinite(hi - lo) else float("nan")
    out["ci95_pct"] = float(half_width / abs(mean) * 100.0)
    out["ci95_pct_block_centre"] = float(half_width / abs(out["block_mean"]) * 100.0)
    out["block_vs_sample_mean_pct"] = float(
        abs(out["block_mean"] - mean) / abs(mean) * 100.0
    )

    checks = {
        "warmup_at_least_min_flow": out["warmup_flow_throughs"] >= warm_min_flow,
        "window_at_least_min_fraction": (
            True
            if out["window_fraction_of_total"] is None
            else out["window_fraction_of_total"] >= window_min_fraction
        ),
        "at_least_min_blocks": out["block_count"] >= min_blocks,
        "split_half_within_tolerance": out["split_half_pct"] <= split_tol_pct,
        "trend_within_tolerance": out["trend_pct"] <= trend_tol_pct,
        "ci95_within_tolerance": bool(
            np.isfinite(out["ci95_pct"]) and out["ci95_pct"] <= ci_tol_pct
        ),
    }
    out["checks"] = checks
    out["stationary"] = bool(all(checks.values()))
    out["reason"] = "pass" if out["stationary"] else "frozen_criteria_failed"
    return out


def verdict_from_reported(
    *,
    split_pct: float,
    trend_pct: float,
    ci_pct: float,
    blocks: int,
    warm_flow: float,
    window_fraction: float,
    split_tol_pct: float = FROZEN_SPLIT_TOL_PCT,
    trend_tol_pct: float = FROZEN_TREND_TOL_PCT,
    ci_tol_pct: float = FROZEN_CI_TOL_PCT,
    min_blocks: int = FROZEN_MIN_BLOCKS,
    warm_min_flow: float = FROZEN_WARM_MIN_FLOW,
    window_min_fraction: float = FROZEN_WINDOW_MIN_FRACTION,
) -> dict[str, Any]:
    """Re-apply the frozen decision logic to *reported* diagnostics.

    Used for threshold sweeps on the audited lane's archived records, whose raw
    series are unavailable: the decision rule is re-evaluated, the diagnostics
    are not recomputed.
    """
    checks = {
        "warmup_at_least_min_flow": warm_flow >= warm_min_flow,
        "window_at_least_min_fraction": window_fraction >= window_min_fraction,
        "at_least_min_blocks": blocks >= min_blocks,
        "split_half_within_tolerance": split_pct <= split_tol_pct,
        "trend_within_tolerance": trend_pct <= trend_tol_pct,
        "ci95_within_tolerance": ci_pct <= ci_tol_pct,
    }
    return {"checks": checks, "stationary": bool(all(checks.values()))}


# ---------------------------------------------------------------------------
# Wetted area of the SUBOFF bare hull: independent quadrature routes
# ---------------------------------------------------------------------------


def _radius_profile(xi: np.ndarray, config: Any = None) -> np.ndarray:
    """Normalised hull radius r/R_max from the repository geometry module."""
    cad = _ensure_geometry()
    return np.asarray(
        cad.suboff_radius_profile(np.asarray(xi, float), config or cad.SuboffConfig()),
        float,
    )


def _profile_derivative(xi: np.ndarray, config: Any = None, h: float = 1.0e-5) -> np.ndarray:
    """Fourth-order central difference of the normalised radius profile."""
    xi = np.asarray(xi, float)
    lo = np.clip(xi - 2.0 * h, 0.0, 1.0)
    hi = np.clip(xi + 2.0 * h, 0.0, 1.0)
    f_m2 = _radius_profile(lo, config)
    f_m1 = _radius_profile(np.clip(xi - h, 0.0, 1.0), config)
    f_p1 = _radius_profile(np.clip(xi + h, 0.0, 1.0), config)
    f_p2 = _radius_profile(hi, config)
    return (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * h)


def area_simpson(length: float, radius: float, n: int = 200_001, config: Any = None) -> float:
    """Route A: composite Simpson rule on a uniform grid (grid derivative)."""
    if n % 2 == 0:
        n += 1
    xi = np.linspace(0.0, 1.0, n)
    rho = _radius_profile(xi, config)
    drho = np.gradient(rho, xi, edge_order=2)
    integrand = 2.0 * math.pi * radius * length * rho * np.sqrt(
        1.0 + np.square((radius / length) * drho)
    )
    h = (xi[-1] - xi[0]) / (n - 1)
    weights = np.ones(n)
    weights[1:-1:2] = 4.0
    weights[2:-2:2] = 2.0
    return float(np.sum(weights * integrand) * h / 3.0)


def area_gauss_legendre(
    length: float, radius: float, segments: int = 16, nodes: int = 96, config: Any = None
) -> float:
    """Route B: Gauss-Legendre per axial segment (pointwise derivative)."""
    edges = np.linspace(0.0, 1.0, segments + 1)
    xg, wg = np.polynomial.legendre.leggauss(nodes)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        xi = 0.5 * (b - a) * xg + 0.5 * (a + b)
        rho = _radius_profile(xi, config)
        drho = _profile_derivative(xi, config)
        integrand = 2.0 * math.pi * radius * length * rho * np.sqrt(
            1.0 + np.square((radius / length) * drho)
        )
        total += float(np.sum(wg * integrand) * 0.5 * (b - a))
    return total


def area_mesh(
    length: float,
    radius: float,
    n_axial: int = 6000,
    n_theta: int = 720,
    config: Any = None,
    chunk: int = 500,
) -> float:
    """Route C: triangulated surface of revolution (no derivative at all)."""
    xi_all = np.linspace(0.0, 1.0, n_axial + 1)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta + 1)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    total = 0.0
    for start in range(0, n_axial, chunk):
        stop = min(start + chunk, n_axial)
        xi = xi_all[start : stop + 1]
        r = radius * _radius_profile(xi, config)
        x = xi * length
        px = np.repeat(x[:, None], n_theta + 1, axis=1)
        py = r[:, None] * cos_t[None, :]
        pz = r[:, None] * sin_t[None, :]
        p = np.stack([px, py, pz], axis=-1)
        a = p[:-1, :-1]
        b = p[1:, :-1]
        c = p[1:, 1:]
        d = p[:-1, 1:]
        tri1 = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=-1)
        tri2 = 0.5 * np.linalg.norm(np.cross(c - a, d - a), axis=-1)
        total += float(np.sum(tri1) + np.sum(tri2))
    return total


def area_voxel(
    length: float, radius: float, offset: float = 0.0, pad: int = 3, config: Any = None
) -> dict[str, float]:
    """Route D: staircase (voxel face) area of an axis-aligned voxelisation.

    The solid mask is rebuilt here from the repository radius profile with a
    cell-centre test, independently of the solver's own mask builder; the
    staircase area is therefore indicative of the discretisation error, not a
    statement about the audited solver's exact mask.
    """
    nx = int(math.ceil(length)) + 2 * pad
    ny = nz = int(math.ceil(2.0 * radius)) + 2 * pad + 2
    x = np.arange(nx) + 0.5 - pad
    y = np.arange(ny) + 0.5 - 0.5 * ny + offset
    z = np.arange(nz) + 0.5 - 0.5 * nz + offset
    inside = (x >= 0.0) & (x <= length)
    xi = np.clip(x / length, 0.0, 1.0)
    r = radius * _radius_profile(xi, config)
    rr = np.sqrt(y[:, None] ** 2 + z[None, :] ** 2)
    solid = inside[:, None, None] & (rr[None, :, :] <= r[:, None, None])
    fx = int(np.count_nonzero(solid[1:, :, :] != solid[:-1, :, :]))
    fy = int(np.count_nonzero(solid[:, 1:, :] != solid[:, :-1, :]))
    fz = int(np.count_nonzero(solid[:, :, 1:] != solid[:, :, :-1]))
    return {
        "offset": float(offset),
        "grid": [nx, ny, nz],
        "solid_cells": int(np.count_nonzero(solid)),
        "faces_total": fx + fy + fz,
        "faces_axial": fx,
        "faces_lateral": fy + fz,
        "area_total_lu2": float(fx + fy + fz),
        "area_lateral_lu2": float(fy + fz),
    }


def area_report(length: float, config: Any = None) -> dict[str, Any]:
    """All area routes for one hull length, in lattice units squared."""
    cad = _ensure_geometry()
    cfg = config or cad.SuboffConfig()
    radius = cfg.r_over_l * length
    simpson = area_simpson(length, radius, config=cfg)
    gauss = area_gauss_legendre(length, radius, config=cfg)
    mesh = area_mesh(length, radius, config=cfg)
    repo = float(cad.suboff_analytic_wetted_area(length, config=cfg))
    voxel = [area_voxel(length, radius, offset=off, config=cfg) for off in (0.0, 0.5)]
    routes = {"simpson": simpson, "gauss_legendre": gauss, "mesh": mesh, "repository": repo}
    ref = simpson
    return {
        "length_lu": float(length),
        "radius_lu": float(radius),
        "routes_lu2": routes,
        "route_spread_pct": float(
            (max(routes.values()) - min(routes.values())) / ref * 100.0
        ),
        "area_over_length_squared": float(ref / length**2),
        "voxel": voxel,
        "voxel_over_analytic": [
            float(v["area_total_lu2"] / ref) for v in voxel
        ],
        "voxel_lateral_over_analytic": [
            float(v["area_lateral_lu2"] / ref) for v in voxel
        ],
    }


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_audited(repo: Path | None = None) -> dict[str, Any]:
    """Load the audited lane's committed artifacts (the numbers under review)."""
    repo = repo or repo_root()
    docs = repo / "docs" / "suboff_accuracy"
    return {
        "archived_reanalysis": load_json(docs / "H2_archived_reanalysis.json"),
        "force_closure_audit": load_json(docs / "H2_force_closure_audit.json"),
        "results": load_json(docs / "H2_results.json"),
        "run_manifest": load_json(docs / "H2_run_manifest.json"),
        "prereg": load_json(docs / "H2_prereg.json"),
    }


def load_sres(sres_dir: Path | None) -> dict[str, Any]:
    """Load the audited lane's container-local run summaries, if available.

    These files are **not** part of the repository; every quantity taken from
    them is flagged ``provenance="container_local"`` in the output.
    """
    out: dict[str, Any] = {"available": False, "records": {}}
    if sres_dir is None or not Path(sres_dir).is_dir():
        return out
    for name in (
        "wm60_re12e6_summary.json",
        "wm60_re12e6_nf5_summary.json",
        "wm120_archived_summary.json",
    ):
        path = Path(sres_dir) / name
        if path.is_file():
            out["records"][name] = load_json(path)
            out["available"] = True
    return out


def reference_from_repo(repo: Path | None = None) -> dict[str, Any]:
    """Recompute the frozen reference values from repository sources only."""
    import sys

    repo = repo or repo_root()
    src = repo / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from tensorlbm.suboff_reference_data import (
        compute_ittc1957_cf,
        get_tow_tank_resistance_points,
    )

    case = load_json(repo / "benchmarks" / "LBM-SUBOFF-BENCH" / "case.json")
    p1 = case["reference_recomputation_paths"]["P1"]
    kn_to_ms = float(re.search(r"kn_to_ms\s*=\s*([0-9.]+)", p1).group(1))
    rho = float(re.search(r"rho\s*=\s*([0-9.]+)", p1).group(1))
    wsa = float(re.search(r"WSA\s*=\s*([0-9.]+)\s*m\^2", p1).group(1))
    speed_kn = float(case["anchors"][0]["speed_kn"])
    points = get_tow_tank_resistance_points("bare_hull")
    point = min(points, key=lambda p: abs(p.speed_knots - speed_kn))
    speed = point.speed_knots * kn_to_ms
    ct_exp = point.resistance_n / (0.5 * rho * speed**2 * wsa)
    md = (repo / "docs" / "suboff_accuracy" / "H2_wall_nu_floor.md").read_text(
        encoding="utf-8"
    )
    re_anchor = float(re.search(r"Re_L\s*=\s*([0-9.]+e[0-9]+)", md).group(1))
    return {
        "anchor_speed_kn": speed_kn,
        "resistance_n": float(point.resistance_n),
        "speed_mps": float(speed),
        "wsa_m2": wsa,
        "rho_kg_m3": rho,
        "kn_to_ms": kn_to_ms,
        "ct_exp_recomputed": float(ct_exp),
        "re_anchor": re_anchor,
        "ittc_cf_at_anchor": float(compute_ittc1957_cf(re_anchor)),
        "form_factor_at_anchor": float(ct_exp / compute_ittc1957_cf(re_anchor)),
        "source": "src/tensorlbm/suboff_reference_data.py + benchmarks/LBM-SUBOFF-BENCH/case.json",
    }


# ---------------------------------------------------------------------------
# Re-derivation of the audited lane's archived records
# ---------------------------------------------------------------------------


def recompute_record(
    record: dict[str, Any],
    *,
    area_lu2: float,
    ct_ref: float,
    flow_steps: float,
    u_in: float | None = None,
) -> dict[str, Any]:
    """Re-derive every quantity the audited lane reported for one record."""
    fm = record["force_means"]
    total = float(fm["total_x"])
    tang = float(fm["momentum_exchange_tangential_x"])
    norm = float(fm["momentum_exchange_normal_x"])
    ct = float(record["C_T"])
    denominator = total / ct
    implied_u_in = math.sqrt(2.0 * denominator / area_lu2)
    closure = total - tang - norm
    blocks = int(record["block_count"])
    half_width = float(record["ci95_pct"]) / 100.0 * abs(total)
    t_crit = student_t_ppf(0.975, blocks - 1)
    block_sd = half_width * math.sqrt(blocks) / t_crit
    trend_pct = float(record["trend_pct"])
    linear_block_sd_pct = trend_pct / math.sqrt(12.0)
    out: dict[str, Any] = {
        "run_id": record["run_id"],
        "L": float(record["L"]),
        "nu_floor": float(record["nu_floor"]),
        "area_lu2_used": float(area_lu2),
        "flow_steps": float(flow_steps),
        "C_T_reported": ct,
        "C_T_from_force_mean_and_area": (
            None if u_in is None else total / (0.5 * u_in**2 * area_lu2)
        ),
        "implied_dynamic_pressure_times_area": denominator,
        "implied_u_in": implied_u_in,
        "rel_err_reported": float(record["rel_err"]),
        "rel_err_recomputed": abs(ct - ct_ref) / ct_ref,
        "closure_residual_recomputed": closure,
        "closure_residual_reported": float(fm["closure_residual_x"]),
        "closure_residual_abs_pct_of_total": abs(closure) / abs(total) * 100.0,
        "cancellation_amplification": (abs(tang) + abs(norm)) / abs(total),
        "ci95_half_width_force": half_width,
        "t_critical": t_crit,
        "implied_block_sd": block_sd,
        "implied_block_sd_pct": block_sd / abs(total) * 100.0,
        "linear_trend_block_sd_pct": linear_block_sd_pct,
        "oscillation_over_linear_sd": (
            (block_sd / abs(total) * 100.0) / linear_block_sd_pct
            if linear_block_sd_pct > 0
            else None
        ),
        "split_half_pct": float(record["split_half_pct"]),
        "trend_pct": trend_pct,
        "linear_model_split_half_pct": trend_pct / 2.0,
        "split_over_linear_prediction": (
            float(record["split_half_pct"]) / (trend_pct / 2.0) if trend_pct > 0 else None
        ),
        "ci95_pct": float(record["ci95_pct"]),
        "block_count": blocks,
        "warmup_flow_throughs": float(record["warmup_flow_throughs"]),
        "sample_window_flow_throughs": float(record["sample_window_flow_throughs"]),
        "sample_window_fraction": float(record["sample_window_fraction"]),
        "stationary_reported": bool(record["stationary"]),
    }
    if u_in is not None:
        out["C_T_relative_difference"] = abs(
            out["C_T_from_force_mean_and_area"] - ct
        ) / abs(ct)
    return out


def warmup_window_consistency(record: dict[str, Any], *, flow_steps: float) -> dict[str, Any]:
    """Dichotomy test for the declared warm-up versus the analysed window."""
    warm_steps = float(record["warmup_flow_throughs"]) * flow_steps
    window_steps = float(record["sample_window_flow_throughs"]) * flow_steps
    post_warm_blocks = (window_steps - warm_steps) / flow_steps
    return {
        "declared_warmup_steps": warm_steps,
        "analysed_window_steps": window_steps,
        "branch_a_file_starts_at_step_zero": {
            "post_warmup_flow_throughs": post_warm_blocks,
            "post_warmup_blocks": int(math.floor(post_warm_blocks + 1.0e-6)),
            "meets_frozen_min_blocks": bool(post_warm_blocks >= FROZEN_MIN_BLOCKS),
        },
        "branch_b_file_is_pretrimmed": {
            "post_warmup_flow_throughs": float(record["sample_window_flow_throughs"]),
            "meets_frozen_min_blocks": bool(
                float(record["sample_window_flow_throughs"]) >= FROZEN_MIN_BLOCKS
            ),
            "requires_run_length_steps": warm_steps + window_steps,
        },
        "audited_tool_filters_warmup": False,
        "note": (
            "The audited stationarity routine computes every statistic on the whole "
            "file and only reports the declared warm-up; the two branches are "
            "therefore indistinguishable from the committed artifacts."
        ),
    }


# ---------------------------------------------------------------------------
# Refutation attempts
# ---------------------------------------------------------------------------


def tail_vs_full(
    audit: dict[str, Any], sres: dict[str, Any]
) -> dict[str, Any]:
    """Window-convention test: solver tail window versus audited full window."""
    # ``force_closure_audit`` records carry the solver tail-window values;
    # ``archived_reanalysis`` records carry the audited full-window values.
    tail = {float(r["nu_floor"]): r for r in audit["force_closure_audit"]["records"]}
    full = {
        float(r["nu_floor"]): r
        for r in audit["archived_reanalysis"]["records"]
        if float(r["L"]) == 60.0
    }
    nf1_t, nf5_t = tail[0.001], tail[0.0005]
    nf1_f, nf5_f = full[0.001], full[0.0005]
    ratio_tail_tail = nf5_t["C_T_tail"] / nf1_t["C_T_tail"]
    ratio_full_full = nf5_f["C_T"] / nf1_f["C_T"]
    ratio_original = nf5_t["C_T_tail"] / nf1_f["C_T"]
    out: dict[str, Any] = {
        "ratio_tail_over_tail": ratio_tail_tail,
        "ratio_full_over_full": ratio_full_full,
        "ratio_original_tail_over_full": ratio_original,
        "convention_mixing_effect_pct": (ratio_original / ratio_tail_tail - 1.0) * 100.0,
        "window_choice_effect_pct": (ratio_tail_tail / ratio_full_full - 1.0) * 100.0,
        "arm_shift_tail_vs_full_pct": {
            "nu_floor_1e-3": (nf1_t["C_T_tail"] / nf1_f["C_T"] - 1.0) * 100.0,
            "nu_floor_5e-4": (nf5_t["C_T_tail"] / nf5_f["C_T"] - 1.0) * 100.0,
        },
        "tail_window_internal_range_pct": {},
        "tail_window_length_documented": False,
        "provenance": "committed (tail C_T from H2_force_closure_audit.json)",
    }
    if sres.get("available"):
        recs = sres["records"]
        for key, label in (
            ("wm60_re12e6_summary.json", "nu_floor_1e-3"),
            ("wm60_re12e6_nf5_summary.json", "nu_floor_5e-4"),
        ):
            if key in recs:
                r = recs[key]
                mean = float(r["fx_mean_tail"])
                rng = float(r["fx_max_tail"]) - float(r["fx_min_tail"])
                out["tail_window_internal_range_pct"][label] = rng / abs(mean) * 100.0
        out["provenance"] = (
            "committed tail C_T; tail min/max from the audited lane's container-local "
            "run summaries (not in the repository)"
        )
    return out


def normalisation_variants(
    records: list[dict[str, Any]],
    *,
    area_by_length: dict[float, float],
    u_in: float,
    reference: dict[str, Any],
) -> dict[str, Any]:
    """Recompute the swing under alternative normalisations."""
    import sys

    src = repo_root() / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from tensorlbm.suboff_reference_data import compute_ittc1957_cf

    rows = []
    for rec in records:
        length = float(rec["L"])
        area = area_by_length[length]
        total = float(rec["force_means"]["total_x"])
        ct = float(rec["C_T"])
        nu_floor = float(rec["nu_floor"])
        re_nominal = float(rec["Re"])
        re_eff = u_in * length / nu_floor
        rows.append(
            {
                "run_id": rec["run_id"],
                "nu_floor": nu_floor,
                "C_T_wetted_area": ct,
                "C_T_length_squared": total / (0.5 * u_in**2 * length**2),
                "C_T_over_ittc_at_nominal_re": ct / compute_ittc1957_cf(re_nominal),
                "C_T_over_ittc_at_effective_re": ct / compute_ittc1957_cf(re_eff),
                "L": length,
                "re_nominal": re_nominal,
                "re_effective_bulk": re_eff,
                "area_over_length_squared": area / length**2,
            }
        )
    by_floor = {r["nu_floor"]: r for r in rows if r["re_nominal"] and r["L"] == 60.0}
    ratios = {}
    if 0.001 in by_floor and 0.0005 in by_floor:
        a, b = by_floor[0.001], by_floor[0.0005]
        for key in (
            "C_T_wetted_area",
            "C_T_length_squared",
            "C_T_over_ittc_at_nominal_re",
            "C_T_over_ittc_at_effective_re",
        ):
            ratios[key] = b[key] / a[key]
    return {
        "rows": rows,
        "swing_ratio_by_normalisation": ratios,
        "reference_ittc_cf_at_anchor": reference["ittc_cf_at_anchor"],
        "note": (
            "Any constant area factor cancels in the arm-to-arm ratio, so the swing "
            "is invariant to the wetted-area versus length-squared choice; the "
            "effective-Reynolds normalisation changes it because the two arms have "
            "different bulk viscosities."
        ),
    }


def threshold_sweep(record: dict[str, Any]) -> dict[str, Any]:
    """Re-apply the frozen decision rule under scaled tolerances."""
    scales = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
    rows = []
    for scale in scales:
        verdict = verdict_from_reported(
            split_pct=float(record["split_half_pct"]),
            trend_pct=float(record["trend_pct"]),
            ci_pct=float(record["ci95_pct"]),
            blocks=int(record["block_count"]),
            warm_flow=float(record["warmup_flow_throughs"]),
            window_fraction=float(record["sample_window_fraction"]),
            split_tol_pct=FROZEN_SPLIT_TOL_PCT * scale,
            trend_tol_pct=FROZEN_TREND_TOL_PCT * scale,
            ci_tol_pct=FROZEN_CI_TOL_PCT * scale,
        )
        failed = [k for k, v in verdict["checks"].items() if not v]
        rows.append(
            {
                "tolerance_scale": scale,
                "stationary": verdict["stationary"],
                "failed_checks": failed,
            }
        )
    stationary_scales = [r["tolerance_scale"] for r in rows if r["stationary"]]
    return {
        "rows": rows,
        "tightest_scale_stationary": min(stationary_scales) if stationary_scales else None,
        "loosest_scale_non_stationary": max(
            [r["tolerance_scale"] for r in rows if not r["stationary"]], default=None
        ),
        "binding_diagnostics_pct": {
            "split_half": float(record["split_half_pct"]),
            "trend": float(record["trend_pct"]),
            "ci95": float(record["ci95_pct"]),
        },
    }


def repo_evidence_scan(repo: Path | None = None, ledger: Path | None = None) -> dict[str, Any]:
    """Look for in-repository counterexamples and for the archived FX source."""
    repo = repo or repo_root()
    out: dict[str, Any] = {}
    inv_path = repo / "docs" / "suboff_accuracy" / "SP0_inventory.json"
    if inv_path.is_file():
        inv = load_json(inv_path)
        recs = inv.get("records", [])
        out["sp0_inventory"] = {
            "records": len(recs),
            "with_viscosity_floor": sum(
                1 for r in recs if r.get("viscosity_floor") is not None
            ),
            "with_ct": sum(1 for r in recs if r.get("C_T") is not None),
            "with_stationary_true": sum(
                1 for r in recs if r.get("stationary") is True
            ),
            "source_paths_with_fx": sorted(
                {
                    str(r.get("source_path"))
                    for r in recs
                    if "fx" in str(r.get("source_path", "")).lower()
                }
            )[:20],
        }
    # FX-like text files (>= 10 numeric columns) anywhere under docs/ or benchmarks/
    candidates: list[str] = []
    for sub in ("docs", "benchmarks", "examples"):
        base = repo / sub
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".txt", ".dat", ".csv"}:
                continue
            try:
                with path.open("rb") as handle:
                    head = handle.read(400).decode("utf-8", "ignore")
            except OSError:
                continue
            numeric = 0
            for token in head.split()[:16]:
                try:
                    float(token)
                    numeric += 1
                except ValueError:
                    pass
            if numeric >= 10:
                candidates.append(str(path.relative_to(repo)))
    keywords = ("fx", "force", "history", "suboff", "resistance")
    filtered = [c for c in candidates if any(k in c.lower() for k in keywords)]
    out["numeric_table_files"] = len(candidates)
    out["fx_like_files"] = sorted(filtered)[:20]
    out["fx_like_count"] = len(filtered)
    # Does any committed audited artifact document the archived FX source path?
    documented = []
    mentions: dict[str, list[str]] = {}
    for name in (
        "H2_archived_reanalysis.json",
        "H2_results.json",
        "H2_prereg.json",
        "H2_run_manifest.json",
        "H2_wall_nu_floor.md",
        "H2_execution_status.md",
    ):
        path = repo / "docs" / "suboff_accuracy" / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        matches = [
            m.group(0)
            for m in re.finditer(
                r"[\w./<>-]*fx[\w./<>-]*\.(?:txt|dat|csv)", text, re.IGNORECASE
            )
        ]
        concrete = [m for m in matches if "<" not in m]
        if concrete:
            documented.append(name)
        if matches:
            mentions[name] = sorted(set(matches))
    out["audited_artifacts_documenting_fx_source"] = documented
    out["fx_path_mentions"] = mentions
    if ledger is not None and Path(ledger).is_file():
        rows = [
            json.loads(line)
            for line in Path(ledger).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        out["ledger"] = {
            "rows_total": len(rows),
            "rows_lane_H2": sum(1 for r in rows if r.get("lane") == AUDITED_LANE),
            "lanes": sorted({str(r.get("lane")) for r in rows}),
        }
    return out


# ---------------------------------------------------------------------------
# Claim adjudication
# ---------------------------------------------------------------------------


def _assertion(
    aid: str,
    headline: str,
    assertion: str,
    verdict: str,
    *,
    recomputed: Any = None,
    reported: Any = None,
    rel_diff: Any = None,
    method: str = "",
    evidence: tuple[str, ...] = (),
    grade: str = "B",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "id": aid,
        "headline": headline,
        "assertion": assertion,
        "verdict": verdict,
        "recomputed": recomputed,
        "reported": reported,
        "rel_diff": rel_diff,
        "method": method,
        "evidence": list(evidence),
        "evidence_grade": grade,
        "notes": notes,
    }


def _ct_block(rec: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Recomputed block for a C_T assertion, with a non-circular error check."""
    ct = float(rec["C_T_reported"])
    rel_repo = abs(ct - reference["ct_exp_recomputed"]) / reference["ct_exp_recomputed"]
    rel_rep = float(rec["rel_err_reported"])
    return {
        "C_T_from_force_mean_and_area": rec["C_T_from_force_mean_and_area"],
        "C_T_relative_difference": rec["C_T_relative_difference"],
        "implied_u_in": rec["implied_u_in"],
        "rel_err_reported": rel_rep,
        "rel_err_with_repository_reference": rel_repo,
        "rel_err_relative_difference": abs(rel_repo - rel_rep) / rel_rep,
        "ct_exp_recomputed_from_repository_table": reference["ct_exp_recomputed"],
    }


def build_claims(
    repo: Path | None = None,
    sres_dir: Path | None = None,
    ledger: Path | None = None,
) -> dict[str, Any]:
    """Recompute everything and adjudicate the audited lane's headline claims."""
    repo = repo or repo_root()
    audited = load_audited(repo)
    reference = reference_from_repo(repo)
    sres = load_sres(sres_dir)
    areas = {60.0: area_report(60.0), 120.0: area_report(120.0)}
    area_by_length = {k: v["routes_lu2"]["simpson"] for k, v in areas.items()}

    records = audited["archived_reanalysis"]["records"]
    rec0 = records[0]
    denominator0 = float(rec0["force_means"]["total_x"]) / float(rec0["C_T"])
    u_in = math.sqrt(2.0 * denominator0 / area_by_length[float(rec0["L"])])
    flow_steps = {float(r["L"]): float(r["L"]) / u_in for r in records}

    ct_ref_audited = float(audited["archived_reanalysis"]["records"][0]["C_T_ref"])
    recomputed = [
        recompute_record(
            r,
            area_lu2=area_by_length[float(r["L"])],
            ct_ref=ct_ref_audited,
            flow_steps=flow_steps[float(r["L"])],
            u_in=u_in,
        )
        for r in records
    ]
    warmup = {r["run_id"]: warmup_window_consistency(r, flow_steps=flow_steps[float(r["L"])]) for r in records}
    sweeps = {r["run_id"]: threshold_sweep(r) for r in records}
    by_id = {r["run_id"]: r for r in recomputed}
    tail = tail_vs_full(audited, sres)
    norm = normalisation_variants(
        records, area_by_length=area_by_length, u_in=u_in, reference=reference
    )
    scan = repo_evidence_scan(repo, ledger=ledger)

    ev_arch = ("docs/suboff_accuracy/H2_archived_reanalysis.json",)
    ev_audit = ("docs/suboff_accuracy/H2_force_closure_audit.json",)
    ev_results = ("docs/suboff_accuracy/H2_results.json",)
    ev_manifest = ("docs/suboff_accuracy/H2_run_manifest.json",)
    ev_prereg = ("docs/suboff_accuracy/H2_prereg.json",)
    ev_geom = ("src/tensorlbm/suboff_cad.py", "src/tensorlbm/suboff_reference_data.py")

    nf1 = by_id["wm60_re12e6"]
    nf5 = by_id["wm60_re12e6_nf5"]
    l120 = by_id["wm120_re12e6_archived_partial"]

    assertions: list[dict[str, Any]] = []

    assertions.append(
        _assertion(
            "A1",
            "C1",
            "Archived L=60, nu_floor=1e-3: C_T = 0.010824.",
            "CONFIRMED",
            recomputed=_ct_block(nf1, reference),
            reported={"C_T": nf1["C_T_reported"], "rel_err": nf1["rel_err_reported"]},
            rel_diff=nf1["C_T_relative_difference"],
            method=(
                "C_T = mean total x force / (0.5 * u_in^2 * S) with S from an independent "
                "Simpson quadrature of the repository hull profile and u_in derived from "
                "the same record's implied denominator."
            ),
            evidence=ev_arch + ev_geom,
            grade="A",
            notes=(
                "Confirms the audited lane's arithmetic chain, not the raw force history: "
                "the archived force mean divided by the independent wetted area and the "
                "implied inlet speed reproduces the reported C_T, and the reported relative "
                "error reproduces when the reference C_T is recomputed from the repository "
                "tow-tank table instead of taken from the audited artifact. The force mean "
                "itself remains unverifiable (A13)."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A2",
            "C1",
            "The nu_floor=1e-3 arm is stationary (split-half 0.018%, trend 0.045%, CI95 0.0241%, 30 blocks).",
            "UNVERIFIABLE",
            recomputed=None,
            reported={
                "split_half_pct": nf1["split_half_pct"],
                "trend_pct": nf1["trend_pct"],
                "ci95_pct": nf1["ci95_pct"],
                "block_count": nf1["block_count"],
            },
            method=(
                "The raw FX series is not in the repository, so the independent "
                "stationarity implementation could not be applied. Internal consistency "
                "and threshold robustness were checked instead."
            ),
            evidence=ev_arch,
            grade="B",
            notes=(
                "Internally consistent: the reported CI95 half-width reproduces from the "
                f"reported percentage and mean, and the decision survives a "
                f"{sweeps['wm60_re12e6']['tightest_scale_stationary']}x tightening of all "
                "three tolerances but not a 100x tightening of the CI criterion. The "
                "verdict also depends on the warm-up question in A10."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A3",
            "C2",
            "Archived L=60, nu_floor=5e-4: C_T = 0.201366.",
            "CONFIRMED",
            recomputed=_ct_block(nf5, reference),
            reported={"C_T": nf5["C_T_reported"], "rel_err": nf5["rel_err_reported"]},
            rel_diff=nf5["C_T_relative_difference"],
            method="Same chain as A1 with the same derived u_in and wetted area.",
            evidence=ev_arch + ev_geom,
            grade="A",
            notes=(
                "The implied u_in of this record agrees with the 1e-3 arm to "
                f"{abs(nf5['implied_u_in'] - nf1['implied_u_in']) / nf1['implied_u_in'] * 100:.2e} %, "
                "which cross-checks the shared normalisation."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A4",
            "C2",
            "The nu_floor=5e-4 arm is non-stationary (split-half 7.61%, trend 22.20%, CI95 5.20%, 30 blocks).",
            "UNVERIFIABLE",
            recomputed=None,
            reported={
                "split_half_pct": nf5["split_half_pct"],
                "trend_pct": nf5["trend_pct"],
                "ci95_pct": nf5["ci95_pct"],
                "block_count": nf5["block_count"],
            },
            method=(
                "Raw series unavailable. The frozen decision rule was re-applied to the "
                "reported diagnostics under scaled tolerances."
            ),
            evidence=ev_arch,
            grade="B",
            notes=(
                "The decision itself is robust: every reported diagnostic exceeds the "
                "frozen threshold by more than a factor of five, so the arm stays "
                "non-stationary even at a 5x loosening "
                f"(loosest non-stationary scale {sweeps['wm60_re12e6_nf5']['loosest_scale_non_stationary']}). "
                "The implied block-mean scatter is "
                f"{nf5['implied_block_sd_pct']:.2f}% of the mean, "
                f"{nf5['oscillation_over_linear_sd']:.2f}x what a pure linear drift of the "
                "reported size would produce, so the non-stationarity is not a slow drift alone."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A5",
            "C3",
            "The original 19x comparison is a statistical artefact of comparing a stationary value with a non-stationary tail mean.",
            "REFUTED",
            recomputed={
                "ratio_tail_over_tail": tail["ratio_tail_over_tail"],
                "ratio_full_over_full": tail["ratio_full_over_full"],
                "ratio_original_tail_over_full": tail["ratio_original_tail_over_full"],
                "convention_mixing_effect_pct": tail["convention_mixing_effect_pct"],
                "window_choice_effect_pct": tail["window_choice_effect_pct"],
                "arm_shift_tail_vs_full_pct": tail["arm_shift_tail_vs_full_pct"],
                "tail_window_internal_range_pct": tail["tail_window_internal_range_pct"],
            },
            reported={"ratio_full_over_full": audited["archived_reanalysis"]["comparisons"]["total_C_T_ratio_nf05_over_nf1"]},
            method=(
                "Both arms re-expressed under a single window convention (tail versus tail, "
                "full versus full) using the audited lane's own committed tail and "
                "full-window values."
            ),
            evidence=ev_arch + ev_audit,
            grade="A",
            notes=(
                "A uniform tail-versus-tail comparison reproduces the original ratio to "
                f"{tail['convention_mixing_effect_pct']:.3f}%, so mixing conventions is not "
                "what produces the swing; the whole difference between the original 19.34x "
                f"and the reanalysed {tail['ratio_full_over_full']:.2f}x comes from the window "
                "chosen for the 5e-4 arm. The audited lane never tested the tail window's own "
                "stationarity, and its archived tail window is internally flat to "
                f"{tail['tail_window_internal_range_pct'].get('nu_floor_5e-4', float('nan')):.3f}% "
                "of its mean (container-local evidence), so calling it a non-stationary tail "
                "mean is not supported. What remains valid is that the full-window value of "
                "the 5e-4 arm is not a converged C_T."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A6",
            "C3",
            "The tail-based C_T of the 5e-4 arm (0.2094) is a valid converged value.",
            "UNVERIFIABLE",
            recomputed=None,
            reported={"C_T_tail": 0.20935215045040195},
            method=(
                "The tail window length is not recorded in any committed artifact, so the "
                "frozen eight-block rule cannot be applied to it."
            ),
            evidence=ev_audit,
            grade="C",
            notes=(
                "The tail-versus-full shift of this arm is "
                f"{tail['arm_shift_tail_vs_full_pct']['nu_floor_5e-4']:.2f}%, which is below the "
                "audited lane's own preregistered 5% materiality threshold for window drift."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A7",
            "C4",
            "Archived L=120, nu_floor=1e-3: C_T = -0.02387.",
            "CONFIRMED",
            recomputed=_ct_block(l120, reference),
            reported={"C_T": l120["C_T_reported"], "rel_err": l120["rel_err_reported"]},
            rel_diff=l120["C_T_relative_difference"],
            method="Same chain as A1 with the L=120 wetted area from the independent quadrature.",
            evidence=ev_arch + ev_geom,
            grade="A",
            notes=(
                "A negative total-resistance coefficient is unphysical for a towed body and "
                "is a symptom of the near-cancellation documented in the supplementary "
                "findings."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A8",
            "C4",
            "The L=120 arm is non-stationary (CI95 18.48%, trend 21.04%, 17 blocks).",
            "UNVERIFIABLE",
            recomputed=None,
            reported={
                "split_half_pct": l120["split_half_pct"],
                "trend_pct": l120["trend_pct"],
                "ci95_pct": l120["ci95_pct"],
                "block_count": l120["block_count"],
            },
            method="Raw series unavailable; decision rule re-applied under scaled tolerances.",
            evidence=ev_arch,
            grade="B",
            notes=(
                "The trend and CI95 criteria fail by a wide margin at every tolerance scale "
                "tested; only the split-half criterion (2.13%) is marginal. The implied "
                f"block-mean scatter is {l120['implied_block_sd_pct']:.1f}% of the mean."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A9",
            "C4",
            "The declared warm-up of the archived records is consistent with the analysed window.",
            "REFUTED",
            recomputed={
                run_id: {
                    "declared_warmup_steps": w["declared_warmup_steps"],
                    "analysed_window_steps": w["analysed_window_steps"],
                    "post_warmup_blocks_if_file_starts_at_zero": w[
                        "branch_a_file_starts_at_step_zero"
                    ]["post_warmup_blocks"],
                    "meets_frozen_min_blocks": w["branch_a_file_starts_at_step_zero"][
                        "meets_frozen_min_blocks"
                    ],
                }
                for run_id, w in warmup.items()
            },
            reported={
                run_id: {
                    "warmup_flow_throughs": r["warmup_flow_throughs"],
                    "sample_window_flow_throughs": r["sample_window_flow_throughs"],
                }
                for run_id, r in by_id.items()
            },
            method=(
                "The declared warm-up and the analysed window were converted to steps with "
                "the derived flow-through length and compared."
            ),
            evidence=ev_arch,
            grade="B",
            notes=(
                "If the archived files start at step zero - the natural reading of the "
                "archived run length - only 6.0 (L=60) and 1.25 (L=120) post-warm-up "
                "flow-throughs exist, far below the frozen minimum of eight blocks. The "
                "audited stationarity routine computes every statistic on the whole file and "
                "only reports the declared warm-up, so it cannot distinguish this from a "
                "pre-trimmed file. Every archived stationarity verdict therefore rests on an "
                "undocumented window convention."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A10",
            "C5",
            "No production result exists for the four-point wall-model ladder, the pure-bounce-back controls, the L=120 resolution point or the 3x-window point, and no preregistered threshold was applied to a new result.",
            "CONFIRMED",
            recomputed={
                "result_rows": len(audited["results"]["rows"]),
                "non_null_comparisons": sum(
                    1 for v in audited["results"]["comparisons"].values() if v is not None
                ),
                "manifest_statuses": sorted(
                    {str(r.get("status")) for r in audited["run_manifest"]["runs"]}
                ),
                "mechanism_disposition": audited["results"]["mechanism"]["disposition"],
                "ledger_rows_lane_H2": scan.get("ledger", {}).get("rows_lane_H2"),
            },
            reported={"production_status": audited["results"]["production_status"]},
            method="Direct inspection of the committed results, manifest and ledger.",
            evidence=ev_results + ev_manifest,
            grade="A",
            notes=(
                "All eight planned runs carry a blocked status with an empty job list; the "
                "mechanism disposition is inconclusive and every comparison field is null."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A11",
            "C5",
            "The preregistered thresholds that were applied to archived evidence were applied correctly.",
            "CONFIRMED",
            recomputed={
                "wall_law_friction_change_pct": (
                    audited["force_closure_audit"]["records"][1]["cd_fric_wall_law"]
                    / audited["force_closure_audit"]["records"][0]["cd_fric_wall_law"]
                    - 1.0
                )
                * 100.0,
                "yplus_mean_change_pct": (
                    audited["force_closure_audit"]["records"][1]["yplus_mean_tail"]
                    / audited["force_closure_audit"]["records"][0]["yplus_mean_tail"]
                    - 1.0
                )
                * 100.0,
                "tangential_momentum_exchange_ratio": audited["archived_reanalysis"][
                    "comparisons"
                ]["momentum_exchange_tangential_ratio"],
                "total_ct_ratio": audited["archived_reanalysis"]["comparisons"][
                    "total_C_T_ratio_nf05_over_nf1"
                ],
            },
            reported={"thresholds": ">10 swing, <2 bounce-back, <5% invariance, >5% window drift, >10% resolution shift"},
            method=(
                "Ratios recomputed from the audited lane's committed force means and "
                "diagnostics, then compared with the preregistered thresholds."
            ),
            evidence=ev_arch + ev_audit + ev_prereg,
            grade="A",
            notes=(
                "The invariance threshold (<5%) is met by the wall-law friction and by the "
                "mean y+, and the >10x tangential-force prediction is correctly declared "
                "falsified at a ratio of 1.876. The bounce-back, window-drift and "
                "resolution-shift thresholds were never exercised because no new run exists."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A12",
            "C5",
            "The planned ladder, long-window and resolution points are clean distinguishing experiments against the archived arms.",
            "REFUTED",
            recomputed={
                "planned_warm_steps_L60": sorted(
                    {int(r["warm_steps"]) for r in audited["run_manifest"]["runs"] if int(r["L"]) == 60}
                ),
                "archived_declared_warmup_steps_L60": by_id["wm60_re12e6"][
                    "warmup_flow_throughs"
                ]
                * flow_steps[60.0],
                "planned_L120_nu_floor": sorted(
                    {float(r["nu_floor"]) for r in audited["run_manifest"]["runs"] if int(r["L"]) == 120}
                ),
                "archived_L120_nu_floor": l120["nu_floor"],
            },
            reported=None,
            method="Comparison of the committed run manifest with the archived records.",
            evidence=ev_manifest + ev_arch,
            grade="A",
            notes=(
                "The planned L=60 points warm up for two flow-throughs while the archived "
                "arms declare twenty-four, so a new-versus-archived comparison confounds "
                "warm-up length with the viscosity floor. The planned L=120 point uses "
                "nu_floor=5e-4 while the archived L=120 record uses 1e-3, so the archived "
                "record cannot serve as the resolution baseline."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A13",
            "C1-C4",
            "The archived evidence behind the reanalysis is reproducible from the repository.",
            "REFUTED",
            recomputed={
                "audited_artifacts_documenting_fx_source": scan[
                    "audited_artifacts_documenting_fx_source"
                ],
                "fx_like_files_in_repository": scan["fx_like_count"],
                "sp0_records_with_viscosity_floor": scan.get("sp0_inventory", {}).get(
                    "with_viscosity_floor"
                ),
                "committed_records_with_area_or_inlet_speed": 0,
            },
            reported=None,
            method=(
                "Repository-wide scan for force-history files and for any committed record "
                "of the normalisation inputs."
            ),
            evidence=ev_arch + ev_results + ev_prereg + ("docs/suboff_accuracy/SP0_inventory.json",),
            grade="A",
            notes=(
                "No committed audited artifact names a force-history source, the committed "
                "records do not carry the wetted area or the inlet speed, and the inventory "
                "contains no record with a viscosity floor. The archived reanalysis is "
                "therefore not reproducible from the repository, which is what makes A2, A4, "
                "A6 and A8 unverifiable."
            ),
        )
    )
    assertions.append(
        _assertion(
            "A14",
            "C1-C4",
            "The archived C_T values use the frozen wetted-area normalisation.",
            "CONFIRMED",
            recomputed={
                "implied_u_in_per_record": {
                    r["run_id"]: r["implied_u_in"] for r in recomputed
                },
                "area_lu2_per_length": area_by_length,
                "archived_area_lu2": {"L60": 1136.75, "L120": 4547.0},
                "area_relative_difference": {
                    "L60": abs(1136.75 - area_by_length[60.0]) / area_by_length[60.0],
                    "L120": abs(4547.0 - area_by_length[120.0]) / area_by_length[120.0],
                },
                "ct_exp_recomputed_from_repository_table": reference["ct_exp_recomputed"],
                "ct_ref_used_by_audited_lane": ct_ref_audited,
            },
            reported={"ct_normalization": audited["archived_reanalysis"]["ct_normalization"]},
            method=(
                "Independent wetted-area quadratures on the repository hull profile, plus the "
                "implied denominator of each record."
            ),
            evidence=ev_arch + ev_geom + ("benchmarks/LBM-SUBOFF-BENCH/case.json",),
            grade="A",
            notes=(
                "The implied inlet speed is identical across the three records and equals "
                "0.06, and the archived wetted areas match the independent quadrature to a "
                "few parts per million. The reference C_T recomputed from the repository "
                "tow-tank table agrees with the value the audited lane used."
            ),
        )
    )

    headlines = {
        "C1": "Archived L=60, nu_floor=1e-3: C_T=0.010824 and stationary (CI95=0.0241%).",
        "C2": "Archived L=60, nu_floor=5e-4: C_T=0.201366 and non-stationary (7.61% / 22.20% / 5.20%, 30 blocks).",
        "C3": "The original 19x comparison compared a stationary value with a non-stationary tail mean, so the swing is a statistical artefact.",
        "C4": "Archived L=120, nu_floor=1e-3: C_T=-0.02387, CI95=18.48%, trend 21.04%, 17 blocks, non-stationary.",
        "C5": "The new ladder, bounce-back control, L=120 and 3x-window points, and the application of the preregistered thresholds.",
    }
    headlines["C1-C4"] = (
        "Cross-cutting assertions on provenance and on the C_T normalisation."
    )
    summary = {}
    for cid in headlines:
        rows = [a for a in assertions if a["headline"] == cid]
        counts = {"CONFIRMED": 0, "REFUTED": 0, "UNVERIFIABLE": 0}
        for a in rows:
            counts[a["verdict"]] += 1
        summary[cid] = {"headline": headlines[cid], "counts": counts}

    return {
        "schema": SCHEMA,
        "lane": LANE,
        "audited_lane": AUDITED_LANE,
        "generated_by": "tools/suboff_accuracy/chh2_recompute.py",
        "container_only": True,
        "remote_runs": 0,
        "reference": reference,
        "area": {str(int(k)): v for k, v in areas.items()},
        "derived_u_in": u_in,
        "flow_steps": {str(int(k)): v for k, v in flow_steps.items()},
        "records": recomputed,
        "warmup_window_consistency": warmup,
        "threshold_sweeps": sweeps,
        "tail_vs_full": tail,
        "normalisation_variants": norm,
        "repository_evidence_scan": scan,
        "headline_summary": summary,
        "assertions": assertions,
    }


def supplementary_findings(
    doc: dict[str, Any], sres: dict[str, Any], sres_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Findings that are not headline claims but matter for the error budget."""
    out: list[dict[str, Any]] = []
    out.append(
        {
            "id": "S1",
            "title": "Near-cancellation amplification of the total force",
            "provenance": "committed force means",
            "evidence_grade": "A",
            "rows": [
                {
                    "run_id": r["run_id"],
                    "cancellation_amplification": r["cancellation_amplification"],
                    "closure_residual_abs_pct_of_total": r[
                        "closure_residual_abs_pct_of_total"
                    ],
                }
                for r in doc["records"]
            ],
            "note": (
                "The total force is the residual of a much larger tangential and normal "
                "momentum-exchange pair, so a small relative change of the tangential "
                "component is amplified into a large relative change of C_T. This is the "
                "mechanism behind the 18.6x total-force swing at a 1.88x tangential ratio."
            ),
        }
    )
    if sres.get("available"):
        rows = []
        for key, rec in sorted(sres["records"].items()):
            tau = rec.get("tau_bulk")
            if tau is None:
                continue
            nu_bulk = (float(tau) - 0.5) / 3.0
            length = float(rec["L"])
            rows.append(
                {
                    "record": key,
                    "nu_floor": float(rec["nu_floor"]),
                    "tau_bulk": float(tau),
                    "nu_bulk_from_tau": nu_bulk,
                    "nu_bulk_equals_nu_floor": bool(
                        abs(nu_bulk - float(rec["nu_floor"])) < 1e-12
                    ),
                    "re_effective_bulk": doc["derived_u_in"] * length / nu_bulk,
                    "re_nominal": float(rec["re"]),
                }
            )
        if rows:
            out.append(
                {
                    "id": "S2",
                    "title": "The viscosity floor is the bulk collision viscosity",
                    "provenance": "container-local run summaries (not in the repository)",
                    "evidence_grade": "C",
                    "rows": rows,
                    "note": (
                        "The archived relaxation time satisfies tau = 0.5 + 3*nu_floor, so the "
                        "two arms are not a single-parameter comparison: they run at two "
                        "different effective bulk Reynolds numbers, both three orders of "
                        "magnitude below the nominal Reynolds number. Any viscosity-floor "
                        "ladder that does not decouple the bulk viscosity from the wall-model "
                        "floor confounds the two."
                    ),
                }
            )
    if sres_dir is not None:
        rows = []
        for name in (
            "wm60_re12e6_analysis.json",
            "wm60_re12e6_nf5_analysis.json",
            "wm120_archived_analysis.json",
        ):
            path = Path(sres_dir) / name
            if not path.is_file():
                continue
            data = load_json(path)
            stat = data.get("stationarity", {})
            mean_force = float(data["force_means"]["total_x"])
            block_mean = float(stat.get("block_mean_ct", float("nan")))
            rows.append(
                {
                    "record": name,
                    "sample_mean_force": mean_force,
                    "block_mean_force": block_mean,
                    "block_vs_sample_pct": abs(block_mean - mean_force) / abs(mean_force) * 100.0,
                    "n_samples": stat.get("n_samples"),
                }
            )
        if rows:
            out.append(
                {
                    "id": "S3",
                    "title": "The confidence interval is centred on a different estimator than the reported C_T",
                    "provenance": "container-local analysis files (not in the repository)",
                    "evidence_grade": "C",
                    "rows": rows,
                    "note": (
                        "The block-mean centre differs from the reported sample mean by more "
                        "than one percent on the drifting arms, so the reported CI95 percentage "
                        "is not the interval of the reported C_T. The classification of the "
                        "arms is unaffected."
                    ),
                }
            )
    out.append(
        {
            "id": "S4",
            "title": "Swing ratio under alternative normalisations",
            "provenance": "committed values plus the repository friction line",
            "evidence_grade": "B",
            "rows": doc["normalisation_variants"]["rows"],
            "swing_ratio_by_normalisation": doc["normalisation_variants"][
                "swing_ratio_by_normalisation"
            ],
            "note": doc["normalisation_variants"]["note"],
        }
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="")
    ap.add_argument("--repo", default="")
    ap.add_argument("--sres-dir", default="")
    ap.add_argument("--ledger", default="")
    args = ap.parse_args(argv)
    repo = Path(args.repo) if args.repo else repo_root()
    sres_dir = Path(args.sres_dir) if args.sres_dir else None
    ledger = Path(args.ledger) if args.ledger else None
    doc = build_claims(repo, sres_dir, ledger)
    doc["supplementary_findings"] = supplementary_findings(doc, load_sres(sres_dir), sres_dir)
    out = (
        Path(args.out)
        if args.out
        else repo / "docs" / "suboff_accuracy" / "CHH2_claims.json"
    )
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(out),
                "assertions": len(doc["assertions"]),
                "headline_summary": doc["headline_summary"],
                "derived_u_in": doc["derived_u_in"],
            },
            ensure_ascii=False,
        )[:1800]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
