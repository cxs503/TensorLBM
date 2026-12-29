#!/usr/bin/env python3
"""CH-SP0: independent recomputation of the SUBOFF accuracy stationarity
triple, the area-normalization factors, and the throughput-table products.

This module is the cross-model challenger's own implementation of the
shared protocol section 4 (statistical stationarity) and the quantities the
SP0 lane reported.  It deliberately does NOT import any ``sp0_*`` module or
the benchmark's own ``run.py``/``force_convergence`` helpers: every number
below is recomputed from the raw ``ct_time_series`` JSON and the geometry
constants, so the SP0 lane's arithmetic can be challenged on its own terms.

Protocol section 4 (frozen):
  - warmup >= 2 flow-through times before sampling starts;
  - sampling window >= 20% of the total step count;
  - two-half block-mean drift <= 2% and no monotone trend
    (linear-fit slope x window length <= 1%);
  - 95% confidence interval of the C_T (block means, >= 8 blocks) <= 1% C_T;
  - any unmet criterion => "not stationary" (未定常), no valid C_T.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

# Student-t 97.5% two-sided quantiles for df = 1..30 (df = n_blocks - 1).
_T975 = (
    math.inf,
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
    2.201,
    2.179,
    2.160,
    2.145,
    2.131,
    2.120,
    2.110,
    2.101,
    2.093,
    2.086,
    2.080,
    2.074,
    2.069,
    2.064,
    2.060,
    2.056,
    2.052,
    2.048,
    2.045,
    2.042,
)


def _t975(df: int) -> float:
    if df < 1:
        return math.inf
    if df < len(_T975):
        return _T975[df]
    return 1.96


def block_means(values: Sequence[float], block_size: int) -> list[float]:
    """Complete, non-overlapping block means (protocol: >= 8 blocks)."""
    if block_size < 1:
        raise ValueError("block_size must be positive")
    n = len(values)
    n_blocks = n // block_size
    if n_blocks < 1:
        return []
    return [
        sum(values[i * block_size : (i + 1) * block_size]) / block_size
        for i in range(n_blocks)
    ]


def stationarity_report(
    samples: Sequence[float],
    *,
    block_size: int,
    warmup_flow_through: float,
    sample_fraction: float,
    warmup_min: float = 2.0,
    sample_min: float = 0.2,
    drift_max_pct: float = 2.0,
    trend_max_pct: float = 1.0,
    ci95_max_pct: float = 1.0,
) -> dict[str, Any]:
    """Protocol-4 stationarity report from a raw C_T sample sequence.

    Returns the same five quantities the SP0 lane reported (warmup
    flow-through, sample fraction, two-half drift, linear trend, CI95) plus
    the block means, so the challenger can compare against the SP0 numbers
    and against the benchmark's own ``stationarity_post_warmup`` block.
    """
    if not samples:
        raise ValueError("empty sample sequence")
    blocks = block_means(samples, block_size)
    if len(blocks) < 2:
        raise ValueError("need at least 2 blocks")
    mean = sum(blocks) / len(blocks)
    scale = abs(mean) if abs(mean) > 1e-30 else 1e-30

    split = len(blocks) // 2
    early = sum(blocks[:split]) / split
    late = sum(blocks[split:]) / (len(blocks) - split)
    half_drift_pct = abs(late - early) / scale * 100.0

    x_mean = (len(blocks) - 1) / 2.0
    denom = sum((i - x_mean) ** 2 for i in range(len(blocks)))
    slope = (
        sum((i - x_mean) * (b - mean) for i, b in enumerate(blocks)) / denom
        if denom > 0.0
        else math.inf
    )
    trend_pct = abs(slope) * (len(blocks) - 1) / scale * 100.0

    var = sum((b - mean) ** 2 for b in blocks) / (len(blocks) - 1)
    se_pct = math.sqrt(var / len(blocks)) / scale * 100.0
    ci95_pct = _t975(len(blocks) - 1) * se_pct

    passed = (
        warmup_flow_through >= warmup_min
        and sample_fraction >= sample_min
        and half_drift_pct <= drift_max_pct
        and trend_pct <= trend_max_pct
        and ci95_pct <= ci95_max_pct
    )
    return {
        "mean": mean,
        "block_size": block_size,
        "block_count": len(blocks),
        "block_means": blocks,
        "warmup_flow_through": warmup_flow_through,
        "sample_fraction": sample_fraction,
        "half_mean_drift_pct": half_drift_pct,
        "linear_trend_pct": trend_pct,
        "ci95_pct": ci95_pct,
        "stationary": passed,
        "criteria": {
            "warmup_min": warmup_min,
            "sample_min": sample_min,
            "drift_max_pct": drift_max_pct,
            "trend_max_pct": trend_max_pct,
            "ci95_max_pct": ci95_max_pct,
        },
    }


def flow_through_steps(domain_length_lu: float, lattice_speed: float) -> float:
    """Flow-through time in lattice steps: domain length / lattice speed."""
    if lattice_speed <= 0.0:
        raise ValueError("lattice_speed must be positive")
    return domain_length_lu / lattice_speed


def load_ct_series(path: Path) -> list[float]:
    """Load the raw ``ct_cv`` column of a solver-run ``ct_time_series``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    series = data.get("ct_time_series")
    if not series:
        raise ValueError(f"no ct_time_series in {path}")
    return [float(row["ct_cv"]) for row in series]


def wetted_area_surface_of_revolution(
    length_m: float,
    r_over_l: float,
    radius_profile,
    samples: int = 200_001,
) -> float:
    """Bare-hull wetted area by trapezoidal surface-of-revolution quadrature.

    A = int 2*pi*r(x)*sqrt(1 + r'(x)^2) dx over the hull axial extent,
    with central-difference r'(x).  This is the same quadrature family the
    SP0 lane cites; the challenger re-evaluates it here so the area is not
    taken on trust.
    """
    if length_m <= 0.0 or samples < 3:
        raise ValueError("length_m must be positive, samples >= 3")
    xi = [i / (samples - 1) for i in range(samples)]
    r = [radius_profile(x) * r_over_l * length_m for x in xi]
    dr = [0.0] * samples
    for i in range(1, samples - 1):
        dr[i] = (r[i + 1] - r[i - 1]) / (2.0 / (samples - 1))
    dr[0] = (r[1] - r[0]) / (1.0 / (samples - 1))
    dr[-1] = (r[-1] - r[-2]) / (1.0 / (samples - 1))
    integrand = [
        2.0 * math.pi * r[i] * math.sqrt(1.0 + (dr[i] / length_m) ** 2)
        for i in range(samples)
    ]
    dx = length_m / (samples - 1)
    return sum(
        0.5 * (integrand[i] + integrand[i + 1]) * dx for i in range(samples - 1)
    )


def normalization_factors(
    length_m: float,
    speed_ms: float,
    rho_kg_m3: float,
    s_case_m2: float,
    s_analytic_m2: float,
    r_over_l: float,
    rt_ref_n: float,
) -> dict[str, float]:
    """Area-normalization factors and reference C_T on each area basis."""
    s_pi_dl = math.pi * (2.0 * r_over_l * length_m) * length_m
    q_case = 0.5 * rho_kg_m3 * speed_ms**2 * s_case_m2
    q_analytic = 0.5 * rho_kg_m3 * speed_ms**2 * s_analytic_m2
    return {
        "S_analytic_m2": s_analytic_m2,
        "S_analytic_over_L2": s_analytic_m2 / length_m**2,
        "S_piDL_m2": s_pi_dl,
        "S_piDL_over_analytic": s_pi_dl / s_analytic_m2,
        "piDL_area_excess_pct": (s_pi_dl / s_analytic_m2 - 1.0) * 100.0,
        "piDL_to_analytic_ct_factor": s_pi_dl / s_analytic_m2,
        "piDL_ct_lower_pct": (1.0 - s_analytic_m2 / s_pi_dl) * 100.0,
        "case_to_analytic_ct_factor": s_case_m2 / s_analytic_m2,
        "L2_to_analytic_ct_factor": length_m**2 / s_analytic_m2,
        "C_T_ref_case": rt_ref_n / q_case,
        "C_T_ref_analytic": rt_ref_n / q_analytic,
        "reference_basis_shift_pct": (
            (rt_ref_n / q_analytic) / (rt_ref_n / q_case) - 1.0
        )
        * 100.0,
    }


def rel_err_pct(ct_sim: float, ct_ref: float) -> float:
    """Relative error of a simulated C_T against a reference, in percent."""
    if ct_ref == 0.0:
        raise ValueError("ct_ref must be non-zero")
    return (ct_sim - ct_ref) / ct_ref * 100.0


def throughput_row_ok(s_per_step: float, steps: int, wall_s: float) -> dict[str, Any]:
    """Check ``s/step * steps == wall clock`` for one throughput-table row."""
    product = s_per_step * steps
    return {
        "product_s": product,
        "reported_wall_s": wall_s,
        "abs_diff_s": abs(product - wall_s),
        "rel_diff_pct": abs(product - wall_s) / max(abs(wall_s), 1e-30) * 100.0,
        "ok_within_rounding": abs(product - wall_s) / max(abs(wall_s), 1e-30)
        < 0.01,
    }


if __name__ == "__main__":
    import sys

    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    print("chsp0_stationarity: independent recomputation module (no runs).")
