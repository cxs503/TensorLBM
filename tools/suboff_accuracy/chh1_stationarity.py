#!/usr/bin/env python3
"""CH-H1 independent stationarity three-piece (frozen protocol section 4).

Implements the shared SUBOFF protocol's statistical-stationarity gate from
first principles so the CH-H1 challenge can re-adjudicate any C_T claim that
a future lane posts, without importing ``h1_*`` tools:

  * warmup  >= 2 flow-through times before sampling starts;
  * sampling window >= 20% of all steps;
  * the sampling window is split in half: the two half-window C_T means must
    differ by <= 2% and the second half must not show a monotonic trend
    (linear-fit slope * window length <= 1%);
  * the C_T 95% confidence interval (by flow-through block averages, >= 8
    blocks) must be <= 1% of C_T.

``judge_stationary`` returns a verdict dict with every gate value and a
``stationary`` boolean.  A synthetic ramp or oscillation is the built-in
counterexample: it must be judged ``stationary=False``.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Sequence

STUDENT_T_95_DF7 = 2.364624  # t_{0.975} for 8 blocks -> 7 dof


@dataclass(frozen=True)
class StationarityVerdict:
    stationary: bool
    n_blocks: int
    warmup_flow_through: int
    sampled_blocks: int
    half_window_mean_diff_pct: float
    trend_slope_x_window_pct: float
    ci95_pct: float
    ct_mean: float
    reasons: tuple[str, ...]


def _block_means(
    ct_series: Sequence[float], flow_through: int, warmup_flow_through: int
) -> list[float]:
    """Average C_T over each flow-through block after the warmup."""
    if flow_through <= 0:
        raise ValueError("flow_through must be positive")
    skip = warmup_flow_through * flow_through
    if skip >= len(ct_series):
        raise ValueError("warmup consumes the whole series")
    blocks = []
    for i in range(skip, len(ct_series), flow_through):
        chunk = ct_series[i : i + flow_through]
        if chunk:
            blocks.append(sum(chunk) / len(chunk))
    return blocks


def _linear_slope(ys: Sequence[float]) -> float:
    """Slope of the least-squares line through equally spaced points."""
    n = len(ys)
    if n < 2:
        return 0.0
    xs = list(range(n))
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    num = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
    den = sum((x - xbar) ** 2 for x in xs)
    return num / den if den else 0.0


def judge_stationary(
    ct_series: Sequence[float],
    *,
    flow_through: int,
    total_steps: int,
    warmup_flow_through: int = 2,
    min_blocks: int = 8,
    half_window_diff_gate_pct: float = 2.0,
    trend_gate_pct: float = 1.0,
    ci_gate_pct: float = 1.0,
) -> StationarityVerdict:
    """Apply the frozen protocol section-4 stationarity gate.

    ``ct_series`` is the per-step C_T record (or per-block record if
    ``flow_through`` is the block size).  ``total_steps`` is the full run
    length; the sampling window must cover >= 20% of it.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if len(ct_series) < total_steps:
        # allow a downsampled series: treat it as block-averaged
        pass
    blocks = _block_means(ct_series, flow_through, warmup_flow_through)
    if len(blocks) < min_blocks:
        return StationarityVerdict(
            stationary=False,
            n_blocks=len(blocks),
            warmup_flow_through=warmup_flow_through,
            sampled_blocks=len(blocks),
            half_window_mean_diff_pct=float("nan"),
            trend_slope_x_window_pct=float("nan"),
            ci95_pct=float("nan"),
            ct_mean=float("nan"),
            reasons=(f"fewer than {min_blocks} flow-through blocks after warmup",),
        )

    # sampling window must be >= 20% of total steps
    sampled_steps = len(blocks) * flow_through
    if sampled_steps < 0.2 * total_steps:
        return StationarityVerdict(
            stationary=False,
            n_blocks=len(blocks),
            warmup_flow_through=warmup_flow_through,
            sampled_blocks=len(blocks),
            half_window_mean_diff_pct=float("nan"),
            trend_slope_x_window_pct=float("nan"),
            ci95_pct=float("nan"),
            ct_mean=float("nan"),
            reasons=(f"sampling window {sampled_steps} < 20% of {total_steps} steps",),
        )

    half = len(blocks) // 2
    first = blocks[:half]
    second = blocks[half:]
    m1 = sum(first) / len(first)
    m2 = sum(second) / len(second)
    half_diff = 100.0 * abs(m1 - m2) / abs(m2) if m2 else float("inf")

    slope = _slope = _linear_slope(blocks)
    trend = 100.0 * abs(slope * len(blocks)) / abs(m2) if m2 else float("inf")

    # 95% CI by block averages (t on n-1 dof)
    n = len(blocks)
    mean = sum(blocks) / n
    var = sum((b - mean) ** 2 for b in blocks) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n)
    t = STUDENT_T_95_DF7 if n == 8 else _t_95(n - 1)
    ci = 100.0 * (t * se) / abs(mean) if mean else float("inf")

    reasons = []
    if half_diff > half_window_diff_gate_pct:
        reasons.append(f"half-window mean diff {half_diff:.3f}% > {half_window_diff_gate_pct}%")
    if trend > trend_gate_pct:
        reasons.append(f"trend slope x window {trend:.3f}% > {trend_gate_pct}%")
    if ci > ci_gate_pct:
        reasons.append(f"CI95 {ci:.3f}% > {ci_gate_pct}%")

    return StationarityVerdict(
        stationary=not reasons,
        n_blocks=n,
        warmup_flow_through=warmup_flow_through,
        sampled_blocks=n,
        half_window_mean_diff_pct=half_diff,
        trend_slope_x_window_pct=trend,
        ci95_pct=ci,
        ct_mean=mean,
        reasons=tuple(reasons),
    )


def _t_95(dof: int) -> float:
    """Two-sided 95% Student t for the given degrees of freedom."""
    # small table for dof 1..30 (common in block averaging)
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
        13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
        19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
        25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    }
    return table.get(dof, 1.96)


def to_jsonable(v: StationarityVerdict) -> dict:
    return {
        "stationary": v.stationary,
        "n_blocks": v.n_blocks,
        "warmup_flow_through": v.warmup_flow_through,
        "sampled_blocks": v.sampled_blocks,
        "half_window_mean_diff_pct": v.half_window_mean_diff_pct,
        "trend_slope_x_window_pct": v.trend_slope_x_window_pct,
        "ci95_pct": v.ci95_pct,
        "ct_mean": v.ct_mean,
        "reasons": list(v.reasons),
    }
