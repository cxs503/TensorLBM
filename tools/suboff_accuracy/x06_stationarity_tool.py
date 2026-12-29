"""SUBOFF protocol §4 stationarity checker — general-purpose tool.

Wraps ``tensorlbm.force_convergence.assess_force_stationarity`` with the
SUBOFF-specific "定常三件" (three stationarity checks):

1. **Warmup** – at least 2 flow-through times before sampling starts.
2. **Split-half drift** – two half-window C_T means differ by ≤ 2 %.
3. **CI95** – 95 % confidence interval (block means, ≥ 8 blocks) ≤ 1 % of C_T.

A run is declared *stationary* only when **all three** checks pass.
Non-stationary sequences are explicitly flagged; the tool never
silently accepts an unstable result.

Usage
-----
>>> from tools.suboff_accuracy.x06_stationarity_tool import (
...     check_stationarity, StationarityVerdict
... )
>>> report = check_stationarity(
...     ct_series=[0.00314]*500,
...     flow_through_steps=100,
...     warmup_steps=250,   # 2.5 FTT warmup
... )
>>> report.is_stationary
True
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Re-export the underlying block-mean engine so callers can inspect details.
# ---------------------------------------------------------------------------
from tensorlbm.force_convergence import (
    ForceStationarityReport,
    assess_force_stationarity,
)

# ---------------------------------------------------------------------------
# Protocol constants (frozen by SP0)
# ---------------------------------------------------------------------------
_PROTOCOL_MIN_WARMUP_FTT: float = 2.0
_SPLIT_HALF_TOLERANCE_PCT: float = 2.0
_CI95_TOLERANCE_PCT: float = 1.0
_MIN_BLOCKS_FOR_CI95: int = 8


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WarmupCheck:
    """Result of the warmup-flow-through check."""
    warmup_steps: int
    flow_through_steps: int
    warmup_ftt: float
    passes: bool
    note: str = ""


@dataclass(frozen=True)
class SplitHalfCheck:
    """Result of the split-half drift check."""
    half_mean_drift_pct: float
    linear_trend_pct: float
    passes: bool
    note: str = ""


@dataclass(frozen=True)
class CI95Check:
    """Result of the CI95 confidence check."""
    ci95_half_width_pct: float
    block_count: int
    passes: bool
    note: str = ""


@dataclass(frozen=True)
class StationarityVerdict:
    """Full stationarity assessment per SUBOFF protocol §4."""
    # Input summary
    total_steps: int
    warmup_steps: int
    sample_steps: int
    flow_through_steps: int
    sample_count: int

    # Three protocol checks
    warmup: WarmupCheck
    split_half: SplitHalfCheck
    ci95: CI95Check

    # Aggregate
    is_stationary: bool
    reason: str  # empty if stationary; reason for failure otherwise

    # Detailed block-mean report (for diagnostics)
    block_report: ForceStationarityReport

    def to_dict(self) -> dict:
        return {
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "sample_steps": self.sample_steps,
            "flow_through_steps": self.flow_through_steps,
            "sample_count": self.sample_count,
            "warmup": {
                "warmup_steps": self.warmup.warmup_steps,
                "flow_through_steps": self.warmup.flow_through_steps,
                "warmup_ftt": self.warmup.warmup_ftt,
                "passes": self.warmup.passes,
                "note": self.warmup.note,
            },
            "split_half": {
                "half_mean_drift_pct": self.split_half.half_mean_drift_pct,
                "linear_trend_pct": self.split_half.linear_trend_pct,
                "passes": self.split_half.passes,
                "note": self.split_half.note,
            },
            "ci95": {
                "ci95_half_width_pct": self.ci95.ci95_half_width_pct,
                "block_count": self.ci95.block_count,
                "passes": self.ci95.passes,
                "note": self.ci95.note,
            },
            "is_stationary": self.is_stationary,
            "reason": self.reason,
            "block_report": self.block_report.to_dict(),
        }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def check_stationarity(
    ct_series: Sequence[float],
    *,
    flow_through_steps: int,
    warmup_steps: int = 0,
    block_size: int | None = None,
    min_blocks: int = _MIN_BLOCKS_FOR_CI95,
) -> StationarityVerdict:
    """Run the full SUBOFF §4 stationarity assessment on a C_T series.

    Parameters
    ----------
    ct_series :
        Instantaneous C_T values (post-warmup samples).
    flow_through_steps :
        Number of time steps per flow-through (domain length / inlet velocity).
        Used to compute the warmup FTT ratio.
    warmup_steps :
        Number of steps discarded as warmup before ``ct_series`` starts.
        Must be ≥ ``_PROTOCOL_MIN_WARMUP_FTT * flow_through_steps``.
    block_size :
        Number of samples per block for CI95 computation.  If *None*,
        defaults to ``max(1, sample_count // min_blocks)`` so that at
        least ``min_blocks`` blocks are produced.
    min_blocks :
        Minimum number of blocks required for a meaningful CI95.

    Returns
    -------
    StationarityVerdict
        Contains all three protocol checks plus an aggregate verdict.
    """
    samples = list(ct_series)
    sample_count = len(samples)
    if sample_count == 0:
        return _empty_verdict(
            total_steps=warmup_steps,
            sample_steps=0,
            flow_through_steps=flow_through_steps,
            warmup_steps=warmup_steps,
            reason="empty sample series",
        )

    # --- Check 1: Warmup ---
    min_warmup_steps = int(math.ceil(_PROTOCOL_MIN_WARMUP_FTT * flow_through_steps))
    warmup_ftt = warmup_steps / flow_through_steps if flow_through_steps > 0 else math.inf
    warmup_passes = warmup_steps >= min_warmup_steps
    warmup_note = (
        ""
        if warmup_passes
        else f"warmup {warmup_steps} steps ({warmup_ftt:.2f} FTT) < "
        f"minimum {_PROTOCOL_MIN_WARMUP_FTT} FTT ({min_warmup_steps} steps)"
    )
    warmup_result = WarmupCheck(
        warmup_steps=warmup_steps,
        flow_through_steps=flow_through_steps,
        warmup_ftt=warmup_ftt,
        passes=warmup_passes,
        note=warmup_note,
    )

    # --- Block-mean stationarity (underlying engine) ---
    if block_size is None:
        block_size = max(1, sample_count // min_blocks)
    block_report = assess_force_stationarity(
        samples,
        block_size=block_size,
        minimum_blocks=min_blocks,
    )

    # --- Check 2: Split-half drift ---
    half_drift = block_report.half_mean_drift_pct
    trend = block_report.linear_trend_pct
    split_passes = half_drift <= _SPLIT_HALF_TOLERANCE_PCT
    split_note = (
        ""
        if split_passes
        else f"half-mean drift {half_drift:.4f}% > {_SPLIT_HALF_TOLERANCE_PCT}%"
    )
    split_result = SplitHalfCheck(
        half_mean_drift_pct=half_drift,
        linear_trend_pct=trend,
        passes=split_passes,
        note=split_note,
    )

    # --- Check 3: CI95 ---
    ci95 = block_report.confidence95_half_width_pct
    ci95_passes = ci95 <= _CI95_TOLERANCE_PCT
    ci95_note = (
        ""
        if ci95_passes
        else f"CI95 {ci95:.4f}% > {_CI95_TOLERANCE_PCT}% "
        f"(blocks={block_report.block_count})"
    )
    ci95_result = CI95Check(
        ci95_half_width_pct=ci95,
        block_count=block_report.block_count,
        passes=ci95_passes,
        note=ci95_note,
    )

    # --- Aggregate verdict ---
    all_pass = warmup_passes and split_passes and ci95_passes
    reasons = []
    if not warmup_passes:
        reasons.append(f"warmup: {warmup_note}")
    if not split_passes:
        reasons.append(f"split-half: {split_note}")
    if not ci95_passes:
        reasons.append(f"CI95: {ci95_note}")

    return StationarityVerdict(
        total_steps=warmup_steps + sample_count,
        warmup_steps=warmup_steps,
        sample_steps=sample_count,
        flow_through_steps=flow_through_steps,
        sample_count=sample_count,
        warmup=warmup_result,
        split_half=split_result,
        ci95=ci95_result,
        is_stationary=all_pass,
        reason="; ".join(reasons) if reasons else "",
        block_report=block_report,
    )


def _empty_verdict(
    total_steps: int,
    sample_steps: int,
    flow_through_steps: int,
    warmup_steps: int,
    reason: str,
) -> StationarityVerdict:
    empty_report = ForceStationarityReport(
        sample_count=0,
        block_size=0,
        block_count=0,
        mean=math.nan,
        block_means=(),
        relative_range_pct=math.inf,
        half_mean_drift_pct=math.inf,
        linear_trend_pct=math.inf,
        standard_error_pct=math.inf,
        confidence95_half_width_pct=math.inf,
        autocorrelation_zero_crossing_lag=None,
        integrated_autocorrelation_time_steps=math.inf,
        effective_sample_count=0.0,
        autocorrelation_standard_error_pct=math.inf,
        dominant_period_steps=None,
        dominant_period_power_fraction=0.0,
        finite=False,
        sufficiently_sampled=False,
    )
    return StationarityVerdict(
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        sample_steps=sample_steps,
        flow_through_steps=flow_through_steps,
        sample_count=sample_steps,
        warmup=WarmupCheck(
            warmup_steps=warmup_steps,
            flow_through_steps=flow_through_steps,
            warmup_ftt=(
                warmup_steps / flow_through_steps if flow_through_steps > 0 else math.inf
            ),
            passes=False,
            note=reason,
        ),
        split_half=SplitHalfCheck(
            half_mean_drift_pct=math.inf,
            linear_trend_pct=math.inf,
            passes=False,
            note=reason,
        ),
        ci95=CI95Check(
            ci95_half_width_pct=math.inf,
            block_count=0,
            passes=False,
            note=reason,
        ),
        is_stationary=False,
        reason=reason,
        block_report=empty_report,
    )


__all__ = [
    "check_stationarity",
    "StationarityVerdict",
    "WarmupCheck",
    "SplitHalfCheck",
    "CI95Check",
    # protocol constants
    "_PROTOCOL_MIN_WARMUP_FTT",
    "_SPLIT_HALF_TOLERANCE_PCT",
    "_CI95_TOLERANCE_PCT",
    "_MIN_BLOCKS_FOR_CI95",
]
