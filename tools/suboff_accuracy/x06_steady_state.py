"""X06: Steady-state judgment tool per SUBOFF protocol §4.

Implements the three stationary criteria:
1. Warmup >= 2 flow-throughs before sampling.
2. Sample window >= 20% of total steps; split in half, mean diff <= 2%, no monotonic trend.
3. 95% CI (block average by flow-through, >=8 blocks) <= 1% of C_T.

Returns a dict with results and reasons for failure.
"""

import numpy as np
from typing import Sequence, Union, Dict, Optional

Number = Union[float, int, np.floating]


def check_steady_state(
    time_series: Sequence[Number],
    steps: int,
    flow_through: int,
    window_frac: float = 0.2,
) -> Dict:
    """Check steady-state criteria for a C_T time series.

    Parameters
    ----------
    time_series : sequence of numbers
        C_T values at each step (length == steps).
    steps : int
        Total number of simulation steps.
    flow_through : int
        Number of steps corresponding to one flow-through time.
    window_frac : float, optional
        Fraction of total steps used for the sampling window (default 0.2).

    Returns
    -------
    dict
        Keys: is_stationary, warmup_ok, half_diff_pct, ci95_pct,
              trend_ok, reason, warmup_steps, sample_start, sample_end,
              n_blocks, ci95_lower, ci95_upper
    """
    ct = np.asarray(time_series, dtype=np.float64)
    n = len(ct)
    if n != steps:
        return {
            "is_stationary": False,
            "reason": f"length mismatch: time_series={n} != steps={steps}",
            "warmup_ok": False,
            "half_diff_pct": None,
            "ci95_pct": None,
            "trend_ok": None,
            "warmup_steps": None,
            "sample_start": None,
            "sample_end": None,
            "n_blocks": None,
            "ci95_lower": None,
            "ci95_upper": None,
        }

    # 1. Warmup check: >= 2 flow-throughs
    warmup_steps = 2 * flow_through
    warmup_ok = bool(steps >= warmup_steps)
    sample_start = warmup_steps
    sample_end = int(steps * window_frac) + warmup_steps
    if sample_end > steps:
        sample_end = steps

    if not warmup_ok:
        return {
            "is_stationary": False,
            "reason": f"Warmup insufficient: {steps} < {warmup_steps} (2x flow-through)",
            "warmup_ok": False,
            "half_diff_pct": None,
            "ci95_pct": None,
            "trend_ok": None,
            "warmup_steps": warmup_steps,
            "sample_start": sample_start,
            "sample_end": sample_end,
            "n_blocks": None,
            "ci95_lower": None,
            "ci95_upper": None,
        }

    sample = ct[sample_start:sample_end]
    n_sample = len(sample)
    if n_sample < 4:
        return {
            "is_stationary": False,
            "reason": f"Sample window too small: {n_sample} < 4",
            "warmup_ok": True,
            "half_diff_pct": None,
            "ci95_pct": None,
            "trend_ok": None,
            "warmup_steps": warmup_steps,
            "sample_start": sample_start,
            "sample_end": sample_end,
            "n_blocks": None,
            "ci95_lower": None,
            "ci95_upper": None,
        }

    # 2. Half-window difference & trend
    half = n_sample // 2
    if half < 2:
        half = 2
    h1 = sample[:half]
    h2 = sample[half:2 * half]
    mean1 = np.mean(h1)
    mean2 = np.mean(h2)
    ct_mean = np.mean(sample)
    abs_ct_mean = abs(ct_mean)
    if abs_ct_mean == 0:
        half_diff_pct = float("inf") if (mean1 - mean2) != 0 else 0.0
    else:
        half_diff_pct = abs(mean1 - mean2) / abs_ct_mean * 100.0

    # Trend check: linear fit slope * window_length <= 1%
    x = np.arange(len(sample), dtype=np.float64)
    if len(x) >= 2:
        slope, _ = np.polyfit(x, sample, 1)
        if abs_ct_mean > 0:
            trend_pct = abs(slope) * len(sample) / abs_ct_mean * 100.0
        else:
            trend_pct = float("inf") if slope != 0 else 0.0
        trend_ok = bool(trend_pct <= 1.0)
    else:
        trend_ok = True
        trend_pct = 0.0

    half_ok = bool(half_diff_pct <= 2.0)

    # 3. 95% CI by block average (>=8 blocks)
    n_blocks = max(8, n_sample // 2)
    block_size = n_sample // n_blocks
    if block_size < 1:
        block_size = 1
    blocks = []
    for i in range(n_blocks):
        start_i = i * block_size
        end_i = start_i + block_size if i < n_blocks - 1 else n_sample
        blocks.append(np.mean(sample[start_i:end_i]))
    blocks = np.array(blocks)
    block_mean = np.mean(blocks)
    abs_block_mean = abs(block_mean)
    block_std = np.std(blocks, ddof=1) if n_blocks > 1 else 0.0
    if n_blocks > 1 and block_std > 0:
        t_val = 2.306  # t_{0.975, 7} for 8 blocks
        ci_half_width = t_val * block_std / np.sqrt(n_blocks)
        if abs_block_mean > 0:
            ci95_pct = ci_half_width / abs_block_mean * 100.0
        else:
            ci95_pct = float("inf") if ci_half_width > 0 else 0.0
        ci95_lower = block_mean - ci_half_width
        ci95_upper = block_mean + ci_half_width
    else:
        ci95_pct = 0.0
        ci95_lower = block_mean
        ci95_upper = block_mean

    ci_ok = bool(ci95_pct <= 1.0)

    is_stationary = half_ok and ci_ok and trend_ok

    reasons = []
    if not half_ok:
        reasons.append(f"Half-window diff {half_diff_pct:.2f}% > 2%")
    if not ci_ok:
        reasons.append(f"CI95 {ci95_pct:.2f}% > 1%")
    if not trend_ok:
        reasons.append(f"Trend {trend_pct:.2f}% > 1%")

    return {
        "is_stationary": bool(is_stationary),
        "reason": "; ".join(reasons) if reasons else "All criteria met",
        "warmup_ok": True,
        "half_diff_pct": half_diff_pct,
        "ci95_pct": ci95_pct,
        "trend_ok": trend_ok,
        "warmup_steps": warmup_steps,
        "sample_start": sample_start,
        "sample_end": sample_end,
        "n_blocks": n_blocks,
        "ci95_lower": ci95_lower,
        "ci95_upper": ci95_upper,
    }
