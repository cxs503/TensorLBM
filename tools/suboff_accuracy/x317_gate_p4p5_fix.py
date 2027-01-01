"""X317 — minimal fix for X315 P4/P5 residual fail-open gaps in X312 continuity gate.

P4: JOB_MIN_SAMPLES=40 exemption lets a <40-sample job with strong period-2
    mode escape the per-job gate. Fix: scale the odd/even threshold by
    sqrt(JOB_MIN_SAMPLES / n_samples) for short jobs.

P5: continuity_gate lacks finite/scale guards so empty / non-finite /
    zero-scale series pass vacuously. Fix: add explicit guards at entry.

This module is a standalone tool (does not import sp1_d1_analysis).
It provides gate() that can be drop-in-replaced into sp1_d1_analysis.py.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

# Thresholds from sp1_period2.GATE_*
GATE_ODD_EVEN_REL = 1e-3
GATE_NYQUIST_AMP_REL = 1e-3
GATE_NYQUIST_TO_NEXT = 3.0
JOB_MIN_SAMPLES = 40


def _window_reading(series: Sequence[float]) -> dict[str, Any]:
    """Odd/even and Nyquist readings of one window.
    
    Uses sp1_period2.odd_even_stats and sp1_period2.nyquist_stats for
    exact compatibility with X312's window_reading.
    """
    import sp1_period2 as p2
    x = np.asarray([float(v) for v in series], dtype=np.float64)
    n = len(x)
    if n < 2:
        return {
            "dke_odd_even_rel": 0.0,
            "odd_even_scale": 0.0,
            "prereg_criterion_2_nyquist": True,
            "gate_trips": False,
        }
    oe = p2.odd_even_stats(x)
    ny = p2.nyquist_stats(x)
    c1 = bool(oe["odd_even_rel"] < GATE_ODD_EVEN_REL)
    c2 = bool(
        ny["nyquist_amp_rel"] < GATE_NYQUIST_AMP_REL
        and ny["nyquist_to_next"] < GATE_NYQUIST_TO_NEXT
    )
    return {
        "dke_odd_even_rel": float(oe["odd_even_rel"]),
        "odd_even_scale": float(oe["scale"]),
        "prereg_criterion_2_nyquist": bool(c1 and c2),
        "gate_trips": bool(oe["odd_even_rel"] >= GATE_ODD_EVEN_REL),
    }


def _detrend_window(series: Sequence[float]) -> list[float]:
    """Remove least-squares linear trend, keeping mean."""
    x = np.asarray([float(v) for v in series], dtype=np.float64)
    n = len(x)
    if n < 2:
        return x.tolist()
    t = np.arange(n, dtype=np.float64)
    t -= t.mean()
    denom = float(np.dot(t, t))
    slope = float(np.dot(t, x - x.mean()) / denom) if denom > 0 else 0.0
    return (x - slope * t).tolist()


def continuity_gate(
    series: Sequence[float],
    widths: Sequence[int] = (1000, 250, 100, 20),
) -> dict[str, Any]:
    """Fail-closed continuity gate with guards (X317 fix for P5).

    Guards added vs X312:
    - Empty series: pass=False, reason="empty_series"
    - Non-finite values: pass=False, reason="non_finite_values"
    - Zero-scale (all values identical): pass=False, reason="zero_scale"

    The rest of the logic is identical to X312's continuity_gate.
    """
    x = [float(v) for v in series]
    n = len(x)

    # P5 guards
    if n == 0:
        return {"n_samples": 0, "pass": False, "fail_reasons": ["empty_series"], "widths": {}}
    if not all(math.isfinite(v) for v in x):
        return {"n_samples": n, "pass": False, "fail_reasons": ["non_finite_values"], "widths": {}}
    if len(set(x)) <= 1:  # zero-scale: all values identical
        return {"n_samples": n, "pass": False, "fail_reasons": ["zero_scale"], "widths": {}}

    out: dict[str, Any] = {"n_samples": n, "widths": {}}
    for w in widths:
        w = int(w)
        if w > n:
            out["widths"][str(w)] = {"n_windows": 0, "n_trip": 0, "first_trip_step": None}
            continue
        n_trip = 0
        first = None
        for s in range(0, n - w + 1):
            raw = _window_reading(x[s : s + w])
            det = _window_reading(_detrend_window(x[s : s + w]))
            c1 = bool(
                max(float(raw["dke_odd_even_rel"]), float(det["dke_odd_even_rel"]))
                < GATE_ODD_EVEN_REL
            )
            c2 = bool(raw["prereg_criterion_2_nyquist"])
            if not (c1 and c2):
                n_trip += 1
                if first is None:
                    first = s
        out["widths"][str(w)] = {
            "n_windows": n - w + 1,
            "n_trip": n_trip,
            "first_trip_step": first,
        }
    out["pass"] = bool(out["widths"] and all(d["n_trip"] == 0 for d in out["widths"].values()))
    return out


def job_criterion_trips(
    jobs: Sequence[dict[str, Any]],
    min_samples: int = JOB_MIN_SAMPLES,
) -> dict[str, Any]:
    """Constituent jobs whose own ke_roi series trips criterion 1 or 2.

    X317 fix for P4: short jobs (>=2 samples) are gated with a scaled
    odd/even threshold: GATE_ODD_EVEN_REL * sqrt(min_samples / n_samples).
    Jobs with <2 samples trip fail-closed.
    """
    tripped: list[str] = []
    gated = 0
    for job in jobs:
        s = job.get("series", {}).get("ke_roi") or []
        n = len(s)
        if n < 2:
            # <2 samples: fail-closed (cannot evaluate odd/even)
            tripped.append(str(job.get("name", "unknown")))
            gated += 1
            continue
        if n < int(min_samples):
            # P4 fix: scale threshold for short jobs
            scaled_threshold = GATE_ODD_EVEN_REL * math.sqrt(int(min_samples) / n)
        else:
            scaled_threshold = GATE_ODD_EVEN_REL

        raw = _window_reading(s)
        det = _window_reading(_detrend_window(s))
        c1 = max(float(raw["dke_odd_even_rel"]), float(det["dke_odd_even_rel"])) < scaled_threshold
        if not (c1 and raw["prereg_criterion_2_nyquist"]):
            tripped.append(str(job.get("name", "unknown")))
        gated += 1
    return {
        "min_samples": int(min_samples),
        "n_jobs": len(jobs),
        "n_gated": gated,
        "n_trip": len(tripped),
        "tripped_jobs": tripped,
    }


def gate(
    jobs: Sequence[dict[str, Any]],
    *,
    expected_dtype: str | None = None,
    expected_steps: int | None = None,
    late_fit_min_steps: int = 1000,
) -> dict[str, Any]:
    """Full gate reading of one arm (stitched over jobs).

    Drop-in replacement for sp1_d1_analysis.analyse_run.
    Uses X317's guarded continuity_gate and scaled job_criterion_trips.
    """
    # Stitch jobs (simplified from sp1_d1_analysis._stitch_any)
    ordered = sorted(jobs, key=lambda j: j.get("name", ""))
    all_series = []
    for job in ordered:
        s = job.get("series", {}).get("ke_roi") or []
        all_series.extend(s)
    ke = all_series
    n = len(ke)
    ft = float(ordered[-1].get("configuration", {}).get("flow_through_steps", 2000)) if ordered else 2000.0
    late_first = n // 2

    full = _window_reading(ke)
    late = _window_reading(ke[late_first:]) if late_first < n else _window_reading([])
    sustained = bool(n >= 2.0 * ft - 1e-9)

    # X317: use guarded continuity_gate
    continuity = continuity_gate(ke)
    job_trips = job_criterion_trips(jobs)

    prereg_pass = bool(
        full["prereg_criterion_1_odd_even"]
        and full["prereg_criterion_2_nyquist"]
        and late["prereg_criterion_1_odd_even"]
        and late["prereg_criterion_2_nyquist"]
        and continuity["pass"]
        and job_trips["n_trip"] == 0
    )
    tool_pass = bool(full["gate_trips"] == False and late["gate_trips"] == False and sustained)

    return {
        "steps": n,
        "flow_through_steps": ft,
        "flow_throughs": n / ft if ft > 0 else None,
        "gate": {
            "full_window": full,
            "late_half": late,
            "sustained_two_flow_throughs": sustained,
            "prereg_criteria_pass": prereg_pass,
            "tool_gate_pass": tool_pass,
            "continuity": continuity,
            "constituent_job_trips": job_trips,
            "pass": bool(prereg_pass and tool_pass),
        },
    }
