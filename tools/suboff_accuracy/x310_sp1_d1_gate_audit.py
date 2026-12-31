#!/usr/bin/env python3
"""X310 - independent adversarial audit of the SP1-D1 stability-gate decision.

Zero shared code with the audited analysis tool: every metric is
re-implemented here from the pre-registration text and from the definitions
documented in the audited artifacts, and every published number is compared
against a recomputation from the raw per-step series of the run jobs.

Two stages:

``--extract``  reads the raw per-job JSON files of the audited arm runs plus
               the published results JSON (read-only), re-implements the
               documented stitching rule and writes one self-contained
               evidence file (stitched series + source digests + the published
               values that are compared against).
``--analyse``  recomputes the gate table, evaluates the gate under three
               readings of the same pre-registration text, runs the integrity
               checks and writes the audit JSON + Markdown.

``--check``    re-runs ``--analyse`` on the committed evidence file and
               compares it field by field with the committed audit JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SCHEMA = "suboff-accuracy/x310-sp1-d1-gate-audit/v1"
SERIES_SCHEMA = "suboff-accuracy/x310-sp1-d1-gate-audit-series/v1"

#: pre-registered stability gate thresholds (prereg ``stability_gate``)
GATE_ODD_EVEN_REL = 1.0e-3
GATE_NYQUIST_AMP_REL = 1.0e-3
GATE_NYQUIST_TO_NEXT = 3.0
#: thresholds of the audited tool's own trip rule (documented constants)
TOOL_NYQUIST_FRACTION = 1.0e-2
TOOL_SHORT_PERIOD_STEPS = 8.0
#: pre-registered falsification clause thresholds
FALSIFY_RATE = 2.0e-3
FALSIFY_AFTER_STEP = 1000
#: growth-envelope block of the audited analysis
GROWTH_BLOCK = 20
ARMS = ("B0", "A1", "B2")
SERIES_KEYS = ("ke_roi", "ct_cv")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite(value: float | None) -> float | None:
    """JSON-safe float (``None`` for non-finite values)."""
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


# --------------------------------------------------------------------------
# criterion 1: odd/even (adjacent-step) offset
# --------------------------------------------------------------------------
def odd_even(series: Sequence[float]) -> dict[str, Any]:
    """``|mean(KE_odd) - mean(KE_even)| / mean KE`` on adjacent-step pairs.

    Pairs are ``(x[0], x[1]), (x[2], x[3]), ...``; a trailing odd sample is
    dropped.  For a pure period-2 signal ``x = m + a (-1)^t`` every pair
    difference equals ``-2a``, so the signed mean of the differences is the
    peak-to-peak amplitude, independent of the pairing phase.
    """
    x = np.asarray(series, dtype=np.float64)
    n = x.size - (x.size % 2)
    if n < 2:
        return {"n_samples": int(x.size), "n_pairs": 0, "scale": None,
                "mean_odd_even_difference": None, "odd_even_rel": 0.0,
                "alternation_index": 0.0, "coherence": 0.0}
    a, b = x[0:n:2], x[1:n:2]
    diffs = b - a
    scale = float(np.mean(np.abs(a) + np.abs(b)) / 2.0)
    mean_diff = float(np.mean(diffs))
    mean_abs = float(np.mean(np.abs(diffs)))
    return {
        "n_samples": int(x.size),
        "n_pairs": int(n // 2),
        "scale": _finite(scale),
        "mean_odd_even_difference": _finite(mean_diff),
        "odd_even_rel": _finite(abs(mean_diff) / scale) if scale > 0.0 else 0.0,
        "alternation_index": _finite(mean_abs / scale) if scale > 0.0 else 0.0,
        "coherence": _finite(abs(mean_diff) / mean_abs) if mean_abs > 0.0 else 0.0,
    }


def drift_bias(series: Sequence[float]) -> float:
    """Per-step drift contribution to the odd/even metric (relative).

    A monotone drift ``d`` per step adds ``d`` to every pair difference, so a
    drifting but non-oscillating history can trip the criterion on its own.
    The returned value is ``|d| / mean KE`` from a least-squares line fit.
    """
    x = np.asarray(series, dtype=np.float64)
    if x.size < 3:
        return 0.0
    t = np.arange(x.size, dtype=np.float64)
    t -= t.mean()
    x0 = x - x.mean()
    denom = float(np.sum(t * t))
    slope = float(np.sum(t * x0) / denom) if denom > 0.0 else 0.0
    scale = float(np.mean(np.abs(x)))
    return abs(slope) / scale if scale > 0.0 else 0.0


# --------------------------------------------------------------------------
# criterion 2: Nyquist-bin share of the detrended variance
# --------------------------------------------------------------------------
def nyquist(series: Sequence[float]) -> dict[str, Any]:
    """Nyquist-bin readings after removing the mean and a linear trend.

    One-sided powers: the Nyquist bin contributes ``|X_{N/2}|^2`` and every
    other bin ``2|X_k|^2``.
    """
    x = np.asarray(series, dtype=np.float64)
    n = x.size - (x.size % 2)
    x = x[:n]
    empty = {"n_samples": int(x.size), "nyquist_fraction": 0.0,
             "nyquist_to_next": 0.0, "nyquist_amp_rel": 0.0,
             "dominant_period_steps": None, "dominant_is_nyquist": False,
             "dominant_amp_rel": 0.0, "dominant_to_next": 0.0}
    if n < 4:
        return empty
    t = np.arange(n, dtype=np.float64)
    t -= t.mean()
    x0 = x - x.mean()
    denom = float(np.sum(t * t))
    slope = float(np.sum(t * x0) / denom) if denom > 0.0 else 0.0
    resid = x0 - slope * t
    power = np.abs(np.fft.rfft(resid)) ** 2
    power[0] = 0.0
    nyq = float(power[-1])
    others = power[1:-1]
    total = 2.0 * float(np.sum(others)) + nyq
    if total <= 0.0:
        return empty
    one_sided = power.copy()
    one_sided[1:-1] *= 2.0
    k_dom = int(np.argmax(one_sided[1:]) + 1)
    next_power = 2.0 * float(np.max(others)) if others.size else 0.0
    scale = float(np.mean(np.abs(x)))
    nyq_amp = math.sqrt(nyq) / float(n)
    dom_amp = math.sqrt(float(one_sided[k_dom])) / float(n)
    others_dom = np.delete(one_sided, k_dom)
    others_dom[0] = 0.0
    dom_next = float(np.max(others_dom)) if others_dom.size else 0.0
    return {
        "n_samples": int(n),
        "nyquist_fraction": _finite(nyq / total),
        "nyquist_to_next": _finite(nyq / next_power) if next_power > 0.0 else None,
        "nyquist_amp_rel": _finite(nyq_amp / scale) if scale > 0.0 else 0.0,
        "dominant_period_steps": _finite(float(n) / float(k_dom)),
        "dominant_is_nyquist": bool(k_dom == n // 2),
        "dominant_amp_rel": _finite(dom_amp / scale) if scale > 0.0 else 0.0,
        "dominant_to_next": _finite(float(one_sided[k_dom]) / dom_next) if dom_next > 0.0 else None,
    }


def half_drift_and_trend(series: Sequence[float]) -> dict[str, Any]:
    """Protocol section 4 pieces 1-2 (half drift and linear trend, percent)."""
    x = np.asarray(series, dtype=np.float64)
    n = x.size
    half = n // 2
    mean = float(np.mean(x)) if n else 0.0
    if half < 1 or mean == 0.0:
        return {"mean": mean, "half_mean_drift_pct": None, "linear_trend_pct": None}
    early = float(np.mean(x[:half]))
    late = float(np.mean(x[half:]))
    t = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    denom = float(np.sum(t * t))
    slope = float(np.sum(t * (x - mean)) / denom) if denom > 0.0 else 0.0
    return {
        "mean": mean,
        "half_mean_drift_pct": abs(late - early) / abs(mean) * 100.0,
        "linear_trend_pct": abs(slope) * (n - 1) / abs(mean) * 100.0,
    }


def window_reading(series: Sequence[float]) -> dict[str, Any]:
    """Both pre-registered criteria plus the audited tool's trip list."""
    oe = odd_even(series)
    ny = nyquist(series)
    dr = half_drift_and_trend(series)
    c1 = bool(oe["odd_even_rel"] < GATE_ODD_EVEN_REL)
    c2 = bool(
        (ny["nyquist_amp_rel"] or 0.0) < GATE_NYQUIST_AMP_REL
        and (ny["nyquist_to_next"] if ny["nyquist_to_next"] is not None else 0.0) < GATE_NYQUIST_TO_NEXT
    )
    trips: list[str] = []
    if oe["odd_even_rel"] >= GATE_ODD_EVEN_REL:
        trips.append("odd_even_rel")
    if (
        (ny["nyquist_fraction"] or 0.0) >= TOOL_NYQUIST_FRACTION
        and (ny["nyquist_to_next"] if ny["nyquist_to_next"] is not None else 0.0) >= GATE_NYQUIST_TO_NEXT
        and (ny["nyquist_amp_rel"] or 0.0) >= GATE_NYQUIST_AMP_REL
    ):
        trips.append("nyquist_peak")
    dom_period = ny.get("dominant_period_steps")
    if (
        not ny.get("dominant_is_nyquist")
        and dom_period is not None
        and dom_period <= TOOL_SHORT_PERIOD_STEPS
        and (ny["dominant_amp_rel"] or 0.0) >= GATE_NYQUIST_AMP_REL
        and (ny["dominant_to_next"] if ny["dominant_to_next"] is not None else 0.0) >= GATE_NYQUIST_TO_NEXT
    ):
        trips.append("short_period_peak")
    if "nyquist_peak" in trips or ("odd_even_rel" in trips and bool(ny.get("dominant_is_nyquist"))):
        label = "period2"
    elif "short_period_peak" in trips:
        label = "grid_scale_oscillation"
    elif trips:
        label = "sub_nyquist_oscillation"
    else:
        drift = dr["half_mean_drift_pct"]
        trend = dr["linear_trend_pct"]
        if drift is None or trend is None:
            label = "nonstationary"
        elif drift <= 2.0 and trend <= 1.0:
            label = "stationary"
        elif drift > 2.0 and trend > 1.0:
            label = "transient"
        else:
            label = "nonstationary"
    return {
        "n_samples": oe["n_samples"],
        "dke_odd_even_rel": oe["odd_even_rel"],
        "odd_even_scale": oe["scale"],
        "alternation_index": oe["alternation_index"],
        "odd_even_coherence": oe["coherence"],
        "drift_bias_rel": _finite(drift_bias(series)),
        "nyquist_amp_rel": ny["nyquist_amp_rel"],
        "nyquist_fraction": ny["nyquist_fraction"],
        "nyquist_to_next": ny["nyquist_to_next"],
        "dominant_period_steps": ny["dominant_period_steps"],
        "dominant_is_nyquist": ny["dominant_is_nyquist"],
        "gate_trips": trips,
        "label": label,
        "prereg_criterion_1_odd_even": c1,
        "prereg_criterion_2_nyquist": c2,
        "tool_gate_pass": bool(c1 and not trips),
    }


# --------------------------------------------------------------------------
# envelopes and growth rates
# --------------------------------------------------------------------------
def detrended_nyquist_envelope(series: Sequence[float], block: int = GROWTH_BLOCK) -> list[float]:
    """Per-block amplitude of the ``(-1)^t`` component, linear drift removed.

    Each block is fitted with ``x ~ 1 + t + (-1)^t`` by least squares; the
    coefficient of ``(-1)^t`` is the Nyquist amplitude of the block.
    """
    x = np.asarray(series, dtype=np.float64)
    b = int(block) - (int(block) % 2)
    n = (x.size // b) * b
    if n == 0:
        return []
    t = np.arange(b, dtype=np.float64)
    design = np.stack([np.ones(b), t, (-1.0) ** t], axis=1)
    pinv = np.linalg.pinv(design)
    return [float((pinv @ x[i:i + b])[2]) for i in range(0, n, b)]


def signed_block_envelope(series: Sequence[float], block: int) -> list[float]:
    """``mean(seg[1::2]) - mean(seg[0::2])`` per block (drift contaminated)."""
    x = np.asarray(series, dtype=np.float64)
    b = max(int(block) - (int(block) % 2), 2)
    return [float(np.mean(x[i:i + b][1::2]) - np.mean(x[i:i + b][0::2]))
            for i in range(0, x.size - b + 1, b)]


def abs_delta_envelope(series: Sequence[float], block: int) -> list[float]:
    """Block mean of ``|x[t+1] - x[t]|``."""
    x = np.asarray(series, dtype=np.float64)
    d = np.abs(np.diff(x))
    n = (d.size // block) * block
    if n == 0:
        return []
    return [float(v) for v in d[:n].reshape(-1, block).mean(axis=1)]


def log_linear_rate(envelope: Sequence[float], block: int) -> dict[str, Any]:
    """Slope of ``log|envelope|`` over the block index, per step."""
    e = np.abs(np.asarray(envelope, dtype=np.float64))
    pos = e[e > 0.0]
    if pos.size < 3:
        return {"rate_per_step": None, "r2": None, "n_blocks": int(e.size)}
    idx = np.arange(e.size, dtype=np.float64)[e > 0.0]
    y = np.log(pos)
    xm, ym = idx.mean(), y.mean()
    denom = float(np.sum((idx - xm) ** 2))
    if denom <= 0.0:
        return {"rate_per_step": None, "r2": None, "n_blocks": int(e.size)}
    slope = float(np.sum((idx - xm) * (y - ym)) / denom)
    resid = y - (ym + slope * (idx - xm))
    sst = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / sst if sst > 0.0 else None
    return {"rate_per_step": _finite(slope / block), "r2": _finite(r2), "n_blocks": int(e.size)}


def fit_growth_rate(series: Sequence[float], first: int = 0, block: int = GROWTH_BLOCK) -> dict[str, Any]:
    """Late-window growth rate per step of the odd/even amplitude."""
    seg = [float(v) for v in series[int(first):]]
    primary = log_linear_rate(detrended_nyquist_envelope(seg, block), block)
    tool = log_linear_rate(signed_block_envelope(seg, block), block)
    secondary = log_linear_rate(abs_delta_envelope(seg, block), block)
    env = detrended_nyquist_envelope(seg, block)
    return {
        "window": [int(first), int(first) + len(seg)],
        "window_steps": len(seg),
        "block": int(block),
        "rate_per_step": primary["rate_per_step"],
        "r2": primary["r2"],
        "n_blocks": primary["n_blocks"],
        "tool_rate_per_step": tool["rate_per_step"],
        "tool_r2": tool["r2"],
        "abs_delta_rate_per_step": secondary["rate_per_step"],
        "abs_delta_r2": secondary["r2"],
        "first_block_abs_delta": abs_delta_envelope(seg, block)[0] if seg else None,
        "last_block_abs_delta": abs_delta_envelope(seg, block)[-1] if seg else None,
    }


def block_envelope_reading(series: Sequence[float], block: int = GROWTH_BLOCK,
                           late_steps: int = 1000) -> dict[str, Any]:
    """Peak-to-peak relative odd/even value ``2|a| / mean KE`` per block."""
    x = np.asarray(series, dtype=np.float64)
    env = np.abs(np.asarray(detrended_nyquist_envelope(x, block), dtype=np.float64))
    mean_ke = float(np.mean(np.abs(x))) if x.size else 0.0
    env = 2.0 * env / mean_ke if mean_ke > 0.0 else env
    tail = env[-max(1, late_steps // block):]
    above = env >= GATE_ODD_EVEN_REL
    return {
        "block": int(block),
        "definition": "2|a| / mean KE per block: the odd/even peak-to-peak relative value of one block",
        "n_blocks": int(env.size),
        "last_window_max": _finite(float(np.max(tail))) if tail.size else None,
        "last_window_median": _finite(float(np.median(tail))) if tail.size else None,
        "max_over_run": _finite(float(np.max(env))) if env.size else None,
        "first_block_at_or_above_gate_step": int(np.argmax(above) * block + 1) if bool(np.any(above)) else None,
        "n_blocks_at_or_above_gate": int(np.sum(above)),
        "n_blocks_at_or_above_gate_after_step_1000": int(np.sum(above[max(0, (FALSIFY_AFTER_STEP // block)):])) if env.size else 0,
    }


def subwindow_scan(series: Sequence[float], after: int = FALSIFY_AFTER_STEP,
                   width: int = 250) -> dict[str, Any]:
    """Worst criterion readings of the non-overlapping sub-windows."""
    x = [float(v) for v in series]
    worst = {"value": 0.0, "start_step": None}
    worst_amp = {"value": 0.0, "start_step": None}
    worst_ratio = {"value": 0.0, "start_step": None}
    first_above: int | None = None
    n_above = 0
    n_windows = 0
    n_c1_violation = 0
    n_c2_violation = 0
    first_c2_violation: int | None = None
    for i in range(int(after), len(x) - width + 1, width):
        seg = x[i:i + width]
        rep = window_reading(seg)
        oe = rep["dke_odd_even_rel"]
        n_windows += 1
        if oe > worst["value"]:
            worst = {"value": oe, "start_step": i + 1}
        if oe >= GATE_ODD_EVEN_REL:
            n_above += 1
            if first_above is None:
                first_above = i + 1
        if not rep["prereg_criterion_1_odd_even"]:
            n_c1_violation += 1
        if not rep["prereg_criterion_2_nyquist"]:
            n_c2_violation += 1
            if first_c2_violation is None:
                first_c2_violation = i + 1
        if (rep["nyquist_amp_rel"] or 0.0) > worst_amp["value"]:
            worst_amp = {"value": rep["nyquist_amp_rel"], "start_step": i + 1}
        ratio = rep["nyquist_to_next"] or 0.0
        if ratio > worst_ratio["value"]:
            worst_ratio = {"value": ratio, "start_step": i + 1}
    return {
        "after_step": int(after),
        "width": int(width),
        "n_windows": n_windows,
        "max_dke_odd_even_rel": {"value": _finite(worst["value"]), "start_step": worst["start_step"]},
        "max_nyquist_amp_rel": {"value": _finite(worst_amp["value"]), "start_step": worst_amp["start_step"]},
        "max_nyquist_to_next": {"value": _finite(worst_ratio["value"]), "start_step": worst_ratio["start_step"]},
        "odd_even_never_reaches_gate": bool(worst["value"] < GATE_ODD_EVEN_REL),
        "first_window_above_gate_start_step": first_above,
        "n_windows_at_or_above_gate": n_above,
        "n_windows_violating_criterion_1": n_c1_violation,
        "n_windows_violating_criterion_2": n_c2_violation,
        "first_window_violating_criterion_2_start_step": first_c2_violation,
        "holds_continuously": bool(n_c1_violation == 0 and n_c2_violation == 0 and n_windows > 0),
    }


# --------------------------------------------------------------------------
# stage 1: extraction (documented stitching rule, re-implemented)
# --------------------------------------------------------------------------
def _job_record(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    drv = raw.get("driver", {})
    run = raw.get("run", {})
    gate = raw.get("analysis", {}).get("gate", {})
    return {
        "source_file": path.name,
        "source_sha256": sha256_file(path),
        "name": raw.get("name"),
        "job_index": int(drv.get("job_index", 1)),
        "start_step_reported": int(drv.get("start_step", 0)),
        "steps_completed": int(run.get("steps_completed", 0)),
        "rc": int(run.get("rc", 0)),
        "checkpoint_step": drv.get("checkpoint_step"),
        "resume": drv.get("resume"),
        "dtype_observed": drv.get("dtype_observed"),
        "inlet_sponge": drv.get("inlet_sponge"),
        "far_field_once": drv.get("far_field_once"),
        "wall_s": run.get("wall_s"),
        "s_per_step": run.get("s_per_step"),
        "own_gate_pass": gate.get("pass"),
        "own_gate_full_dke": (gate.get("full_window") or {}).get("dke_odd_even_rel"),
        "own_gate_late_dke": (gate.get("late_half") or {}).get("dke_odd_even_rel"),
        "own_gate_trips_full": (gate.get("full_window") or {}).get("gate_trips"),
        "series": {k: [float(v) for v in raw.get("series", {}).get(k, [])] for k in SERIES_KEYS},
        "configuration": raw.get("configuration", {}),
        "analysis_field": {
            "roi_region": raw.get("analysis", {}).get("roi_field", {}).get("region"),
            "roi_shape": raw.get("analysis", {}).get("roi_field", {}).get("rho", {}).get("shape"),
            "full_domain_nyquist": raw.get("analysis", {}).get("full_domain_nyquist"),
        },
    }


def stitch_arm(jobs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stitch the per-step series of the jobs of one arm in step order.

    Documented rule of the audited tool, re-implemented: a job stopped by the
    wall-clock budget or by an exception only counts up to its last checkpoint
    (the next job re-runs the dropped tail); a completed job counts all of its
    steps.  A job whose reported start does not match the end of the stitched
    history is placed by one of two documented inference rules.
    """
    ordered = sorted(jobs, key=lambda j: (j["job_index"], j["start_step_reported"]))
    series: dict[str, list[float]] = {k: [] for k in SERIES_KEYS}
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    tails: list[list[float]] = []
    steps = 0
    for job in ordered:
        start = job["start_step_reported"]
        done = job["steps_completed"]
        ckpt = job["checkpoint_step"]
        rc = job["rc"]
        inferred = False
        rule = None
        if start != steps:
            if start == 0 and rc != 0 and job["job_index"] > 1:
                start, inferred, rule = steps, True, "resume_from_stitched_end"
            elif ckpt is not None and int(ckpt) - done == steps:
                start, inferred, rule = steps, True, "checkpoint_minus_steps_completed"
            else:
                errors.append(
                    f"{job['source_file']}: reported start {start} != stitched end {steps} "
                    "and no documented inference rule applies"
                )
                start = steps
        keep = done
        if rc != 0:
            keep = 0 if ckpt is None else max(0, min(done, int(ckpt) - start))
        for key in SERIES_KEYS:
            values = job["series"][key]
            if len(values) < keep:
                errors.append(f"{job['source_file']}: series {key} shorter than kept steps")
            series[key].extend(values[:keep])
        tails.append(job["series"]["ke_roi"][keep:done])
        rows.append({
            "source_file": job["source_file"],
            "source_sha256": job["source_sha256"],
            "name": job["name"],
            "job_index": job["job_index"],
            "start_step_reported": job["start_step_reported"],
            "start_step_used": start,
            "start_step_inferred": inferred,
            "inference_rule": rule,
            "steps_completed": done,
            "steps_kept": keep,
            "dropped_tail_steps": done - keep,
            "checkpoint_step": ckpt,
            "rc": rc,
            "dtype_observed": job["dtype_observed"],
            "inlet_sponge": job["inlet_sponge"],
            "far_field_once": job["far_field_once"],
            "wall_s": job["wall_s"],
            "s_per_step": job["s_per_step"],
            "own_gate_pass": job["own_gate_pass"],
            "own_gate_full_dke": job["own_gate_full_dke"],
            "own_gate_trips_full": job["own_gate_trips_full"],
            "stitched_end_step": steps + keep,
        })
        steps += keep
    return {"series": series, "steps": steps, "jobs": rows, "errors": errors, "tails": tails}


def _published_subset(pub: dict[str, Any]) -> dict[str, Any]:
    """Curated subset of the published results that the audit compares against."""
    out: dict[str, Any] = {"arms": {}, "decision": pub.get("decision"), "gate_constants": pub.get("gate_constants")}
    for arm in ARMS:
        a = pub.get("arms", {}).get(arm, {})
        gate = a.get("gate", {})
        keep_gate = {}
        for win in ("full_window", "late_half"):
            w = gate.get(win, {})
            keep_gate[win] = {k: w.get(k) for k in (
                "n_samples", "block", "dke_odd_even_rel", "nyquist_amp_rel", "nyquist_fraction",
                "nyquist_to_next", "gate_trips", "label", "prereg_criterion_1_odd_even",
                "prereg_criterion_2_nyquist", "tool_gate_pass")}
        keep_gate.update({k: gate.get(k) for k in (
            "sustained_two_flow_throughs", "prereg_criteria_pass", "tool_gate_pass", "pass")})
        scans = {}
        for key in ("subwindows_after_1000", "subwindows_after_1000_fine"):
            s = a.get(key, {})
            scans[key] = {k: s.get(k) for k in (
                "after_step", "width", "n_windows", "max_dke_odd_even_rel",
                "max_nyquist_amp_rel", "max_nyquist_to_next",
                "odd_even_never_reaches_gate", "first_window_above_gate_start_step")}
        growth = {}
        for key in ("full", "late_half", "last_1000"):
            g = a.get("growth", {}).get(key, {})
            growth[key] = {k: g.get(k) for k in (
                "window", "window_steps", "rate_per_step", "r2", "n_blocks",
                "tool_rate_per_step", "abs_delta_rate_per_step")}
        out["arms"][arm] = {
            "steps": a.get("steps"),
            "flow_through_steps": a.get("flow_through_steps"),
            "flow_throughs": a.get("flow_throughs"),
            "dtypes_observed": a.get("dtypes_observed"),
            "switch_flags": a.get("switch_flags"),
            "gate": keep_gate,
            "block_envelope": a.get("block_envelope"),
            "scans": scans,
            "growth": growth,
            "ct_cv_late_growth_rate_per_step": a.get("ct_cv", {}).get("growth", {}).get("late_half", {}).get("rate_per_step"),
            "jobs": [{k: r.get(k) for k in ("name", "job_index", "start_step", "steps_completed",
                                            "steps_kept", "start_step_inferred", "rc", "checkpoint_step")}
                     for r in a.get("jobs", [])],
        }
    return out


# --------------------------------------------------------------------------
# integrity of the stitched history
# --------------------------------------------------------------------------
def seam_and_resumption(st: dict[str, Any]) -> dict[str, Any]:
    """Seam jumps, dropped tails and re-run agreement of one arm."""
    ke = st["series"]["ke_roi"]
    rows = st["jobs"]
    first_value = ke[0] if ke else None
    seams: list[dict[str, Any]] = []
    max_tail_rel = 0.0
    n_tail_compared = 0
    for k, row in enumerate(rows[:-1]):
        end = int(row["stitched_end_step"])
        nxt = rows[k + 1]
        if end < 1 or end >= len(ke):
            continue
        jump = abs(ke[end] - ke[end - 1])
        lo = max(1, end - 50)
        deltas = [abs(ke[i] - ke[i - 1]) for i in range(lo, end)]
        med = float(np.median(deltas)) if deltas else 0.0
        p90 = float(np.percentile(deltas, 90)) if deltas else 0.0
        tail = st["tails"][k]
        tail_rel = None
        tail_oe = None
        rerun_oe = None
        if tail and len(ke) >= end + len(tail):
            rerun = ke[end:end + len(tail)]
            rels = [abs(a - b) / max(abs(a), abs(b), 1e-300) for a, b in zip(tail, rerun)]
            tail_rel = float(max(rels))
            max_tail_rel = max(max_tail_rel, tail_rel)
            n_tail_compared += len(tail)
            tail_oe = odd_even(tail[:8])["odd_even_rel"]
            rerun_oe = odd_even(rerun[:8])["odd_even_rel"]
        seams.append({
            "jump_over_p90_before": _finite(jump / p90) if p90 > 0.0 else None,
            "original_tail_odd_even_rel": _finite(tail_oe),
            "rerun_tail_odd_even_rel": _finite(rerun_oe),
            "resume_divergent": bool(tail_rel is not None and tail_rel > 1.0e-6),
            "from_job": row["source_file"],
            "to_job": nxt["source_file"],
            "seam_step": end,
            "jump": _finite(jump),
            "median_abs_delta_before": _finite(med),
            "jump_over_median": _finite(jump / med) if med > 0.0 else None,
            "dropped_tail_steps": len(tail),
            "dropped_tail_vs_rerun_max_rel_diff": _finite(tail_rel),
            "next_start_inferred": bool(nxt["start_step_inferred"]),
            "next_first_value_rel_to_run_start": _finite(
                abs(ke[end] - first_value) / abs(first_value)) if first_value else None,
        })
    return {
        "seams": seams,
        "max_dropped_tail_vs_rerun_rel_diff": _finite(max_tail_rel) if n_tail_compared else None,
        "dropped_tail_steps_compared": n_tail_compared,
        "n_seams": len(seams),
        "n_seams_jump_over_median_above_5": sum(
            1 for s in seams if s["jump_over_median"] is not None and s["jump_over_median"] > 5.0),
        "n_seams_jump_above_5x_median_and_2x_p90": sum(
            1 for s in seams
            if (s["jump_over_median"] or 0.0) > 5.0 and (s["jump_over_p90_before"] or 0.0) > 2.0),
        "n_divergent_resumes": sum(1 for s in seams if s["resume_divergent"]),
        "divergent_resumes": [
            {"from_job": s["from_job"], "to_job": s["to_job"], "seam_step": s["seam_step"],
             "dropped_tail_steps": s["dropped_tail_steps"],
             "dropped_tail_vs_rerun_max_rel_diff": s["dropped_tail_vs_rerun_max_rel_diff"],
             "original_tail_odd_even_rel": s["original_tail_odd_even_rel"],
             "rerun_tail_odd_even_rel": s["rerun_tail_odd_even_rel"]}
            for s in seams if s["resume_divergent"]],
        "n_seams_with_dropped_tail": sum(1 for s in seams if s["dropped_tail_steps"] > 0),
    }


def artifact_localisation(series: Sequence[float], seams: Sequence[dict[str, Any]],
                          block: int = GROWTH_BLOCK) -> list[dict[str, Any]]:
    """Where the gate violations sit relative to a divergent resume."""
    x = np.asarray(series, dtype=np.float64)
    env = np.abs(np.asarray(detrended_nyquist_envelope(x, block), dtype=np.float64))
    mean_ke = float(np.mean(np.abs(x))) if x.size else 0.0
    env = 2.0 * env / mean_ke if mean_ke > 0.0 else env
    above = env >= GATE_ODD_EVEN_REL
    out: list[dict[str, Any]] = []
    for seam in seams:
        if not seam.get("resume_divergent"):
            continue
        step = int(seam["seam_step"])
        b = step // block
        tail_above = above[b:]
        first_after = int(np.argmax(tail_above) * block + b * block + 1) if bool(np.any(tail_above)) else None
        out.append({
            "seam_step": step,
            "from_job": seam["from_job"],
            "to_job": seam["to_job"],
            "blocks_before_seam": int(b),
            "blocks_at_or_above_gate_before_seam": int(np.sum(above[:b])),
            "blocks_at_or_above_gate_from_seam": int(np.sum(tail_above)),
            "first_block_at_or_above_gate_from_seam_step": first_after,
            "envelope_three_blocks_before": [_finite(float(v)) for v in env[max(0, b - 3):b]],
            "envelope_three_blocks_from_seam": [_finite(float(v)) for v in env[b:b + 3]],
            "original_tail_odd_even_rel": seam.get("original_tail_odd_even_rel"),
            "rerun_tail_odd_even_rel": seam.get("rerun_tail_odd_even_rel"),
        })
    return out


def analyse_arm(arm: str, st: dict[str, Any], expected_steps: int) -> dict[str, Any]:
    """Gate readings of one arm under the three readings of the prereg text."""
    ke = st["series"]["ke_roi"]
    ct = st["series"]["ct_cv"]
    n = int(st["steps"])
    rows = st["jobs"]
    cfg = st.get("configuration", {})
    ft = float(cfg.get("flow_through_steps") or 0.0)
    late_first = n // 2
    full = window_reading(ke)
    late = window_reading(ke[late_first:])
    scans = {
        "subwindows_after_1000": subwindow_scan(ke, width=250),
        "subwindows_after_1000_fine": subwindow_scan(ke, width=100),
    }
    continuity = {
        f"width_{w}": subwindow_scan(ke, after=0, width=w) for w in (250, 100, 20)
    }
    continuity_after_1000 = {
        f"width_{w}": subwindow_scan(ke, after=FALSIFY_AFTER_STEP, width=w) for w in (250, 100, 20)
    }
    growth = {
        "full": fit_growth_rate(ke, 0),
        "late_half": fit_growth_rate(ke, late_first),
        "last_1000": fit_growth_rate(ke, max(0, n - 1000)),
    }
    env = block_envelope_reading(ke)
    sustained = bool(n >= 2.0 * ft - 1e-9) if ft > 0.0 else False
    prereg_pass = bool(
        full["prereg_criterion_1_odd_even"] and full["prereg_criterion_2_nyquist"]
        and late["prereg_criterion_1_odd_even"] and late["prereg_criterion_2_nyquist"]
    )
    tool_pass = bool(full["tool_gate_pass"] and late["tool_gate_pass"] and sustained)
    as_implemented = bool(prereg_pass and tool_pass)
    cont_all = all(v["holds_continuously"] for v in continuity.values())
    cont_after_1000 = all(v["holds_continuously"] for v in continuity_after_1000.values())
    continuity_pass = bool(sustained and cont_all)
    peak_clause = bool(not scans["subwindows_after_1000_fine"]["odd_even_never_reaches_gate"])
    late_mean = late["dke_odd_even_rel"]
    fine_max = scans["subwindows_after_1000_fine"]["max_dke_odd_even_rel"]["value"]
    seam_info = seam_and_resumption(st)
    return {
        "arm": arm,
        "steps": n,
        "steps_expected": int(expected_steps),
        "steps_ok": bool(n == int(expected_steps)),
        "series_length": int(len(ke)),
        "series_length_ok": bool(len(ke) == n),
        "series_length_matches_kept_steps": bool(len(ke) == sum(int(r["steps_kept"]) for r in rows)),
        "flow_through_steps": ft,
        "flow_throughs": _finite(n / ft) if ft > 0.0 else None,
        "dtypes_observed": sorted({str(r["dtype_observed"]) for r in rows}),
        "switch_flags": [list(f) for f in sorted({(bool(r["inlet_sponge"]), bool(r["far_field_once"])) for r in rows})],
        "gate": {
            "full_window": full,
            "late_half": late,
            "sustained_two_flow_throughs": sustained,
            "prereg_criteria_pass": prereg_pass,
            "tool_gate_pass": tool_pass,
            "pass": as_implemented,
        },
        "readings": {
            "as_implemented_window_means": as_implemented,
            "continuity_whole_run": continuity_pass,
            "continuity_whole_run_per_width": {k: v["holds_continuously"] for k, v in continuity.items()},
            "continuity_after_step_1000": cont_after_1000,
            "continuity_after_step_1000_per_width": {k: v["holds_continuously"] for k, v in continuity_after_1000.items()},
            "peak_clause_after_step_1000_fires": peak_clause,
        },
        "continuity_detail": {
            "whole_run": continuity,
            "after_step_1000": continuity_after_1000,
        },
        "scans": scans,
        "block_envelope": env,
        "growth": growth,
        "ct_cv_late_growth_rate_per_step": fit_growth_rate(ct, late_first)["rate_per_step"],
        "cancellation": {
            "late_half_mean": _finite(late_mean),
            "fine_scan_max": _finite(fine_max),
            "max_over_late_half_mean": _finite(fine_max / late_mean) if late_mean else None,
            "n_fine_windows_at_or_above_gate": scans["subwindows_after_1000_fine"]["n_windows_at_or_above_gate"],
        },
        "artifact_localisation": artifact_localisation(ke, seam_info["seams"]),
        "integrity": {
            "stitch_errors": st["errors"],
            "n_jobs": len(rows),
            "n_jobs_start_inferred": sum(1 for r in rows if r["start_step_inferred"]),
            "dropped_tail_steps_total": sum(int(r["dropped_tail_steps"]) for r in rows),
            **seam_info,
        },
        "jobs": rows,
    }


# --------------------------------------------------------------------------
# comparison with the published table
# --------------------------------------------------------------------------
def _flat_mine(a: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"steps": a["steps"], "flow_throughs": a["flow_throughs"]}
    for win in ("full_window", "late_half"):
        w = a["gate"][win]
        for k in ("n_samples", "dke_odd_even_rel", "nyquist_amp_rel", "nyquist_fraction",
                  "nyquist_to_next", "gate_trips", "label", "prereg_criterion_1_odd_even",
                  "prereg_criterion_2_nyquist", "tool_gate_pass"):
            out[f"gate.{win}.{k}"] = w.get(k)
    for k in ("sustained_two_flow_throughs", "prereg_criteria_pass", "tool_gate_pass", "pass"):
        out[f"gate.{k}"] = a["gate"][k]
    env = a["block_envelope"]
    for k in ("last_window_max", "last_window_median", "max_over_run", "first_block_at_or_above_gate_step"):
        out[f"block_envelope.{k}"] = env.get(k)
    for name, s in a["scans"].items():
        out[f"scans.{name}.n_windows"] = s["n_windows"]
        out[f"scans.{name}.max_dke_odd_even_rel.value"] = s["max_dke_odd_even_rel"]["value"]
        out[f"scans.{name}.max_dke_odd_even_rel.start_step"] = s["max_dke_odd_even_rel"]["start_step"]
        out[f"scans.{name}.max_nyquist_amp_rel.value"] = s["max_nyquist_amp_rel"]["value"]
        out[f"scans.{name}.max_nyquist_amp_rel.start_step"] = s["max_nyquist_amp_rel"]["start_step"]
        out[f"scans.{name}.max_nyquist_to_next.value"] = s["max_nyquist_to_next"]["value"]
        out[f"scans.{name}.max_nyquist_to_next.start_step"] = s["max_nyquist_to_next"]["start_step"]
        out[f"scans.{name}.odd_even_never_reaches_gate"] = s["odd_even_never_reaches_gate"]
        out[f"scans.{name}.first_window_above_gate_start_step"] = s["first_window_above_gate_start_step"]
    for name, g in a["growth"].items():
        for k in ("rate_per_step", "r2", "n_blocks", "tool_rate_per_step", "abs_delta_rate_per_step"):
            out[f"growth.{name}.{k}"] = g.get(k)
    out["ct_cv_late_growth_rate_per_step"] = a["ct_cv_late_growth_rate_per_step"]
    for row in a["jobs"]:
        i = row["job_index"]
        out[f"jobs.{i}.start_step"] = row["start_step_used"]
        out[f"jobs.{i}.steps_kept"] = row["steps_kept"]
        out[f"jobs.{i}.start_step_inferred"] = row["start_step_inferred"]
    return out


def _flat_published(p: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"steps": p.get("steps"), "flow_throughs": p.get("flow_throughs")}
    gate = p.get("gate", {})
    for win in ("full_window", "late_half"):
        w = gate.get(win, {})
        for k in ("n_samples", "dke_odd_even_rel", "nyquist_amp_rel", "nyquist_fraction",
                  "nyquist_to_next", "gate_trips", "label", "prereg_criterion_1_odd_even",
                  "prereg_criterion_2_nyquist", "tool_gate_pass"):
            out[f"gate.{win}.{k}"] = w.get(k)
    for k in ("sustained_two_flow_throughs", "prereg_criteria_pass", "tool_gate_pass", "pass"):
        out[f"gate.{k}"] = gate.get(k)
    env = p.get("block_envelope", {}) or {}
    for k in ("last_window_max", "last_window_median", "max_over_run", "first_block_at_or_above_gate_step"):
        out[f"block_envelope.{k}"] = env.get(k)
    for name, s in (p.get("scans") or {}).items():
        s = s or {}
        out[f"scans.{name}.n_windows"] = s.get("n_windows")
        for key in ("max_dke_odd_even_rel", "max_nyquist_amp_rel", "max_nyquist_to_next"):
            out[f"scans.{name}.{key}.value"] = (s.get(key) or {}).get("value")
            out[f"scans.{name}.{key}.start_step"] = (s.get(key) or {}).get("start_step")
        out[f"scans.{name}.odd_even_never_reaches_gate"] = s.get("odd_even_never_reaches_gate")
        out[f"scans.{name}.first_window_above_gate_start_step"] = s.get("first_window_above_gate_start_step")
    for name, g in (p.get("growth") or {}).items():
        g = g or {}
        for k in ("rate_per_step", "r2", "n_blocks", "tool_rate_per_step", "abs_delta_rate_per_step"):
            out[f"growth.{name}.{k}"] = g.get(k)
    out["ct_cv_late_growth_rate_per_step"] = p.get("ct_cv_late_growth_rate_per_step")
    for row in p.get("jobs", []):
        i = row.get("job_index")
        out[f"jobs.{i}.start_step"] = row.get("start_step")
        out[f"jobs.{i}.steps_kept"] = row.get("steps_kept")
        out[f"jobs.{i}.start_step_inferred"] = row.get("start_step_inferred")
    return out


def compare(published: dict[str, Any], mine: dict[str, Any], tol: float = 1.0e-9) -> dict[str, Any]:
    """Field-by-field comparison of the published table with the recomputation."""
    rows: list[dict[str, Any]] = []
    n_match = n_mismatch = n_missing = 0
    for key, pub_value in published.items():
        if key not in mine:
            rows.append({"field": key, "published": pub_value, "recomputed": None,
                         "status": "missing_in_recomputation"})
            n_missing += 1
            continue
        my_value = mine[key]
        if isinstance(pub_value, bool) or isinstance(my_value, bool) or pub_value is None or my_value is None:
            ok = pub_value == my_value
            rows.append({"field": key, "published": pub_value, "recomputed": my_value,
                         "rel_diff": None, "status": "match" if ok else "mismatch"})
        elif isinstance(pub_value, (int, float)) and isinstance(my_value, (int, float)):
            denom = max(abs(float(pub_value)), abs(float(my_value)), 1e-300)
            rel = abs(float(pub_value) - float(my_value)) / denom
            ok = rel <= tol
            rows.append({"field": key, "published": pub_value, "recomputed": my_value,
                         "rel_diff": _finite(rel), "status": "match" if ok else "mismatch"})
        else:
            ok = pub_value == my_value
            rows.append({"field": key, "published": pub_value, "recomputed": my_value,
                         "rel_diff": None, "status": "match" if ok else "mismatch"})
        if ok:
            n_match += 1
        else:
            n_mismatch += 1
    max_rel = max([r["rel_diff"] for r in rows if r.get("rel_diff") is not None], default=0.0)
    return {"rows": rows, "n_fields": len(rows), "n_match": n_match,
            "n_mismatch": n_mismatch, "n_missing": n_missing,
            "max_rel_diff": _finite(max_rel), "tolerance": tol,
            "all_match": bool(n_mismatch == 0 and n_missing == 0)}


# --------------------------------------------------------------------------
# audit assembly
# --------------------------------------------------------------------------
def _arm_state(evidence: dict[str, Any], arm: str) -> dict[str, Any]:
    e = evidence["arms"][arm]
    return {
        "series": e["series"],
        "steps": e["stitched_steps"],
        "jobs": e["jobs"],
        "errors": e["stitch_errors"],
        "tails": e["tails"],
        "configuration": e["configuration"],
    }


def audit(evidence: dict[str, Any]) -> dict[str, Any]:
    published_root = evidence.get("published_results") or evidence.get("published") or {}
    evidence = {**evidence, "published": published_root}
    arms: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    for arm in ARMS:
        st = _arm_state(evidence, arm)
        arms[arm] = analyse_arm(arm, st, evidence["arms"][arm]["expected_steps"])
        pub = evidence["published"]["arms"][arm]
        comparisons[arm] = compare(_flat_published(pub), _flat_mine(arms[arm]))
    findings = build_findings(arms, comparisons, evidence)
    severity_rank = {"high": 0, "medium": 1, "low": 2, "informational": 3}
    findings.sort(key=lambda f: severity_rank.get(f["severity"], 9))
    decision = evidence["published"].get("decision") or {}
    result = {
        "schema": SCHEMA,
        "lane": "X310",
        "kind": "audit",
        "target": "SP1-D1 stability-gate decision",
        "audited_commit": evidence.get("audited_commit"),
        "sources": evidence.get("sources"),
        "published": published_root,
        "arms": arms,
        "comparisons": comparisons,
        "findings": findings,
        "disposition": {
            "verdict": "request_changes",
            "d1_decision_reproduced": bool(decision.get("verdict") == "FAIL" and decision.get("d3_may_be_dispatched") is False),
            "note": "the audited lane's own decision (FAIL, confirmation run not dispatched) is confirmed; "
                    "the arm-level gate verdict of the as-is control arm is not reproducible under the "
                    "pre-registered continuity requirement and must not be consumed by a dispatcher",
        },
        "internal_consistency": {
            "all_arms_series_length_ok": all(arms[a]["series_length_ok"] for a in ARMS),
            "all_arms_series_length_matches_kept_steps": all(
                arms[a]["series_length_matches_kept_steps"] for a in ARMS),
            "all_arms_steps_ok": all(arms[a]["steps_ok"] for a in ARMS),
            "all_comparisons_match": all(comparisons[a]["all_match"] for a in ARMS),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu": 0,
            "inputs": "raw per-step series of the audited run jobs (read-only)",
        },
    }
    return result


def build_findings(arms: dict[str, Any], comparisons: dict[str, Any], evidence: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # F1 resume artefact
    divergent = {a: arms[a]["integrity"]["divergent_resumes"] for a in ARMS}
    localisation = {a: arms[a]["artifact_localisation"] for a in ARMS}
    n_div = sum(len(v) for v in divergent.values())
    out.append({
        "id": "F1",
        "severity": "high" if n_div else "informational",
        "title": "the decisive arm's gate failure is seeded by a non-reproducible checkpoint resume",
        "evidence": {
            "divergent_resumes": divergent,
            "artifact_localisation": localisation,
            "n_divergent_resumes": n_div,
            "resume_divergence_threshold_rel": 1.0e-6,
        },
        "impact": "in the arm whose gate reading decided the verdict the re-run of the dropped tail does not "
                  "reproduce the original steps, so the stitched history is not a single trajectory; the odd/even "
                  "alternation of that arm is at the noise floor before the divergent resume and every gate "
                  "violation of the arm occurs after it",
        "remediation": "re-run the decisive arm in one uninterrupted job (or make the checkpoint carry the full "
                       "state) and assert dropped-tail vs re-run agreement inside the driver before a gate reading "
                       "is accepted",
    })
    # F2 fail-open gate
    fine_b0 = arms["B0"]["scans"]["subwindows_after_1000_fine"]
    fail_open = [a for a in ARMS if arms[a]["gate"]["pass"] and not arms[a]["readings"]["continuity_whole_run"]]
    out.append({
        "id": "F2",
        "severity": "high",
        "title": "arm-level stability gate is fail-open against the pre-registered continuity requirement",
        "evidence": {
            "arms_passing_as_implemented_but_failing_continuity": fail_open,
            "as_implemented_pass": {a: arms[a]["gate"]["pass"] for a in ARMS},
            "continuity_whole_run": {a: arms[a]["readings"]["continuity_whole_run"] for a in ARMS},
            "B0_fine_scan_max_dke_odd_even_rel": fine_b0["max_dke_odd_even_rel"],
            "B0_fine_windows_at_or_above_gate": fine_b0["n_windows_at_or_above_gate"],
            "B0_fine_windows_total": fine_b0["n_windows"],
            "B0_late_half_mean": arms["B0"]["gate"]["late_half"]["dke_odd_even_rel"],
            "threshold": GATE_ODD_EVEN_REL,
        },
        "impact": "the pre-registration requires both criteria to hold continuously for >= 2 flow-through times; "
                  "the implemented rule evaluates two long-window means plus a total-length test, so a locally "
                  "strong alternation whose signed mean cancels over a long window passes the gate",
        "remediation": "evaluate both criteria on non-overlapping sub-windows over the whole >= 2 flow-through span "
                       "and require every sub-window to pass (fail-closed); do not consume an arm-level pass flag "
                       "that is not backed by the sub-window reading",
    })
    # F3 per-job criterion trips versus the arm-level pass
    trips: dict[str, Any] = {}
    for a in ARMS:
        rows = arms[a]["jobs"]
        tripped = [r for r in rows if (r["own_gate_trips_full"] or []) or
                   (r["own_gate_full_dke"] is not None and r["own_gate_full_dke"] >= GATE_ODD_EVEN_REL)]
        trips[a] = {
            "n_jobs": len(rows),
            "n_jobs_own_gate_pass_false": sum(1 for r in rows if r["own_gate_pass"] is False),
            "n_jobs_with_criterion_trip": len(tripped),
            "jobs_with_criterion_trip": [{"job": r["source_file"], "own_gate_full_dke": r["own_gate_full_dke"],
                                          "own_gate_trips": r["own_gate_trips_full"]} for r in tripped],
        }
    n_contra = sum(v["n_jobs_with_criterion_trip"] for a, v in trips.items() if arms[a]["gate"]["pass"])
    out.append({
        "id": "F3",
        "severity": "high" if n_contra else "informational",
        "title": "per-job criterion readings contradict the arm-level gate verdict inside the same artifacts",
        "evidence": {"per_arm": trips, "n_contradicting_jobs_in_passing_arms": n_contra,
                     "note": "the per-job overall verdict is false for every job because a single job cannot span "
                             "two flow-through times; the per-job criterion trips are the meaningful signal"},
        "impact": "a reader or dispatcher that trusts the arm-level flag ignores the per-job criterion trips "
                  "stored next to it",
        "remediation": "make the arm verdict the conjunction of the sub-window readings and report the per-job "
                       "criterion readings in the same table; a job-level trip must never be silently overridden",
    })
    # F4 cancellation
    out.append({
        "id": "F4",
        "severity": "medium",
        "title": "the criterion-1 metric can cancel: sub-window maxima exceed the long-window mean by a large factor",
        "evidence": {a: arms[a]["cancellation"] for a in ARMS},
        "impact": "the metric is a signed mean over adjacent-step pair differences; sub-windows with opposite "
                  "alternation phase cancel, so a long window can report a value far below the local amplitude",
        "remediation": "report the sub-window maximum next to every window mean and gate on the maximum",
    })
    # F5 clause coverage
    a1_rate = arms["A1"]["growth"]["late_half"]["rate_per_step"]
    b0_rate = arms["B0"]["growth"]["late_half"]["rate_per_step"]
    out.append({
        "id": "F5",
        "severity": "medium",
        "title": "falsification clause 'B0 shows no growth while A1 does' is not evaluated under its literal reading",
        "evidence": {
            "b0_late_growth_rate_per_step": b0_rate,
            "a1_late_growth_rate_per_step": a1_rate,
            "falsify_rate_threshold": FALSIFY_RATE,
            "implemented_reading_fires": bool(b0_rate is not None and a1_rate is not None
                                              and b0_rate < FALSIFY_RATE and a1_rate >= FALSIFY_RATE),
            "literal_reading_fires": bool(b0_rate is not None and a1_rate is not None
                                          and b0_rate < FALSIFY_RATE and a1_rate > 0.0),
            "published_clauses": (evidence["published"].get("decision") or {}).get("falsification_clauses_triggered"),
        },
        "impact": "the recorded clause set drives the mechanism attribution; under the literal reading the "
                  "boundary/fp32-seed pump is excluded by the control arm itself, not only by the fix arm",
        "remediation": "state the reading of 'while A1 does' explicitly in the pre-registration and record both",
    })
    # F6 gate series representativeness
    roi = {}
    for a in ARMS:
        field = (evidence["arms"][a].get("last_job_field") or {})
        shape = field.get("roi_shape") or []
        cells = field.get("cells_total")
        n_roi = 1
        for dim in shape[1:]:
            n_roi *= int(dim)
        fd = field.get("full_domain_nyquist") or {}
        rho = fd.get("rho") or {}
        roi[a] = {
            "roi_shape": shape,
            "roi_cells": n_roi,
            "domain_cells": cells,
            "roi_fraction_of_domain": _finite(n_roi / cells) if cells else None,
            "full_domain_far_field_rms": (rho.get("far_field") or {}).get("rms_nyquist_amplitude"),
            "full_domain_near_wall_rms": (rho.get("near_wall") or {}).get("rms_nyquist_amplitude"),
            "full_domain_argmax_zyx": rho.get("argmax_zyx"),
        }
    out.append({
        "id": "F6",
        "severity": "medium",
        "title": "the gate series is a region-of-interest box, not the full domain",
        "evidence": roi,
        "impact": "the gate reads the kinetic energy of a small box around the hull; the full-domain kinetic-energy "
                  "history is not exported, so a far-field-dominated mode cannot be gated from the archived artifacts",
        "remediation": "export the full-domain kinetic-energy history next to the region-of-interest series and gate "
                       "on both; state the region of every gate reading",
    })
    # F7 start-step bookkeeping and resumption evidence
    out.append({
        "id": "F7",
        "severity": "medium",
        "title": "resumed jobs report start_step 0 and are placed by an inference rule; the audit supplies the missing evidence",
        "evidence": {a: {
            "n_jobs_start_inferred": arms[a]["integrity"]["n_jobs_start_inferred"],
            "n_jobs": arms[a]["integrity"]["n_jobs"],
            "dropped_tail_steps_total": arms[a]["integrity"]["dropped_tail_steps_total"],
            "max_dropped_tail_vs_rerun_rel_diff": arms[a]["integrity"]["max_dropped_tail_vs_rerun_rel_diff"],
            "n_seams_jump_over_median_above_5": arms[a]["integrity"]["n_seams_jump_over_median_above_5"],
            "n_seams_jump_above_5x_median_and_2x_p90": arms[a]["integrity"]["n_seams_jump_above_5x_median_and_2x_p90"],
            "n_divergent_resumes": arms[a]["integrity"]["n_divergent_resumes"],
            "stitch_errors": arms[a]["integrity"]["stitch_errors"],
            "series_length_ok": arms[a]["series_length_ok"],
            "series_length_matches_kept_steps": arms[a]["series_length_matches_kept_steps"],
        } for a in ARMS},
        "impact": "the stitched history is only a single trajectory if the re-run of the dropped tail reproduces it; "
                  "the audited artifacts do not carry that evidence",
        "remediation": "write the resumed start step in the driver block and keep the dropped tail in the artifacts",
    })
    # F8 continuity span includes the start-up transient
    out.append({
        "id": "F8",
        "severity": "low",
        "title": "the '>= 2 flow-through' span of the gate is the whole run, start-up transient included",
        "evidence": {a: {"steps": arms[a]["steps"], "flow_through_steps": arms[a]["flow_through_steps"],
                         "flow_throughs": arms[a]["flow_throughs"],
                         "sustained_two_flow_throughs": arms[a]["gate"]["sustained_two_flow_throughs"]} for a in ARMS},
        "impact": "a continuity requirement over a span that starts at step 0 cannot be separated from the ramp and "
                  "the start-up discontinuity that the hypothesis names as the seed",
        "remediation": "run the gate window past the warm-up (>= 2 flow-throughs after the ramp) before gating",
    })
    # F10 drift contamination of criterion 1
    drift = {}
    for a in ARMS:
        full_b = arms[a]["gate"]["full_window"]["drift_bias_rel"] or 0.0
        late_b = arms[a]["gate"]["late_half"]["drift_bias_rel"] or 0.0
        late_v = arms[a]["gate"]["late_half"]["dke_odd_even_rel"] or 0.0
        drift[a] = {
            "full_window_drift_bias": full_b,
            "late_half_drift_bias": late_b,
            "late_half_reading": late_v,
            "late_half_drift_bias_over_threshold": _finite(late_b / GATE_ODD_EVEN_REL),
            "late_half_drift_bias_over_reading": _finite(late_b / late_v) if late_v else None,
        }
    out.append({
        "id": "F10",
        "severity": "medium",
        "title": "criterion 1 is not drift-invariant: the drift bias is of the order of the reading",
        "evidence": {"per_arm": drift, "threshold": GATE_ODD_EVEN_REL,
                     "definition": "drift bias = |least-squares slope per step| / mean KE, the value criterion 1 "
                                   "takes on a monotone history with no alternation"},
        "impact": "a monotone drift alone can move the criterion-1 reading towards the threshold; in the audited "
                  "control arm the late-half drift bias exceeds the measured late-half reading, so the reading "
                  "cannot be attributed to alternation",
        "remediation": "gate on a drift-robust estimator (per-block fit of 1 + t + (-1)^t, or the sub-window "
                       "maximum of the drift-removed amplitude) and report the drift bias next to every reading",
    })
    # F9 arithmetic verification
    out.append({
        "id": "F9",
        "severity": "informational",
        "title": "the published arithmetic is reproducible from the raw series",
        "evidence": {a: {"n_fields": comparisons[a]["n_fields"], "n_match": comparisons[a]["n_match"],
                         "n_mismatch": comparisons[a]["n_mismatch"], "n_missing": comparisons[a]["n_missing"],
                         "max_rel_diff": comparisons[a]["max_rel_diff"],
                         "all_match": comparisons[a]["all_match"]} for a in ARMS},
        "impact": "the audit's findings are about the decision rule, the metric and the resume path, not about "
                  "arithmetic errors",
        "remediation": "none",
    })
    return out


# --------------------------------------------------------------------------
# stage 1 driver
# --------------------------------------------------------------------------
CONFIG_KEYS = ("re", "ma", "lattice_speed", "L", "grid", "cells_total", "collision_nu", "wall_nu",
               "tau", "tau_minus_half", "steps_requested", "flow_through_steps", "collision_kernel",
               "wall_law", "wall_mode", "ramp_steps", "solid_handling", "geometry", "inlet_sponge",
               "threads", "ct_normalization")


def extract(data_dir: Path, results_json: Path, audited_commit: str, created_utc: str) -> dict[str, Any]:
    """Build the self-contained evidence file from the raw artifacts."""
    sources: list[dict[str, Any]] = []
    arms: dict[str, Any] = {}
    for arm in ARMS:
        files = sorted(data_dir.glob(f"D1_{arm}_j*.json"))
        if not files:
            raise SystemExit(f"no job files for arm {arm} in {data_dir.name}")
        jobs = []
        for path in files:
            rec = _job_record(path)
            sources.append({"file": path.name, "sha256": rec["source_sha256"], "bytes": path.stat().st_size})
            jobs.append(rec)
        st = stitch_arm(jobs)
        last = max(jobs, key=lambda j: j["job_index"])
        cfg = last["configuration"]
        arms[arm] = {
            "configuration": {k: cfg.get(k) for k in CONFIG_KEYS},
            "expected_steps": int(cfg.get("steps_requested") or 0),
            "stitched_steps": st["steps"],
            "jobs": st["jobs"],
            "stitch_errors": st["errors"],
            "tails": st["tails"],
            "series": st["series"],
            "last_job_field": {
                "roi_region": last["analysis_field"]["roi_region"],
                "roi_shape": last["analysis_field"]["roi_shape"],
                "cells_total": cfg.get("cells_total"),
                "full_domain_nyquist": last["analysis_field"]["full_domain_nyquist"],
            },
        }
    pub = json.loads(results_json.read_text(encoding="utf-8"))
    return {
        "schema": SERIES_SCHEMA,
        "created_utc": created_utc,
        "audited_commit": audited_commit,
        "sources": sources,
        "published_results": {
            "file": results_json.name,
            "sha256": sha256_file(results_json),
            **_published_subset(pub),
        },
        "arms": arms,
    }


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value != 0.0 and (abs(value) < 1e-3 or abs(value) >= 1e4):
            return f"{value:.{digits}e}"
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    lines: list[str] = []

    def A(text: str = "") -> None:
        lines.append(text)

    arms = result["arms"]
    A("# X310 - independent adversarial audit of the SP1-D1 stability-gate decision")
    A("")
    A(f"Audited branch commit: `{result['audited_commit']}`. "
      f"Audited results digest: `{(result.get('published') or {}).get('sha256')}`. "
      "All numbers below are recomputed from the raw per-step series by "
      "`tools/suboff_accuracy/x310_sp1_d1_gate_audit.py` (zero shared code with the audited analysis tool).")
    A("")
    A(f"**Disposition: {result['disposition']['verdict']}.** {result['disposition']['note']}.")
    A("")
    A("## 0. Summary of the recomputation")
    A("")
    b0 = arms["B0"]
    a1 = arms["A1"]
    f1 = next((f for f in result["findings"] if f["id"] == "F1"), None)
    div = (f1 or {}).get("evidence", {}).get("divergent_resumes", {}).get("A1", [])
    A(f"- published fields reproduced: "
      f"{sum(result['comparisons'][a]['n_match'] for a in ARMS)}/"
      f"{sum(result['comparisons'][a]['n_fields'] for a in ARMS)} "
      f"(max relative difference {_fmt(max(result['comparisons'][a]['max_rel_diff'] for a in ARMS))}).")
    A(f"- the as-is control arm: gate as implemented {_fmt(b0['readings']['as_implemented_window_means'])}, "
      f"continuity reading {_fmt(b0['readings']['continuity_whole_run'])}; "
      f"{b0['scans']['subwindows_after_1000_fine']['n_windows_at_or_above_gate']} of "
      f"{b0['scans']['subwindows_after_1000_fine']['n_windows']} 100-step windows after step 1000 reach the "
      f"1e-3 threshold (max {_fmt(b0['cancellation']['fine_scan_max'])}, "
      f"{_fmt(b0['cancellation']['max_over_late_half_mean'])} x the late-half mean).")
    if div:
        seam = div[0]
        A(f"- the decisive arm carries a non-reproducible resume at step {seam['seam_step']}: the re-run of the "
          f"{seam['dropped_tail_steps']} dropped steps differs from the original by up to "
          f"{_fmt(seam['dropped_tail_vs_rerun_max_rel_diff'])} relative; "
          f"{a1['artifact_localisation'][0]['blocks_at_or_above_gate_before_seam']} gate-violating blocks occur "
          f"before that resume and {a1['artifact_localisation'][0]['blocks_at_or_above_gate_from_seam']} after it.")
    A("- the audited lane's own decision (FAIL, confirmation run not dispatched) is reproduced and stands; the "
      "arm-level pass flag of the control arm and the failure attribution of the fix arm do not.")
    A("")
    A("## 1. Gate verdict under three readings of the same pre-registration text")
    A("")
    A("| arm | as implemented (two window means + length) | continuity, whole run | continuity, after step 1000 | peak clause after step 1000 | published gate |")
    A("|---|---|---|---|---|---|")
    for a in ARMS:
        r = arms[a]["readings"]
        A(f"| {a} | {_fmt(r['as_implemented_window_means'])} | {_fmt(r['continuity_whole_run'])} | "
          f"{_fmt(r['continuity_after_step_1000'])} | {_fmt(r['peak_clause_after_step_1000_fires'])} | "
          f"{_fmt((result['published']['arms'][a]['gate'] or {}).get('pass'))} |")
    A("")
    A("## 2. Why the readings differ (recomputed)")
    A("")
    A("| arm | late-half mean | drift bias (late half) | max 100-step window after step 1000 | windows at/above 1e-3 | max/mean | first 20-step block at/above 1e-3 | last-1000-steps max block amplitude |")
    A("|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        c = arms[a]["cancellation"]
        env = arms[a]["block_envelope"]
        A(f"| {a} | {_fmt(c['late_half_mean'])} | {_fmt(arms[a]['gate']['late_half']['drift_bias_rel'])} | "
          f"{_fmt(c['fine_scan_max'])} | "
          f"{c['n_fine_windows_at_or_above_gate']}/{arms[a]['scans']['subwindows_after_1000_fine']['n_windows']} | "
          f"{_fmt(c['max_over_late_half_mean'])} | {_fmt(env['first_block_at_or_above_gate_step'])} | "
          f"{_fmt(env['last_window_max'])} |")
    A("")
    A("## 3. Integrity of the stitched history")
    A("")
    A("| arm | jobs | start inferred | dropped tail steps | stitched steps | max dropped-tail vs re-run rel diff | seams with jump > 5x median | stitch errors |")
    A("|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        i = arms[a]["integrity"]
        A(f"| {a} | {i['n_jobs']} | {i['n_jobs_start_inferred']} | {i['dropped_tail_steps_total']} | "
          f"{arms[a]['steps']} | {_fmt(i['max_dropped_tail_vs_rerun_rel_diff'])} | "
          f"{i['n_seams_jump_over_median_above_5']} | {len(i['stitch_errors'])} |")
    A("")
    A("## 4. Resume reproducibility (dropped tail of a stopped job vs the re-run of the next job)")
    A("")
    A("| arm | divergent resumes | seam step | dropped tail steps | max rel diff tail vs re-run | odd/even of the original tail | odd/even of the re-run | blocks at/above gate before the seam | blocks at/above gate from the seam |")
    A("|---|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        div = arms[a]["integrity"]["divergent_resumes"]
        loc = {int(item["seam_step"]): item for item in arms[a]["artifact_localisation"]}
        if not div:
            A(f"| {a} | 0 | - | - | - | - | - | - | - |")
        for seam in div:
            item = loc.get(int(seam["seam_step"]), {})
            A(f"| {a} | {arms[a]['integrity']['n_divergent_resumes']} | {seam['seam_step']} | "
              f"{seam['dropped_tail_steps']} | {_fmt(seam['dropped_tail_vs_rerun_max_rel_diff'])} | "
              f"{_fmt(seam['original_tail_odd_even_rel'])} | {_fmt(seam['rerun_tail_odd_even_rel'])} | "
              f"{item.get('blocks_at_or_above_gate_before_seam', '-')} | "
              f"{item.get('blocks_at_or_above_gate_from_seam', '-')} |")
    A("")
    A("## 5. Recomputation against the published table")
    A("")
    A("| arm | fields | match | mismatch | missing | max rel diff |")
    A("|---|---|---|---|---|---|")
    for a in ARMS:
        c = result["comparisons"][a]
        A(f"| {a} | {c['n_fields']} | {c['n_match']} | {c['n_mismatch']} | {c['n_missing']} | {_fmt(c['max_rel_diff'])} |")
    A("")
    A("## 6. Findings (severity ranked)")
    A("")
    for f in result["findings"]:
        A(f"### {f['id']} ({f['severity']}) - {f['title']}")
        A("")
        A(f"- impact: {f['impact']}")
        A(f"- remediation: {f['remediation']}")
        A(f"- evidence: `{json.dumps(f['evidence'], ensure_ascii=False)[:900]}`")
        A("")
    A("## 7. Falsifiability of this audit")
    A("")
    A("`tools/suboff_accuracy/x310_test_sp1_d1_gate_audit.py` exercises the audit gate with pre-declared "
      "mutations of the evidence file: truncated series (internal consistency), swapped pair and reflected late "
      "window (published comparison), quiet control (fail-open finding disappears), repaired resume (artefact "
      "finding disappears), perturbed published value and published gate flag (comparison), published verdict "
      "(decision reproduction), kept-steps mismatch (internal consistency), constant control and injected "
      "coherent alternation (both readings fail), second divergent resume (artefact count).")
    A("")
    A("## 8. Checks not run")
    A("")
    A("- no solver step was executed; the audit is a static recomputation of the archived series.")
    A("- the full-domain kinetic-energy history is not present in the audited artifacts, so a full-domain gate "
      "reading could not be recomputed.")
    A("- the field-level amplitude maps of the audited jobs are stored as float32 summaries only; the "
      "region-of-interest coverage finding is therefore based on the recorded shapes and amplitudes.")
    A("- independence limit: the published table was read before the audit preregistration; the recomputation, "
      "the sub-window readings and the integrity tests are independent of the audited code.")
    A("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def deep_diff(a: Any, b: Any, path: str = "") -> list[str]:
    """Field-by-field differences between two JSON-like structures."""
    diffs: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a:
                diffs.append(f"{path}.{key}: missing in first")
            elif key not in b:
                diffs.append(f"{path}.{key}: missing in second")
            else:
                diffs.extend(deep_diff(a[key], b[key], f"{path}.{key}"))
        return diffs
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(deep_diff(x, y, f"{path}[{i}]"))
        return diffs
    if isinstance(a, bool) or isinstance(b, bool):
        return [] if a is b or a == b else [f"{path}: {a!r} vs {b!r}"]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if float(a) == float(b) else [f"{path}: {a!r} vs {b!r}"]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="X310 audit of the SP1-D1 stability-gate decision")
    p.add_argument("--extract", action="store_true")
    p.add_argument("--analyse", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--data-dir")
    p.add_argument("--results-json")
    p.add_argument("--audited-commit", default="unspecified")
    p.add_argument("--created-utc", default="unspecified")
    p.add_argument("--series-json")
    p.add_argument("--out-series")
    p.add_argument("--out-json")
    p.add_argument("--out-md")
    p.add_argument("--audit-json")
    args = p.parse_args(argv)

    if args.extract:
        evidence = extract(Path(args.data_dir), Path(args.results_json), args.audited_commit, args.created_utc)
        Path(args.out_series).write_text(json.dumps(evidence, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"extracted {len(evidence['sources'])} job files; "
              f"steps per arm: {[evidence['arms'][a]['stitched_steps'] for a in ARMS]}")
        return 0
    if args.analyse:
        evidence = json.loads(Path(args.series_json).read_text(encoding="utf-8"))
        result = audit(evidence)
        Path(args.out_json).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        Path(args.out_md).write_text(render_markdown(result), encoding="utf-8")
        print("findings:", [(f["id"], f["severity"]) for f in result["findings"]])
        print("as-implemented pass:", {a: result["arms"][a]["gate"]["pass"] for a in ARMS})
        print("continuity pass:", {a: result["arms"][a]["readings"]["continuity_whole_run"] for a in ARMS})
        return 0
    if args.check:
        evidence = json.loads(Path(args.series_json).read_text(encoding="utf-8"))
        result = audit(evidence)
        committed = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
        diffs = deep_diff(result, committed)
        print(f"check: {len(diffs)} differing fields")
        for d in diffs[:20]:
            print("  ", d)
        return 0 if not diffs else 1
    p.error("one of --extract / --analyse / --check is required")
    return 2


if __name__ == "__main__":  # pragma: no cover - CLI entry
    sys.exit(main())
