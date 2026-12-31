#!/usr/bin/env python3
"""SP1 field-level period-2 (checkerboard / Nyquist) diagnostics.

Pure numpy, no solver import: every function takes plain arrays so the same
code is exercised by the unit tests and by the micro-run driver
(``sp1_micro.py``).

Motivation
----------
Every H3-r2 configuration produced a force history with a dominant period of
two steps.  A force history alone cannot tell (i) whether the *field* really
oscillates at the Nyquist frequency or only the force estimator does, and
(ii) where the mode lives.  The diagnostics here work on the field itself:

* :func:`odd_even_stats` -- odd/even step difference of a scalar history
  (``dKE = KE(t+1) - KE(t)`` for adjacent steps), its relative size, its
  coherence (|mean| / mean|.|, 1 = perfectly coherent alternation) and a
  paired t-statistic;
* :func:`nyquist_stats` -- fraction of the detrended variance that sits in the
  Nyquist bin, the ratio of the Nyquist bin to the strongest other bin, and
  the dominant period;
* :func:`sign_flip_rate` -- per-cell fraction of steps at which the sign of
  the deviation from the cell's own time mean flips (plain and
  amplitude-weighted);
* :func:`nyquist_map` -- per-cell Nyquist amplitude ``A(x) = mean_t[(x - xbar)
  (-1)^t]`` and the coherence between the first- and second-half maps (a
  standing mode keeps its spatial phase, noise does not);
* :func:`parity_fraction` -- how much of the Nyquist amplitude map is a global
  ``(-1)^(i+j+k)`` checkerboard;
* :func:`classify` -- predeclared gate: ``period2`` / ``transient`` /
  ``nonstationary`` / ``stationary``.

The gate thresholds are predeclared constants (see ``GATE_*``); they are the
stability gate SP1 proposes for the confirmation run.
"""
from __future__ import annotations

import json
import math
from typing import Any, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Predeclared stability-gate thresholds (SP1).  Not tuned after seeing data.
# ---------------------------------------------------------------------------
#: |mean odd - mean even| / scale of a scalar history (KE, rho, u, C_T).
GATE_ODD_EVEN_REL = 1.0e-3
#: fraction of the detrended variance in the Nyquist bin.
GATE_NYQUIST_FRACTION = 1.0e-2
#: Nyquist bin power divided by the strongest non-Nyquist bin power.
GATE_NYQUIST_TO_NEXT = 3.0
#: RMS amplitude of the Nyquist component divided by the series scale.
GATE_NYQUIST_AMP_REL = 1.0e-3
#: a dominant bin with a period of at most this many steps is a grid-scale
#: oscillation (period-4, period-6, ...) and also fails the stability gate.
GATE_SHORT_PERIOD_STEPS = 8.0
#: per-cell sign-flip rate of the density deviation over Nyquist-active cells
#: (supporting diagnostic; reported, not part of the two-part gate).
GATE_SIGN_FLIP_RATE = 0.25
#: protocol section 4 pieces that can be evaluated on a per-step history.
GATE_HALF_DRIFT_PCT = 2.0
GATE_LINEAR_TREND_PCT = 1.0


def _as_1d(series: Sequence[float] | np.ndarray) -> np.ndarray:
    x = np.asarray(series, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("empty series")
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite samples in series")
    return x


def odd_even_stats(series: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Odd/even (adjacent-step) difference statistics of a scalar history.

    Pairs are ``(x[0], x[1]), (x[2], x[3]), ...``; a trailing odd sample is
    dropped.  For a pure period-2 signal ``x = m + a*(-1)^t`` every pair
    difference equals ``-2a`` (or ``+2a`` depending on the phase), so the
    signed mean of the differences is the full peak-to-peak amplitude
    independent of the pairing phase.
    """
    x = _as_1d(series)
    n = x.size - (x.size % 2)
    a, b = x[0:n:2], x[1:n:2]
    diffs = b - a
    scale = float(np.mean(np.abs(a) + np.abs(b)) / 2.0)
    mean_diff = float(np.mean(diffs))
    mean_abs_diff = float(np.mean(np.abs(diffs)))
    out: dict[str, Any] = {
        "n_samples": int(x.size),
        "n_pairs": int(n // 2),
        "scale": scale,
        "mean_odd_even_difference": mean_diff,
        "odd_even_rel": abs(mean_diff) / scale if scale > 0.0 else 0.0,
        "alternation_index": mean_abs_diff / scale if scale > 0.0 else 0.0,
        "coherence": abs(mean_diff) / mean_abs_diff if mean_abs_diff > 0.0 else 0.0,
        "t_stat": 0.0,
    }
    if diffs.size > 1:
        sd = float(np.std(diffs, ddof=1))
        if sd > 0.0:
            out["t_stat"] = mean_diff / (sd / math.sqrt(diffs.size))
    return out


def delta_series(series: Sequence[float] | np.ndarray) -> np.ndarray:
    """Adjacent-step difference ``x[t+1] - x[t]`` (the dKE_odd/even(t) series)."""
    x = _as_1d(series)
    return np.diff(x)


def block_odd_even_envelope(
    series: Sequence[float] | np.ndarray, block: int
) -> list[float]:
    """Signed odd/even amplitude per block (for growth-rate estimation)."""
    x = _as_1d(series)
    block = max(int(block) - (int(block) % 2), 2)
    out: list[float] = []
    for i in range(0, x.size - block + 1, block):
        seg = x[i : i + block]
        out.append(float(np.mean(seg[1::2]) - np.mean(seg[0::2])))
    return out


def growth_rate(envelope: Sequence[float]) -> dict[str, Any]:
    """Log-linear growth rate (per step) of a block-wise amplitude envelope.

    Uses ``log|envelope|`` against the block index; returns ``None`` when
    fewer than 3 positive blocks exist or the fit is not monotone.
    """
    e = np.abs(np.asarray(envelope, dtype=np.float64))
    pos = e[e > 0.0]
    if pos.size < 3:
        return {"rate_per_block": None, "r2": None, "n_blocks": int(e.size)}
    idx = np.arange(e.size, dtype=np.float64)[e > 0.0]
    y = np.log(pos)
    xm, ym = idx.mean(), y.mean()
    denom = float(np.sum((idx - xm) ** 2))
    if denom <= 0.0:
        return {"rate_per_block": None, "r2": None, "n_blocks": int(e.size)}
    slope = float(np.sum((idx - xm) * (y - ym)) / denom)
    resid = y - (ym + slope * (idx - xm))
    sst = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / sst if sst > 0.0 else None
    return {"rate_per_block": slope, "r2": r2, "n_blocks": int(e.size)}


def nyquist_stats(series: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Nyquist-bin share of the detrended variance of a scalar history.

    The mean and a linear trend are removed first (a drifting signal must not
    be mistaken for an oscillation).  One-sided powers are used, so the
    Nyquist bin contributes ``|X_{N/2}|^2`` and every other bin ``2|X_k|^2``.
    """
    x = _as_1d(series)
    n = x.size - (x.size % 2)
    x = x[:n]
    if n < 4:
        return {
            "n_samples": int(x.size),
            "nyquist_fraction": 0.0,
            "nyquist_to_next": 0.0,
            "nyquist_amp_rel": 0.0,
            "dominant_period_steps": None,
            "dominant_is_nyquist": False,
            "dominant_amp_rel": 0.0,
            "dominant_to_next": 0.0,
            "note": "fewer than 4 samples",
        }
    t = np.arange(n, dtype=np.float64)
    t -= t.mean()
    x0 = x - x.mean()
    denom = float(np.sum(t * t))
    slope = float(np.sum(t * x0) / denom) if denom > 0.0 else 0.0
    resid = x0 - slope * t
    spec = np.fft.rfft(resid)
    power = np.abs(spec) ** 2
    power[0] = 0.0
    nyq = float(power[-1])
    others = power[1:-1]
    total = 2.0 * float(np.sum(others)) + nyq
    if total <= 0.0:
        return {
            "n_samples": int(n),
            "nyquist_fraction": 0.0,
            "nyquist_to_next": 0.0,
            "nyquist_amp_rel": 0.0,
            "dominant_period_steps": None,
            "dominant_is_nyquist": False,
            "dominant_amp_rel": 0.0,
            "dominant_to_next": 0.0,
            "note": "zero detrended variance",
        }
    one_sided = power.copy()
    one_sided[1:-1] *= 2.0
    k_dom = int(np.argmax(one_sided[1:]) + 1)
    next_power = 2.0 * float(np.max(others)) if others.size else 0.0
    scale = float(np.mean(np.abs(x))) if np.any(x != 0.0) else 0.0
    nyq_amp = math.sqrt(nyq) / float(n)  # RMS amplitude of the (-1)^t component
    dom_amp = math.sqrt(float(one_sided[k_dom])) / float(n)
    others_dom = np.delete(one_sided, k_dom)
    others_dom[0] = 0.0
    dom_next = float(np.max(others_dom)) if others_dom.size else 0.0
    return {
        "n_samples": int(n),
        "nyquist_fraction": nyq / total,
        "nyquist_to_next": nyq / next_power if next_power > 0.0 else float("inf"),
        "nyquist_amp_rel": nyq_amp / scale if scale > 0.0 else 0.0,
        "dominant_period_steps": float(n) / float(k_dom),
        "dominant_is_nyquist": bool(k_dom == n // 2),
        "dominant_amp_rel": dom_amp / scale if scale > 0.0 else 0.0,
        "dominant_to_next": float(one_sided[k_dom]) / dom_next if dom_next > 0.0 else float("inf"),
        "detrended_rms": float(np.sqrt(np.mean(resid**2))),
        "linear_slope": slope,
    }


def sign_flip_rate(
    frames: np.ndarray, active_threshold: float = 3.0
) -> dict[str, Any]:
    """Per-cell sign-flip rate of the deviation from each cell's time mean.

    ``frames`` has shape ``(T, ...)``.  Three numbers are returned:

    ``plain_flip_rate``
        flips over all cells and steps.  In quiet regions the deviation is
        noise and this saturates near 0.5, so it is *not* diagnostic on its
        own;
    ``amplitude_weighted_flip_rate``
        the same, weighted by ``|x - xbar|`` (informational);
    ``active_flip_rate``
        the flip rate restricted to *active* cells, i.e. cells whose Nyquist
        amplitude ``|A(x)|`` exceeds ``active_threshold`` times the RMS of
        the remaining (non-Nyquist) fluctuation.  A coherent period-2 mode
        gives ~1; a smooth unsteady field or pure noise has no active cells
        and the value is ``None``.

    ``active_cell_fraction`` is the share of cells that are active.
    """
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim < 2 or f.shape[0] < 3:
        raise ValueError("frames must have shape (T>=3, ...)")
    mean = f.mean(axis=0, keepdims=True)
    dev = f - mean
    s = np.sign(dev)
    flip = (s[1:] * s[:-1]) < 0.0
    w = np.abs(dev[:-1])
    total_w = float(np.sum(w))
    n = f.shape[0] - (f.shape[0] % 2)
    amp = nyquist_map(f)
    var = f[:n].var(axis=0)
    resid = np.sqrt(np.maximum(var - amp**2, 0.0))
    active = np.abs(amp) >= active_threshold * resid
    active &= np.abs(amp) > 0.0
    n_active = int(np.sum(active))
    if n_active:
        flip_cell = flip.mean(axis=0)
        active_rate: float | None = float(np.mean(flip_cell[active]))
    else:
        active_rate = None
    return {
        "plain_flip_rate": float(np.mean(flip)),
        "amplitude_weighted_flip_rate": float(np.sum(flip * w) / total_w)
        if total_w > 0.0
        else 0.0,
        "active_cell_fraction": float(n_active) / float(amp.size),
        "active_flip_rate": active_rate,
        "active_threshold": float(active_threshold),
        "mean_abs_deviation": float(np.mean(w)),
        "n_steps": int(f.shape[0]),
        "n_cells": int(f.size // f.shape[0]),
    }


def nyquist_map(frames: np.ndarray) -> np.ndarray:
    """Per-cell Nyquist amplitude ``A(x) = mean_t[(x - xbar)(-1)^t]``.

    ``frames`` has shape ``(T, ...)`` with even ``T`` (one trailing step is
    dropped otherwise).  For ``x = xbar + a(x)(-1)^t`` this returns ``a(x)``.
    """
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim < 2:
        raise ValueError("frames must have shape (T, ...)")
    n = f.shape[0] - (f.shape[0] % 2)
    if n < 2:
        raise ValueError("need at least 2 steps")
    par = np.where((np.arange(n) % 2) == 0, 1.0, -1.0)
    par = par.reshape((n,) + (1,) * (f.ndim - 1))
    return np.mean((f[:n] - f[:n].mean(axis=0, keepdims=True)) * par, axis=0)


def nyquist_map_coherence(frames: np.ndarray) -> dict[str, Any]:
    """Coherence between the first- and second-half Nyquist amplitude maps.

    A standing period-2 mode keeps its spatial phase, so the two half-window
    maps correlate strongly; noise or a drifting pattern does not.
    """
    f = np.asarray(frames, dtype=np.float64)
    n = f.shape[0] - (f.shape[0] % 2)
    half = n // 2
    if half < 8:
        return {"coherence": None, "note": "window too short for a split map"}
    a1 = nyquist_map(f[:half]).ravel()
    a2 = nyquist_map(f[half : 2 * half]).ravel()
    a1c, a2c = a1 - a1.mean(), a2 - a2.mean()
    denom = float(np.sqrt(np.sum(a1c**2) * np.sum(a2c**2)))
    corr = float(np.sum(a1c * a2c) / denom) if denom > 0.0 else 0.0
    amp = np.concatenate([a1, a2])
    return {
        "coherence": corr,
        "rms_amplitude": float(np.sqrt(np.mean(amp**2))),
        "max_amplitude": float(np.max(np.abs(amp))),
        "argmax_flat": int(np.argmax(np.abs(amp))),
        "half_steps": int(half),
    }


def parity_fraction(amplitude_map: np.ndarray) -> dict[str, Any]:
    """Share of a Nyquist amplitude map that is a global ``(-1)^(i+j+k)`` mode."""
    a = np.asarray(amplitude_map, dtype=np.float64)
    if a.ndim != 3:
        return {"parity_fraction": None, "note": "need a 3-D map (nz, ny, nx)"}
    nz, ny, nx = a.shape
    ii = np.arange(nz)[:, None, None]
    jj = np.arange(ny)[None, :, None]
    kk = np.arange(nx)[None, None, :]
    par = np.where(((ii + jj + kk) % 2) == 0, 1.0, -1.0)
    total = float(np.sum(np.abs(a)))
    proj = float(np.abs(np.sum(a * par)))
    return {
        "parity_fraction": proj / total if total > 0.0 else 0.0,
        "signed_parity_projection": float(np.sum(a * par)) / max(a.size, 1),
        "rms_amplitude": float(np.sqrt(np.mean(a**2))),
    }


def half_drift_and_trend(series: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Protocol section 4 pieces 1-2 on a per-step history (drift and trend)."""
    x = _as_1d(series)
    n = x.size
    half = n // 2
    mean = float(np.mean(x))
    if half < 1 or mean == 0.0:
        return {"half_mean_drift_pct": None, "linear_trend_pct": None, "mean": mean}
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


def classify(series: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Predeclared classification of a scalar history.

    ``period2`` -- the Nyquist component is significant (RMS amplitude
    >= ``GATE_NYQUIST_AMP_REL`` relative to the series scale and the Nyquist
    bin at least ``GATE_NYQUIST_TO_NEXT`` times the strongest other bin), or
    the odd/even offset trips with the Nyquist bin the dominant one;
    ``grid_scale_oscillation`` -- another short-period bin (period <=
    ``GATE_SHORT_PERIOD_STEPS``) is a significant dominant peak; the gate
    fails, but the mode is not period-2;
    ``sub_nyquist_oscillation`` -- odd/even offset trips while the dominant
    bin is not the Nyquist bin;
    ``stationary`` -- gate clear and protocol section 4 drift/trend clear;
    ``transient`` -- gate clear, monotone drift above the protocol limit;
    ``nonstationary`` -- gate clear, drift and trend not both clear.

    The gate is *relative*: a coherent Nyquist component of 1e-6 relative
    amplitude is reported (``nyquist_amp_rel``) but does not trip it.
    """
    oe = odd_even_stats(series)
    ny = nyquist_stats(series)
    dr = half_drift_and_trend(series)
    trips = []
    if oe["odd_even_rel"] >= GATE_ODD_EVEN_REL:
        trips.append("odd_even_rel")
    if (
        ny["nyquist_fraction"] >= GATE_NYQUIST_FRACTION
        and ny["nyquist_to_next"] >= GATE_NYQUIST_TO_NEXT
        and ny["nyquist_amp_rel"] >= GATE_NYQUIST_AMP_REL
    ):
        trips.append("nyquist_peak")
    dom_period = ny.get("dominant_period_steps")
    if (
        not ny.get("dominant_is_nyquist")
        and dom_period is not None
        and dom_period <= GATE_SHORT_PERIOD_STEPS
        and ny["dominant_amp_rel"] >= GATE_NYQUIST_AMP_REL
        and ny["dominant_to_next"] >= GATE_NYQUIST_TO_NEXT
    ):
        trips.append("short_period_peak")
    if "nyquist_peak" in trips or (
        "odd_even_rel" in trips and bool(ny.get("dominant_is_nyquist"))
    ):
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
        elif drift <= GATE_HALF_DRIFT_PCT and trend <= GATE_LINEAR_TREND_PCT:
            label = "stationary"
        elif drift > GATE_HALF_DRIFT_PCT and trend > GATE_LINEAR_TREND_PCT:
            label = "transient"
        else:
            label = "nonstationary"
    return {
        "label": label,
        "gate_trips": trips,
        "odd_even": oe,
        "nyquist": ny,
        "drift": dr,
    }


def series_report(series: Sequence[float] | np.ndarray, block: int = 100) -> dict[str, Any]:
    """Full report for one scalar history (classification + block envelope)."""
    rep = classify(series)
    env = block_odd_even_envelope(series, block)
    rep["block"] = int(block)
    rep["block_odd_even_envelope"] = env
    rep["envelope_growth"] = growth_rate(env)
    return rep


def main() -> None:  # pragma: no cover - CLI helper
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json_file", help="JSON file with a list of numbers")
    p.add_argument("--key", default=None, help="key of the list inside a dict")
    a = p.parse_args()
    data = json.load(open(a.json_file, encoding="utf-8"))
    if a.key:
        data = data[a.key]
    print(json.dumps(series_report(data), indent=1))


if __name__ == "__main__":  # pragma: no cover
    main()
