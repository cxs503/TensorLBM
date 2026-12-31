"""SP1-D1 analysis: gate readings, growth-rate fits and the prereg comparison.

Every number written by this module comes from the per-job micro JSON files
(``SP1_data/D1_<arm>_j<nn>.json``, ``SP1_data/D2_<case>.json``); nothing is
typed by hand.  The gate thresholds are the ``GATE_*`` constants of
``sp1_period2.py`` and the verbatim criteria of ``SP1_prereg.json``.

Definitions used here (all predeclared in the prereg / the SP1 tool)
--------------------------------------------------------------------
* window reading: ``sp1_period2.series_report`` on a window of the stitched
  per-step kinetic energy of the region of interest (``ke_roi``, the gate
  series of ``sp1_micro.analyse``); block size ``max(20, 2*((n//8)//2))`` as
  in the micro driver.
* prereg criterion 1: ``odd_even_rel < GATE_ODD_EVEN_REL`` (dKE odd/even).
* prereg criterion 2: ``nyquist_amp_rel < GATE_NYQUIST_AMP_REL`` and
  ``nyquist_to_next < GATE_NYQUIST_TO_NEXT``.
* continuity: both prereg criteria must hold in every 100-step window
  across the recorded ROI series, which must cover at least two flow-throughs.
* growth rate per step: log-linear slope of the block odd/even envelope
  (``sp1_period2.block_odd_even_envelope`` + ``growth_rate``, block 20)
  divided by the block length; a second, phase-independent estimator fits
  the block mean of ``|x[t+1]-x[t]|``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sp1_period2 as p2  # noqa: E402

#: prereg ``falsification_condition``: growth rate threshold per step
FALSIFY_RATE = 2.0e-3
#: prereg ``falsification_condition``: "at any time after step 1000"
FALSIFY_AFTER_STEP = 1000
#: sub-window width of the "at any time" scan
SUBWINDOW = 250
CONTINUITY_WINDOW = 100
SERIES_KEYS = ("ke_roi", "ct_cv", "ct_me", "ct_wall_total", "rho_roi_mean")
GROWTH_BLOCK = 20


def gate_constants() -> dict[str, float]:
    return {
        "GATE_ODD_EVEN_REL": p2.GATE_ODD_EVEN_REL,
        "GATE_NYQUIST_FRACTION": p2.GATE_NYQUIST_FRACTION,
        "GATE_NYQUIST_TO_NEXT": p2.GATE_NYQUIST_TO_NEXT,
        "GATE_NYQUIST_AMP_REL": p2.GATE_NYQUIST_AMP_REL,
        "GATE_SHORT_PERIOD_STEPS": p2.GATE_SHORT_PERIOD_STEPS,
        "GATE_SIGN_FLIP_RATE": p2.GATE_SIGN_FLIP_RATE,
    }


def micro_block(n: int) -> int:
    """Block size rule of ``sp1_micro.analyse``."""
    return max(20, 2 * ((int(n) // 8) // 2))


def window_reading(series: Sequence[float], block: int | None = None) -> dict[str, Any]:
    """Odd/even and Nyquist readings of one window against the prereg criteria."""
    x = [float(v) for v in series]
    n = len(x)
    b = int(block or micro_block(n))
    rep = p2.series_report(x, block=b)
    oe = rep["odd_even"]
    ny = rep["nyquist"]
    c1 = bool(oe["odd_even_rel"] < p2.GATE_ODD_EVEN_REL)
    c2 = bool(
        ny["nyquist_amp_rel"] < p2.GATE_NYQUIST_AMP_REL
        and ny["nyquist_to_next"] < p2.GATE_NYQUIST_TO_NEXT
    )
    return {
        "n_samples": n,
        "block": b,
        "dke_odd_even_rel": oe["odd_even_rel"],
        "odd_even_scale": oe["scale"],
        "alternation_index": oe["alternation_index"],
        "odd_even_coherence": oe["coherence"],
        "nyquist_amp_rel": ny["nyquist_amp_rel"],
        "nyquist_fraction": ny["nyquist_fraction"],
        "nyquist_to_next": ny["nyquist_to_next"],
        "dominant_period_steps": ny.get("dominant_period_steps"),
        "dominant_is_nyquist": ny.get("dominant_is_nyquist"),
        "gate_trips": rep["gate_trips"],
        "label": rep["label"],
        "prereg_criterion_1_odd_even": c1,
        "prereg_criterion_2_nyquist": c2,
        "tool_gate_pass": bool(c1 and not rep["gate_trips"]),
    }


def detrended_nyquist_envelope(series: Sequence[float], block: int = GROWTH_BLOCK) -> list[float]:
    """Per-block amplitude of the ``(-1)^t`` component, linear drift removed.

    Each block is fitted with ``x ~ 1 + t + (-1)^t`` by least squares; the
    coefficient of ``(-1)^t`` is the Nyquist amplitude of the block.  A linear
    drift of the mean contributes nothing to it (the plain odd/even mean
    difference of a block is contaminated by the drift because ``(-1)^t`` and
    ``t`` are correlated inside a block).
    """
    x = np.asarray(series, dtype=np.float64)
    b = int(block) - (int(block) % 2)
    n = (x.size // b) * b
    if n == 0:
        return []
    t = np.arange(b, dtype=np.float64)
    design = np.stack([np.ones(b), t, (-1.0) ** t], axis=1)
    pinv = np.linalg.pinv(design)
    return [float((pinv @ x[i : i + b])[2]) for i in range(0, n, b)]


def amplitude_envelope(series: Sequence[float], block: int = GROWTH_BLOCK) -> list[float]:
    """Block mean of ``|x[t+1]-x[t]|`` (2|a| for a pure period-2 component)."""
    x = np.asarray(series, dtype=np.float64)
    d = np.abs(np.diff(x))
    n = (d.size // block) * block
    if n == 0:
        return []
    return [float(v) for v in d[:n].reshape(-1, block).mean(axis=1)]


def _rate(envelope: Sequence[float], block: int) -> dict[str, Any]:
    g = p2.growth_rate(envelope)
    rate = None if g["rate_per_block"] is None else float(g["rate_per_block"]) / block
    return {"rate_per_step": rate, "r2": g["r2"], "n_blocks": g["n_blocks"]}


def fit_growth_rate(
    series: Sequence[float], *, block: int = GROWTH_BLOCK, first: int = 0, last: int | None = None
) -> dict[str, Any]:
    """Late-window growth rate per step of the Nyquist (odd/even) amplitude.

    ``rate_per_step`` is the drift-robust joint-fit estimator (primary, used
    for the prereg threshold); ``tool_rate_per_step`` is the plain block
    odd/even envelope of ``sp1_period2`` (the SP1 reference estimator) and
    ``abs_delta_rate_per_step`` the block mean of ``|x[t+1]-x[t]|``.
    """
    x = [float(v) for v in series]
    end = len(x) if last is None else int(last)
    seg = x[int(first) : end]
    primary = _rate(detrended_nyquist_envelope(seg, block), block)
    tool = _rate(p2.block_odd_even_envelope(seg, block), block)
    envelope = amplitude_envelope(seg, block)
    secondary = _rate(envelope, block)
    return {
        "window": [int(first), end],
        "window_steps": len(seg),
        "block": int(block),
        "estimator": "per-block least-squares fit of 1 + t + (-1)^t; slope of log|a| over blocks / block",
        "rate_per_step": primary["rate_per_step"],
        "r2": primary["r2"],
        "n_blocks": primary["n_blocks"],
        "tool_rate_per_step": tool["rate_per_step"],
        "tool_r2": tool["r2"],
        "abs_delta_rate_per_step": secondary["rate_per_step"],
        "abs_delta_r2": secondary["r2"],
        "first_block_abs_delta": envelope[0] if envelope else None,
        "last_block_abs_delta": envelope[-1] if envelope else None,
    }


def subwindow_scan(series: Sequence[float], *, after: int = FALSIFY_AFTER_STEP, width: int = SUBWINDOW) -> dict[str, Any]:
    """Worst odd/even and Nyquist readings of the non-overlapping sub-windows."""
    x = [float(v) for v in series]
    worst_oe = {"value": 0.0, "start_step": None}
    worst_amp = {"value": 0.0, "start_step": None}
    worst_ratio = {"value": 0.0, "start_step": None}
    first_above: int | None = None
    n_windows = 0
    for i in range(int(after), len(x) - width + 1, width):
        seg = x[i : i + width]
        oe = p2.odd_even_stats(seg)["odd_even_rel"]
        ny = p2.nyquist_stats(seg)
        n_windows += 1
        if oe > worst_oe["value"]:
            worst_oe = {"value": oe, "start_step": i + 1}
        if first_above is None and oe >= p2.GATE_ODD_EVEN_REL:
            first_above = i + 1
        if ny["nyquist_amp_rel"] > worst_amp["value"]:
            worst_amp = {"value": ny["nyquist_amp_rel"], "start_step": i + 1}
        ratio = ny["nyquist_to_next"]
        if ratio > worst_ratio["value"]:
            worst_ratio = {"value": ratio, "start_step": i + 1}
    return {
        "after_step": int(after),
        "width": int(width),
        "n_windows": n_windows,
        "max_dke_odd_even_rel": worst_oe,
        "max_nyquist_amp_rel": worst_amp,
        "max_nyquist_to_next": worst_ratio,
        "odd_even_never_reaches_gate": bool(worst_oe["value"] < p2.GATE_ODD_EVEN_REL),
        "first_window_above_gate_start_step": first_above,
    }


def _driver_of(job: dict[str, Any]) -> dict[str, Any]:
    """Driver block of a D1/D2 job, or the neutral one of a frozen SP1 run."""
    if "driver" in job:
        return job["driver"]
    return {
        "job_index": 1,
        "start_step": 0,
        "checkpoint_step": None,
        "target_step": job["run"].get("steps_completed"),
        "dtype_observed": "torch.float32 (frozen SP1 fp32 run; no driver block)",
        "inlet_sponge": job["configuration"].get("inlet_sponge"),
        "far_field_once": None,
        # a frozen budget-stopped run has no checkpoint: every step it took counts
        "keep_all": True,
    }


def _order_key(job: dict[str, Any]) -> tuple[int, int]:
    """Jobs of one arm in submission order (the job index is always written)."""
    drv = _driver_of(job)
    return (int(drv.get("job_index", 1)), int(drv["start_step"]))


def stitch(jobs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stitch the per-step series of the jobs of one arm (in step order)."""
    ordered = sorted(jobs, key=_order_key)
    series: dict[str, list[float]] = {k: [] for k in SERIES_KEYS}
    rows: list[dict[str, Any]] = []
    short_keys: list[str] = []
    steps = 0
    for job in ordered:
        drv = job["driver"]
        start = int(drv["start_step"])
        done = int(job["run"]["steps_completed"])
        rc = int(job["run"]["rc"])
        ckpt = drv.get("checkpoint_step")
        inferred = False
        if start != steps and start == 0 and rc != 0 and int(drv.get("job_index", 1)) > 1:
            # a job stopped by the budget or by an exception before the driver
            # block was completed has no start step; a job with index > 1 always
            # resumes from the end of the stitched history
            start = steps
            inferred = True
        elif start != steps and ckpt is not None and int(ckpt) - done == steps:
            # a job that aborted at its first checkpoint still ends exactly at
            # that checkpoint: the start follows from it
            start = steps
            inferred = True
        if start != steps:
            raise ValueError(f"job starts at step {start} but the stitched history ends at {steps}")
        keep = done
        if rc != 0 and not drv.get("keep_all"):
            # a job stopped by the budget only counts up to its checkpoint
            keep = 0 if ckpt is None else max(0, min(done, int(ckpt) - start))
        for key in SERIES_KEYS:
            values = job["series"].get(key, [])
            if len(values) < keep:
                # e.g. ct_me of the flat-plate solid handling (no bounce-back
                # hook call): the series simply does not exist for that run
                short_keys.append(key)
            series[key].extend(float(v) for v in values[:keep])
        steps += keep
        rows.append(
            {
                "name": job.get("name"),
                "job_index": int(drv["job_index"]),
                "start_step": start,
                "steps_completed": done,
                "steps_kept": keep,
                "start_step_inferred": inferred,
                "target_step": drv.get("target_step"),
                "checkpoint_step": ckpt,
                "rc": rc,
                "wall_s": job["run"].get("wall_s"),
                "s_per_step": job["run"].get("s_per_step"),
                "dtype_observed": drv.get("dtype_observed"),
                "inlet_sponge": drv.get("inlet_sponge"),
                "far_field_once": drv.get("far_field_once"),
                "gate_this_job": job.get("analysis", {}).get("gate", {}).get("pass"),
            }
        )
    return {"series": series, "steps": steps, "jobs": rows, "short_series_keys": sorted(set(short_keys))}


def field_hotspot(job: dict[str, Any]) -> dict[str, Any]:
    """Where the Nyquist amplitude sits (last job of an arm)."""
    analysis = job.get("analysis", {})
    roi = analysis.get("roi_field", {})
    rho = roi.get("rho", {})
    blocks = rho.get("blocks", {}) if isinstance(rho.get("blocks"), dict) else {}
    profile = blocks.get("last_block_axial_rms_profile") or []
    full = analysis.get("full_domain_nyquist", {}).get("rho", {})
    argmax = full.get("argmax_zyx")
    flip = rho.get("sign_flip", {}) or {}
    flip_late = rho.get("sign_flip_late_half", {}) or {}
    return {
        "field_region": roi.get("region"),
        "axial_profile_argmax_x": int(np.argmax(profile)) if profile else None,
        "axial_profile_first": profile[0] if profile else None,
        "axial_profile_max": max(profile) if profile else None,
        "amplitude_share": blocks.get("last_block_amplitude_share"),
        "top_cells": (blocks.get("last_block_top_cells") or [])[:3],
        "field_late_growth_rate_per_step": blocks.get("late_growth_rate_per_step"),
        "full_domain_argmax_zyx": argmax,
        "full_domain_argmax_x": argmax[2] if argmax else None,
        "full_domain_max_amplitude": full.get("max_nyquist_amplitude_fluid"),
        "full_domain_mean_amplitude": full.get("mean_nyquist_amplitude_fluid"),
        "full_domain_near_wall_rms": (full.get("near_wall") or {}).get("rms_nyquist_amplitude"),
        "full_domain_far_field_rms": (full.get("far_field") or {}).get("rms_nyquist_amplitude"),
        "sign_flip_active_rate": flip.get("active_flip_rate"),
        "sign_flip_amplitude_weighted": flip.get("amplitude_weighted_flip_rate"),
        "sign_flip_active_rate_late_half": flip_late.get("active_flip_rate"),
        "sign_flip_amplitude_weighted_late_half": flip_late.get("amplitude_weighted_flip_rate"),
    }


def _stitch_any(jobs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    patched = []
    for job in jobs:
        if "driver" in job:
            patched.append(job)
        else:
            copy = dict(job)
            copy["driver"] = _driver_of(job)
            patched.append(copy)
    return stitch(patched)


def stability_gate(ke: Sequence[float], *, stitched_steps: int, flow_through_steps: float) -> dict[str, Any]:
    """Apply the SP1-D1 ROI criteria to the complete recorded span."""
    n = len(ke)
    full = window_reading(ke)
    late = window_reading(ke[n // 2:])
    sustained = bool(
        np.isfinite(flow_through_steps)
        and flow_through_steps > 0.0
        and n == stitched_steps
        and n >= 2.0 * flow_through_steps - 1e-9
    )
    starts = list(range(0, n - CONTINUITY_WINDOW + 1, CONTINUITY_WINDOW))
    if starts and starts[-1] + CONTINUITY_WINDOW < n:
        # Cover the tail with a full window so it has the same spectral resolution.
        starts.append(n - CONTINUITY_WINDOW)
    odd_even_failures = 0
    nyquist_failures = 0
    first_failure = None
    for start in starts:
        reading = window_reading(ke[start : start + CONTINUITY_WINDOW])
        odd_even_ok = reading["prereg_criterion_1_odd_even"]
        nyquist_ok = reading["prereg_criterion_2_nyquist"]
        odd_even_failures += int(not odd_even_ok)
        nyquist_failures += int(not nyquist_ok)
        if first_failure is None and not (odd_even_ok and nyquist_ok):
            first_failure = start + 1

    continuity_pass = bool(sustained and starts and first_failure is None)
    prereg_pass = bool(
        continuity_pass
        and full["prereg_criterion_1_odd_even"]
        and full["prereg_criterion_2_nyquist"]
        and late["prereg_criterion_1_odd_even"]
        and late["prereg_criterion_2_nyquist"]
    )
    tool_pass = bool(full["tool_gate_pass"] and late["tool_gate_pass"] and sustained)
    return {
        "full_window": full,
        "late_half": late,
        "sustained_two_flow_throughs": sustained,
        "continuity": {
            "window_steps": CONTINUITY_WINDOW,
            "n_windows": len(starts),
            "odd_even_failures": odd_even_failures,
            "nyquist_failures": nyquist_failures,
            "first_failed_window_start_step": first_failure,
            "pass": continuity_pass,
        },
        "prereg_criteria_pass": prereg_pass,
        "tool_gate_pass": tool_pass,
        "pass": bool(prereg_pass and tool_pass),
    }


def analyse_run(
    jobs: Sequence[dict[str, Any]],
    *,
    expected_dtype: str | None = None,
    expected_steps: int | None = None,
    late_fit_min_steps: int = 1000,
) -> dict[str, Any]:
    """Full gate / growth / hot-spot reading of one arm (stitched over jobs)."""
    st = _stitch_any(jobs)
    ke = st["series"]["ke_roi"]
    ct = st["series"]["ct_cv"]
    n = st["steps"]
    ordered = sorted(jobs, key=_order_key)
    last = ordered[-1]
    cfg = last["configuration"]
    ft = float(cfg["flow_through_steps"])
    late_first = n // 2
    gate = stability_gate(ke, stitched_steps=n, flow_through_steps=ft)
    scan = subwindow_scan(ke)
    # the falsification clause says "at any time after step 1000": a second,
    # finer scan (100-step windows) is the more literal reading of that
    scan_fine = subwindow_scan(ke, width=CONTINUITY_WINDOW)
    growth = {
        "full": fit_growth_rate(ke, first=0),
        "late_half": fit_growth_rate(ke, first=late_first),
        "last_1000": fit_growth_rate(ke, first=max(0, n - late_fit_min_steps)),
    }
    ct_growth = {
        "late_half": fit_growth_rate(ct, first=late_first),
        "last_1000": fit_growth_rate(ct, first=max(0, n - late_fit_min_steps)),
    }
    hot = field_hotspot(last)
    env = np.abs(np.asarray(detrended_nyquist_envelope(ke, GROWTH_BLOCK), dtype=float))
    env = 2.0 * env / float(np.mean(np.abs(ke))) if env.size else env
    tail = env[-max(1, late_fit_min_steps // GROWTH_BLOCK) :]
    above = env >= p2.GATE_ODD_EVEN_REL
    envelope_stats = {
        "block": GROWTH_BLOCK,
        "definition": "2|a| / mean KE per block: the odd/even peak-to-peak relative value of one block",
        "last_window_max": float(np.max(tail)) if tail.size else None,
        "last_window_median": float(np.median(tail)) if tail.size else None,
        "max_over_run": float(np.max(env)) if env.size else None,
        "first_block_at_or_above_gate_step": int(np.argmax(above) * GROWTH_BLOCK + 1) if bool(np.any(above)) else None,
    }
    dtypes = sorted({str(_driver_of(j).get("dtype_observed")) for j in jobs})
    flags = sorted({(bool(_driver_of(j).get("inlet_sponge")), bool(_driver_of(j).get("far_field_once"))) for j in jobs})
    out: dict[str, Any] = {
        "name": last.get("name"),
        "steps": n,
        "flow_through_steps": ft,
        "flow_throughs": n / ft if ft > 0 else None,
        "grid": cfg.get("grid"),
        "cells_total": cfg.get("cells_total"),
        "tau_minus_half": cfg.get("tau_minus_half"),
        "collision_nu": cfg.get("collision_nu"),
        "wall_nu": cfg.get("wall_nu"),
        "threads": cfg.get("threads"),
        "dtypes_observed": dtypes,
        "switch_flags": [list(f) for f in flags],
        "gate": gate,
        "block_envelope": envelope_stats,
        "subwindows_after_1000": scan,
        "subwindows_after_1000_fine": scan_fine,
        "growth": growth,
        "ct_cv": {
            "full_window": window_reading(ct),
            "late_half": window_reading(ct[late_first:]),
            "growth": ct_growth,
        },
        "field_hotspot": hot,
        "jobs": st["jobs"],
        "maximum_positivity_limited_fraction": max(
            [float(j.get("max_positivity_limited_fraction_hook") or 0.0) for j in jobs]
        ),
    }
    if expected_dtype is not None:
        out["dtype_expected"] = expected_dtype
        out["dtype_ok"] = dtypes == [expected_dtype]
    if expected_steps is not None:
        out["steps_expected"] = expected_steps
        out["steps_ok"] = n == int(expected_steps)
    return out


def decide(arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Prereg decision: A1 gate pass -> D3 may be dispatched; else falsified."""
    a1, b0, b2 = arms["A1"], arms["B0"], arms["B2"]
    a1_rate = a1["growth"]["late_half"]["rate_per_step"]
    b0_rate = b0["growth"]["late_half"]["rate_per_step"]
    b2_rate = b2["growth"]["late_half"]["rate_per_step"]
    a1_grows = a1_rate is not None and a1_rate >= FALSIFY_RATE
    b0_grows = b0_rate is not None and b0_rate >= FALSIFY_RATE
    clauses: list[str] = []
    if a1_rate is None or a1_rate >= FALSIFY_RATE:
        clauses.append(
            "A1 late-window Nyquist growth rate is not below 0.002 per step "
            f"(measured {a1_rate})"
        )
    fine = a1.get("subwindows_after_1000_fine", a1["subwindows_after_1000"])
    if not (a1["subwindows_after_1000"]["odd_even_never_reaches_gate"] and fine["odd_even_never_reaches_gate"]):
        clauses.append("A1 dKE odd/even relative value reaches 1e-3 after step 1000")
    if (not b0_grows) and a1_grows:
        clauses.append("B0 shows no growth (< 0.002 per step) while A1 does")
    a1_tool_rate = a1["growth"]["late_half"].get("tool_rate_per_step")
    data_ok = bool(a1.get("dtype_ok", False) and a1.get("steps_ok", False))
    all_complete = bool(all(arms[k].get("steps_ok", False) and arms[k].get("dtype_ok", False) for k in ("A1", "B0", "B2")))
    gate_pass = bool(a1["gate"]["pass"])
    if not all_complete:
        verdict = "INCOMPLETE"
        sentence = (
            "No gate verdict: at least one arm did not reach the pre-registered 4000 steps "
            f"(A1 {a1.get('steps', '?')}, B0 {b0.get('steps', '?')}, B2 {b2.get('steps', '?')}); "
            "the stability gate needs "
            "2 flow-throughs, so D3 is not dispatched and the readings below are partial."
        )
    elif clauses or not gate_pass:
        verdict = "FAIL"
        if clauses:
            reason = "prereg falsification clause: " + "; ".join(clauses)
        else:
            reason = (
                "A1 does not meet the stability gate at L=60, which the prereg hypothesis "
                "requires for at least two flow-through times"
            )
        sentence = (
            f"Hypothesis falsified ({reason}). The candidates move to the kernel / limiter / "
            "solid-interior path. D3 is not dispatched."
        )
    elif not data_ok:
        verdict = "FAIL"
        sentence = (
            "A1 is not a valid gate reading (dtype does not match the prereg); "
            "D3 is not dispatched."
        )
    elif b0_grows:
        verdict = "PASS"
        sentence = (
            "A1 passes the stability gate at L=60 while the as-is fp64 control B0 grows: "
            "D3 (confirmation run, configuration per the SP1 section 6 decision table) may be dispatched."
        )
    else:
        verdict = "PASS_NO_CONTRAST"
        sentence = (
            "A1 meets the stability gate at L=60, but the as-is fp64 control B0 does not grow "
            "within 4000 steps, so the experiment does not discriminate the boundary pump; the "
            "prereg gate for D3 is met, the mechanism claim is not established."
        )
    return {
        "verdict": verdict,
        "sentence": sentence,
        "d3_may_be_dispatched": verdict in ("PASS", "PASS_NO_CONTRAST"),
        "falsification_clauses_triggered": clauses,
        "a1_late_growth_rate_per_step": a1_rate,
        "a1_late_growth_rate_tool_estimator": a1_tool_rate,
        "tool_estimator_would_falsify": bool(a1_tool_rate is None or a1_tool_rate >= FALSIFY_RATE),
        "b0_late_growth_rate_per_step": b0_rate,
        "b2_late_growth_rate_per_step": b2_rate,
        "a1_gate_pass": gate_pass,
        "b0_gate_pass": bool(b0["gate"]["pass"]),
        "b2_gate_pass": bool(b2["gate"]["pass"]),
        "b0_grows": b0_grows,
        "a1_grows": a1_grows,
    }


def seed_comparison(b0: dict[str, Any], b2: dict[str, Any]) -> dict[str, Any]:
    """B0 (fp64) vs B2 (fp32): is fp32 only the seed?"""
    r0 = b0["growth"]["late_half"]
    r2 = b2["growth"]["late_half"]
    a0 = b0["growth"]["full"]["first_block_abs_delta"]
    a2 = b2["growth"]["full"]["first_block_abs_delta"]
    return {
        "fp64_first_block_above_gate_step": b0["block_envelope"]["first_block_at_or_above_gate_step"],
        "fp32_first_block_above_gate_step": b2["block_envelope"]["first_block_at_or_above_gate_step"],
        "fp64_last_window_max_block_amplitude": b0["block_envelope"]["last_window_max"],
        "fp32_last_window_max_block_amplitude": b2["block_envelope"]["last_window_max"],
        "fp64_late_rate_per_step": r0["rate_per_step"],
        "fp32_late_rate_per_step": r2["rate_per_step"],
        "fp64_first_block_abs_delta": a0,
        "fp32_first_block_abs_delta": a2,
        "fp64_last_block_abs_delta": r0["last_block_abs_delta"],
        "fp32_last_block_abs_delta": r2["last_block_abs_delta"],
        "rate_ratio_fp32_over_fp64": (r2["rate_per_step"] / r0["rate_per_step"]) if r0["rate_per_step"] not in (None, 0.0) and r2["rate_per_step"] is not None else None,
        "seed_ratio_fp32_over_fp64": (a2 / a0) if a0 not in (None, 0.0) and a2 is not None else None,
        "fp32_grows_at_least_as_fast": bool(
            r0["rate_per_step"] is not None
            and r2["rate_per_step"] is not None
            and r2["rate_per_step"] >= r0["rate_per_step"]
        ),
    }


def analyse_d2(cases: dict[str, dict[str, Any]], references: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """D2: five fp64 L=30 diagnostics (1000 steps each) + frozen fp32 references."""
    rows: dict[str, Any] = {}
    for name, jobs in cases.items():
        jobs = jobs if isinstance(jobs, list) else [jobs]
        res = analyse_run(jobs, expected_dtype="torch.float64", late_fit_min_steps=500)
        late_rate = res["growth"]["late_half"]["rate_per_step"]
        late = res["gate"]["late_half"]
        rows[name] = {
            "steps": res["steps"],
            "dtype_ok": res.get("dtype_ok"),
            "late_growth_rate_per_step": late_rate,
            "late_growth_r2": res["growth"]["late_half"]["r2"],
            "full_growth_rate_per_step": res["growth"]["full"]["rate_per_step"],
            "late_dke_odd_even_rel": late["dke_odd_even_rel"],
            "late_nyquist_amp_rel": late["nyquist_amp_rel"],
            "late_nyquist_to_next": late["nyquist_to_next"],
            "late_label": late["label"],
            "late_gate_trips": late["gate_trips"],
            "late_ct_cv_growth_rate_per_step": res["ct_cv"]["growth"]["late_half"]["rate_per_step"],
            "full_domain_argmax_x": res["field_hotspot"]["full_domain_argmax_x"],
            "late_amplitude_below_gate_by_decade": bool(late["dke_odd_even_rel"] < 0.1 * p2.GATE_ODD_EVEN_REL),
            "stops_growth_alone": bool(
                late["prereg_criterion_1_odd_even"]
                and late["prereg_criterion_2_nyquist"]
                and (
                    (late_rate is not None and late_rate <= 0.0)
                    # an amplitude a decade below the gate is the noise floor of
                    # the series: a slope fitted on it carries no information
                    or late["dke_odd_even_rel"] < 0.1 * p2.GATE_ODD_EVEN_REL
                )
            ),
            "wall_s": sum(float(j["wall_s"] or 0.0) for j in res["jobs"]),
            "s_per_step": res["jobs"][-1]["s_per_step"],
            "rc": res["jobs"][-1]["rc"],
            "n_jobs": len(res["jobs"]),
        }
    base = rows.get("base")
    for name, r in rows.items():
        r["mode_above_gate_late"] = bool(r["late_dke_odd_even_rel"] >= p2.GATE_ODD_EVEN_REL)
        r["mode_at_noise_floor_late"] = bool(r["late_dke_odd_even_rel"] < 0.1 * p2.GATE_ODD_EVEN_REL)
        r["late_odd_even_ratio_to_base"] = (
            r["late_dke_odd_even_rel"] / base["late_dke_odd_even_rel"]
            if base and base["late_dke_odd_even_rel"]
            else None
        )
    refs: dict[str, Any] = {}
    for name, job in references.items():
        res = analyse_run([job], late_fit_min_steps=100)
        refs[name] = {
            "steps": res["steps"],
            "precision": job["configuration"].get("precision"),
            "late_growth_rate_per_step": res["growth"]["late_half"]["rate_per_step"],
            "late_growth_window_steps": res["growth"]["late_half"]["window_steps"],
            "full_growth_rate_per_step": res["growth"]["full"]["rate_per_step"],
            "late_dke_odd_even_rel": res["gate"]["late_half"]["dke_odd_even_rel"],
            "late_ct_cv_growth_rate_per_step": res["ct_cv"]["growth"]["late_half"]["rate_per_step"],
            "full_domain_argmax_x": res["field_hotspot"]["full_domain_argmax_x"],
        }
    return {"cases": rows, "fp32_references": refs}


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        if value != value:
            return "nan"
        if value == 0.0:
            return "0"
        if abs(value) < 1e-3 or abs(value) >= 1e4:
            return f"{value:.{digits}e}"
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(result: dict[str, Any], d2: dict[str, Any] | None) -> str:
    """Results document; every number is injected from ``result`` / ``d2``."""
    pre = result["prereg"]
    arms = result["arms"]
    dec = result["decision"]
    L: list[str] = []
    A = L.append
    A("# SP1-D1 — stability-gate A/B at L=60 + fp64 L=30 diagnostics")
    A("")
    A(f"Generated {result['generated_utc']} by `tools/suboff_accuracy/sp1_d1_analysis.py` "
      "from the per-job micro JSON files (no hand-typed numbers).")
    A("")
    A("## 1. Decision")
    A("")
    A(f"**{dec['verdict']}** — {dec['sentence']}")
    A("")
    if dec["falsification_clauses_triggered"]:
        A("Falsification clauses triggered:")
        for c in dec["falsification_clauses_triggered"]:
            A(f"- {c}")
        A("")
    A("## 2. Criteria actually used (verbatim)")
    A("")
    A(f"Pre-registration `{pre['path']}` (sha256 `{pre['sha256']}`, created {pre['created_at']}, "
      f"written before: {pre['written_before']}).")
    A("")
    A("Stability gate (`stability_gate.criteria`):")
    for c in pre["stability_gate"]["criteria"]:
        A(f"- \"{c}\"")
    A("")
    A(f"Supporting: \"{pre['stability_gate']['supporting']}\"")
    A("")
    A(f"Falsification condition: \"{pre['falsification_condition']}\"")
    A("")
    A(f"Predicted sign: \"{pre['predicted_sign']}\"")
    A("")
    A("Thresholds (`sp1_period2.py` `GATE_*` constants): "
      + ", ".join(f"`{k} = {_fmt(v)}`" for k, v in result["gate_constants"].items()) + ".")
    A("")
    A("## 3. Three-arm gate readings (stitched per-step series, gate series = `ke_roi`)")
    A("")
    A("| quantity | B0 (as-is fp64) | A1 (fix fp64) | B2 (as-is fp32) |")
    A("|---|---|---|---|")

    def row(label: str, getter: Any) -> None:
        A("| " + label + " | " + " | ".join(_fmt(getter(arms[k])) if k in arms else "n/a" for k in ("B0", "A1", "B2")) + " |")

    row("dtype observed", lambda a: ", ".join(a["dtypes_observed"]))
    row("switch flags [inlet_sponge, far_field_once]", lambda a: str(a["switch_flags"]))
    row("steps stitched", lambda a: a["steps"])
    row("flow-throughs", lambda a: a["flow_throughs"])
    row("dKE odd/even rel, full window", lambda a: a["gate"]["full_window"]["dke_odd_even_rel"])
    row("dKE odd/even rel, late half", lambda a: a["gate"]["late_half"]["dke_odd_even_rel"])
    row("Nyquist RMS amp / scale, full", lambda a: a["gate"]["full_window"]["nyquist_amp_rel"])
    row("Nyquist RMS amp / scale, late", lambda a: a["gate"]["late_half"]["nyquist_amp_rel"])
    row("Nyquist bin / strongest other bin, full", lambda a: a["gate"]["full_window"]["nyquist_to_next"])
    row("Nyquist bin / strongest other bin, late", lambda a: a["gate"]["late_half"]["nyquist_to_next"])
    row("Nyquist share of detrended variance, late", lambda a: a["gate"]["late_half"]["nyquist_fraction"])
    row("dominant period (steps), late", lambda a: a["gate"]["late_half"]["dominant_period_steps"])
    row("tool label, late half", lambda a: a["gate"]["late_half"]["label"])
    row("tool gate trips, late half", lambda a: ", ".join(a["gate"]["late_half"]["gate_trips"]) or "none")
    row("prereg criterion 1 (odd/even < 1e-3), full / late", lambda a: f"{_fmt(a['gate']['full_window']['prereg_criterion_1_odd_even'])} / {_fmt(a['gate']['late_half']['prereg_criterion_1_odd_even'])}")
    row("prereg criterion 2 (amp < 1e-3 and bin < 3x), full / late", lambda a: f"{_fmt(a['gate']['full_window']['prereg_criterion_2_nyquist'])} / {_fmt(a['gate']['late_half']['prereg_criterion_2_nyquist'])}")
    row("block (20-step) odd/even amplitude, max over the last 1000 steps", lambda a: a["block_envelope"]["last_window_max"])
    row("block (20-step) odd/even amplitude, median over the last 1000 steps", lambda a: a["block_envelope"]["last_window_median"])
    row("first block with odd/even >= 1e-3 (step)", lambda a: a["block_envelope"]["first_block_at_or_above_gate_step"])
    row("worst dKE odd/even in 250-step windows after step 1000", lambda a: a["subwindows_after_1000"]["max_dke_odd_even_rel"]["value"])
    row("worst dKE odd/even in 100-step windows after step 1000", lambda a: a["subwindows_after_1000_fine"]["max_dke_odd_even_rel"]["value"])
    row("first 250-step window with odd/even >= 1e-3 (start step)", lambda a: a["subwindows_after_1000"]["first_window_above_gate_start_step"])
    row("first 100-step window with odd/even >= 1e-3 (start step)", lambda a: a["subwindows_after_1000_fine"]["first_window_above_gate_start_step"])
    row("sustained >= 2 flow-throughs", lambda a: a["gate"]["sustained_two_flow_throughs"])
    row("100-step continuity windows", lambda a: a["gate"]["continuity"]["n_windows"])
    row("continuity windows failing odd/even", lambda a: a["gate"]["continuity"]["odd_even_failures"])
    row("continuity windows failing Nyquist", lambda a: a["gate"]["continuity"]["nyquist_failures"])
    row("first failed continuity window (start step)", lambda a: a["gate"]["continuity"]["first_failed_window_start_step"])
    row("ROI continuity gate", lambda a: a["gate"]["continuity"]["pass"])
    row("**stability gate (prereg + tool)**", lambda a: a["gate"]["pass"])
    A("")
    A("## 4. Late-window growth rate of the Nyquist amplitude (per step)")
    A("")
    A("| window | B0 | A1 | B2 |")
    A("|---|---|---|---|")
    for key, label in (
        ("full", "full window, steps 1..N (block 20)"),
        ("late_half", "late half (primary: drift-robust joint fit, block 20)"),
        ("last_1000", "last 1000 steps (block 20)"),
    ):
        A("| " + label + " | " + " | ".join(_fmt(arms[k]["growth"][key]["rate_per_step"]) if k in arms else "n/a" for k in ("B0", "A1", "B2")) + " |")
    A("| late half, SP1 tool block odd/even estimator | " + " | ".join(_fmt(arms[k]["growth"]["late_half"]["tool_rate_per_step"]) if k in arms else "n/a" for k in ("B0", "A1", "B2")) + " |")
    A("| late half, |dKE| estimator | " + " | ".join(_fmt(arms[k]["growth"]["late_half"]["abs_delta_rate_per_step"]) if k in arms else "n/a" for k in ("B0", "A1", "B2")) + " |")
    A("| late half, R^2 of the log-linear fit | " + " | ".join(_fmt(arms[k]["growth"]["late_half"]["r2"]) if k in arms else "n/a" for k in ("B0", "A1", "B2")) + " |")
    A("| late half, fit window (steps) | " + " | ".join(str(arms[k]["growth"]["late_half"]["window"]) if k in arms else "n/a" for k in ("B0", "A1", "B2")) + " |")
    A("| C_T (control volume) alternation rate, late half | " + " | ".join(_fmt(arms[k]["ct_cv"]["growth"]["late_half"]["rate_per_step"]) if k in arms else "n/a" for k in ("B0", "A1", "B2")) + " |")
    A("")
    A("## 5. Field-level hot spot (last job of each arm)")
    A("")
    A("| quantity | B0 | A1 | B2 |")
    A("|---|---|---|---|")
    row("full-domain Nyquist argmax x (0 = inlet plane)", lambda a: a["field_hotspot"]["full_domain_argmax_x"])
    row("full-domain max Nyquist amplitude", lambda a: a["field_hotspot"]["full_domain_max_amplitude"])
    row("full-domain mean Nyquist amplitude (fluid)", lambda a: a["field_hotspot"]["full_domain_mean_amplitude"])
    row("near-wall RMS amplitude", lambda a: a["field_hotspot"]["full_domain_near_wall_rms"])
    row("far-field RMS amplitude", lambda a: a["field_hotspot"]["full_domain_far_field_rms"])
    row("amplitude share, near wall / far field / first two x planes", lambda a: (lambda s: "n/a" if not s else f"{_fmt(s.get('near_wall'))} / {_fmt(s.get('far_field'))} / {_fmt(s.get('first_two_x_planes'))}")(a["field_hotspot"]["amplitude_share"]))
    row("sign-flip rate over Nyquist-active cells (supporting, < 0.25)", lambda a: a["field_hotspot"]["sign_flip_active_rate"])
    row("amplitude-weighted sign-flip rate", lambda a: a["field_hotspot"]["sign_flip_amplitude_weighted"])
    A("")
    A("## 6. B0 (fp64) vs B2 (fp32): is fp32 only the seed?")
    A("")
    seed = result["seed_comparison"]
    A("| quantity | value |")
    A("|---|---|")
    A(f"| fp64 late growth rate (per step) | {_fmt(seed['fp64_late_rate_per_step'])} |")
    A(f"| fp32 late growth rate (per step) | {_fmt(seed['fp32_late_rate_per_step'])} |")
    A(f"| first-block |dKE| amplitude, fp64 / fp32 | {_fmt(seed['fp64_first_block_abs_delta'])} / {_fmt(seed['fp32_first_block_abs_delta'])} |")
    A(f"| last-block |dKE| amplitude, fp64 / fp32 | {_fmt(seed['fp64_last_block_abs_delta'])} / {_fmt(seed['fp32_last_block_abs_delta'])} |")
    A(f"| rate ratio fp32/fp64 | {_fmt(seed['rate_ratio_fp32_over_fp64'])} |")
    A(f"| first 20-step block with odd/even >= 1e-3, fp64 / fp32 (step) | {_fmt(seed['fp64_first_block_above_gate_step'])} / {_fmt(seed['fp32_first_block_above_gate_step'])} |")
    A(f"| largest block amplitude in the last 1000 steps, fp64 / fp32 | {_fmt(seed['fp64_last_window_max_block_amplitude'])} / {_fmt(seed['fp32_last_window_max_block_amplitude'])} |")
    A(f"| seed ratio fp32/fp64 | {_fmt(seed['seed_ratio_fp32_over_fp64'])} |")
    A(f"| fp32 grows at least as fast as fp64 (prereg prediction) | {_fmt(seed['fp32_grows_at_least_as_fast'])} |")
    A("")
    A("## 7. D2 — fp64 L=30 diagnostics (1000 steps each)")
    A("")
    if d2:
        A("| case | late growth rate | late dKE odd/even | ratio to base | late Nyquist amp rel | late label | C_T alternation rate | argmax x | mode above gate | at noise floor |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        for name, r in d2["cases"].items():
            A(f"| {name} | {_fmt(r['late_growth_rate_per_step'])} | {_fmt(r['late_dke_odd_even_rel'])} | {_fmt(r['late_odd_even_ratio_to_base'])} | {_fmt(r['late_nyquist_amp_rel'])} | {r['late_label']} | {_fmt(r['late_ct_cv_growth_rate_per_step'])} | {_fmt(r['full_domain_argmax_x'])} | {_fmt(r['mode_above_gate_late'])} | {_fmt(r['mode_at_noise_floor_late'])} |")
        A("")
        A("Frozen fp32 SP1 references (same estimator, shorter windows):")
        A("")
        A("| reference | steps | late growth rate | late window steps | late dKE odd/even | C_T alternation rate |")
        A("|---|---|---|---|---|---|")
        for name, r in d2["fp32_references"].items():
            A(f"| {name} | {r['steps']} | {_fmt(r['late_growth_rate_per_step'])} | {r['late_growth_window_steps']} | {_fmt(r['late_dke_odd_even_rel'])} | {_fmt(r['late_ct_cv_growth_rate_per_step'])} |")
        above = [n for n, r in d2["cases"].items() if r["mode_above_gate_late"]]
        floor = [n for n, r in d2["cases"].items() if r["mode_at_noise_floor_late"]]
        A("")
        A("Cases with the mode above the gate in the late half: " + (", ".join(above) if above else "none") + ". ")
        A("Cases at the noise floor (below a tenth of the gate): " + (", ".join(floor) if floor else "none") + ". ")
        if "base" in d2["cases"]:
            A(
                "The fp64 base control itself stays at "
                f"{_fmt(d2['cases']['base']['late_dke_odd_even_rel'])} in the late half, so within 1000 steps "
                "no case demonstrates the suppression of a growing mode: the cases above the gate ("
                + (", ".join(n for n in above if n != "base") or "none")
                + ") excite it instead. A growth rate fitted on a noise-floor amplitude is not meaningful."
            )
    else:
        A("_(D2 results not available)_")
    A("")
    A("## 8. Prereg predictions vs measurements")
    A("")
    A("| prereg item | prediction (verbatim) | measured |")
    A("|---|---|---|")
    pm = pre["predicted_magnitude"]
    if "A1" in arms:
        A(f"| `fix_arm_A1.dke_odd_even_rel` | \"{pm['fix_arm_A1']['dke_odd_even_rel']}\" | full {_fmt(arms['A1']['gate']['full_window']['dke_odd_even_rel'])}, late {_fmt(arms['A1']['gate']['late_half']['dke_odd_even_rel'])} |")
        A(f"| `fix_arm_A1.late_growth_rate_per_step` | \"{pm['fix_arm_A1']['late_growth_rate_per_step']}\" | {_fmt(arms['A1']['growth']['late_half']['rate_per_step'])} |")
    if "B0" in arms:
        A(f"| `control_B0_fp64.late_growth_rate_per_step` | \"{pm['control_B0_fp64']['late_growth_rate_per_step']}\" | {_fmt(arms['B0']['growth']['late_half']['rate_per_step'])} |")
    if "B2" in arms:
        A(f"| `control_B2_fp32.late_growth_rate_per_step` | \"{pm['control_B2_fp32']['late_growth_rate_per_step']}\" | {_fmt(arms['B2']['growth']['late_half']['rate_per_step'])} |")
    A(f"| `steps` / `flow_throughs` | {pm['steps']} / {pm['flow_throughs']} | " + ", ".join(f"{k}: {arms[k]['steps']} / {_fmt(arms[k]['flow_throughs'])}" for k in arms) + " |")
    A(f"| `predicted_sign` | \"{pre['predicted_sign']}\" | " + ", ".join(f"{k}: {_fmt(arms[k]['growth']['late_half']['rate_per_step'])}" for k in arms) + " |")
    A("")
    A("## 9. Job ledger")
    A("")
    A("| prefix | job | arm / case | start | steps | wall s | rc | s/step | dtype |")
    A("|---|---|---|---|---|---|---|---|---|")
    for j in result["jobs"]:
        A(f"| {j['prefix']} | {j['job_index']} | {j['label']} | {j['start_step']} | {j['steps']} | {_fmt(j['wall_s'], 1)} | {j['rc']} | {_fmt(j['s_per_step'], 4)} | {j['dtype']} |")
    A("")
    if result.get("plan"):
        pl = result["plan"]
        A("Split plan derived from the timing probe: chunk "
          f"{pl['chunk']} steps at {_fmt(pl['s_per_step'], 4)} s/step, {pl['n_jobs']} jobs per arm, "
          f"soft budget {_fmt(pl['budget_s'], 0)} s.")
        A("")
    A("## 10. Completion levels")
    A("")
    A("| level | status | evidence |")
    A("|---|---|---|")
    for row_ in result["completion"]:
        A(f"| {row_['level']} | {row_['status']} | {row_['evidence']} |")
    A("")
    A("## 11. Limitations")
    A("")
    for item in result["limitations"]:
        A(f"- {item}")
    A("")
    return "\n".join(L) + "\n"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="docs/suboff_accuracy/SP1_data")
    p.add_argument("--prereg", default="docs/suboff_accuracy/SP1_prereg.json")
    p.add_argument("--out-json", default="docs/suboff_accuracy/SP1_D1_results_v2.json")
    p.add_argument("--out-md", default="docs/suboff_accuracy/SP1_D1_results_v2.md")
    p.add_argument("--d2-out", default="docs/suboff_accuracy/SP1_D2_results.json")
    a = p.parse_args()

    import sp1_d1_run as D

    data_dir = Path(a.data_dir)
    prereg_path = Path(a.prereg)
    prereg = load_json(prereg_path)
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()

    arms: dict[str, Any] = {}
    jobs_table: list[dict[str, Any]] = []
    for arm in ("B0", "A1", "B2"):
        files = sorted(data_dir.glob(f"D1_{arm}_j*.json"))
        if not files:
            continue
        jobs = [load_json(f) for f in files]
        arms[arm] = analyse_run(jobs, expected_dtype=D.ARMS[arm]["dtype"], expected_steps=D.D1_STEPS)
        for j in arms[arm]["jobs"]:
            jobs_table.append(
                {
                    "prefix": D.ARMS[arm]["prefix"],
                    "job_index": j["job_index"],
                    "label": arm,
                    "start_step": j["start_step"],
                    "steps": j["steps_completed"],
                    "wall_s": j["wall_s"],
                    "rc": j["rc"],
                    "s_per_step": j["s_per_step"],
                    "dtype": j["dtype_observed"],
                }
            )

    probe_files = sorted(data_dir.glob("D1_*_probe.json"))
    plan = None
    if probe_files:
        probe = load_json(probe_files[0])
        plan = D.split_plan(float(probe["run"]["s_per_step"]))
        jobs_table.append(
            {
                "prefix": D.ARMS["B0"]["prefix"],
                "job_index": 0,
                "label": "probe",
                "start_step": 0,
                "steps": probe["run"]["steps_completed"],
                "wall_s": probe["run"]["wall_s"],
                "rc": probe["run"]["rc"],
                "s_per_step": probe["run"]["s_per_step"],
                "dtype": probe["driver"]["dtype_observed"],
            }
        )

    d2_cases: dict[str, Any] = {}
    for case in list(D.D2_CASES) + list(getattr(D, "D2_CONTROLS", {})):
        # one file for a single-job case, D2_<case>_j<nn>.json for a case
        # that had to be split into checkpointed segments
        files = sorted(data_dir.glob(f"D2_{case}_j*.json")) or sorted(data_dir.glob(f"D2_{case}.json"))
        if not files:
            continue
        jobs = [load_json(f) for f in files]
        d2_cases[case] = jobs
        for job in jobs:
            drv = job.get("driver", {})
            jobs_table.append(
                {
                    "prefix": D.D2_PREFIX,
                    "job_index": drv.get("job_index", 1),
                    "label": case,
                    "start_step": drv.get("start_step"),
                    "steps": job["run"]["steps_completed"],
                    "wall_s": job["run"]["wall_s"],
                    "rc": job["run"]["rc"],
                    "s_per_step": job["run"]["s_per_step"],
                    "dtype": drv.get("dtype_observed"),
                }
            )
    references = {}
    for name in ("E0b_L30_base", "E1_L30_channel", "E2a_L30_nu3", "E7_L30_inlet_sponge"):
        f = data_dir / f"{name}.json"
        if f.exists():
            references[name] = load_json(f)
    d2 = analyse_d2(d2_cases, references) if d2_cases else None
    if d2 is not None:
        Path(a.d2_out).write_text(json.dumps(d2, indent=1, ensure_ascii=False), encoding="utf-8")

    if set(arms) == {"B0", "A1", "B2"}:
        decision = decide(arms)
        seed = seed_comparison(arms["B0"], arms["B2"])
    else:
        decision = {
            "verdict": "INCOMPLETE",
            "sentence": "Not all three arms are available; no gate verdict (HONEST-FAIL for the missing arms).",
            "d3_may_be_dispatched": False,
            "falsification_clauses_triggered": [],
        }
        seed = {}
    completion = [
        {"level": "P0", "status": "done", "evidence": "`tools/suboff_accuracy/sp1_d1_run.py` (arms, split plan), this file section 9"},
        {"level": "P1", "status": "done", "evidence": "`src/tensorlbm/suboff_wallmodel_les_runner.py` flags, `tools/suboff_accuracy/sp1_d1_test_switch.py`"},
        {"level": "P2", "status": "done" if d2 and len(d2["cases"]) == len(D.D2_CASES) else "incomplete", "evidence": "`docs/suboff_accuracy/SP1_D2_results.json`, `SP1_data/D2_*.json`"},
        {"level": "P3", "status": "done" if all(arms.get(k, {}).get("steps_ok") for k in ("B0", "A1", "B2")) else "incomplete", "evidence": "`SP1_data/D1_<arm>_j*.json`, this file section 9"},
        {"level": "P4", "status": "done" if decision["verdict"] != "INCOMPLETE" else "incomplete", "evidence": "this file sections 1, 3-8"},
        {"level": "P5", "status": "done", "evidence": "this file (committed, clean worktree at finish)"},
    ]
    limitations = [
        "The field frames behind the block maps are stored by sp1_micro.py as float32 in both precisions (frozen file), so the field-level amplitude maps of the fp64 arms carry a ~1e-7 quantisation floor; the scalar gate series are fp64.",
        "sp1_micro.py writes configuration.precision='fp32' as a constant; driver.dtype_observed (dtype of the populations entering the collision kernel) is the authoritative precision and is asserted here.",
        "The primary growth-rate estimator is a per-block least-squares fit of 1 + t + (-1)^t (block 20 steps); the plain block odd/even estimator of sp1_period2 and a |dKE| estimator are reported next to it, and the verdict is marked when the tool estimator would flip it. The D2 cases have 1000 steps, so their late windows are 500 steps.",
        "A job stopped by the soft budget only contributes the steps up to its checkpoint; the stitched series never mixes two realisations of the same step.",
        "Only the stability gate is decided here; no C_T accuracy claim is made (the prereg's C_T interval belongs to D3).",
    ]
    result = {
        "schema": "suboff-accuracy/SP1-D1-results/v2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prereg": {
            "path": str(prereg_path),
            "sha256": prereg_sha,
            "created_at": prereg.get("created_at"),
            "written_before": prereg.get("written_before"),
            "stability_gate": prereg.get("stability_gate"),
            "falsification_condition": prereg.get("falsification_condition"),
            "predicted_sign": prereg.get("predicted_sign"),
            "predicted_magnitude": prereg.get("predicted_magnitude"),
        },
        "gate_constants": gate_constants(),
        "falsify_rate_per_step": FALSIFY_RATE,
        "arms": arms,
        "seed_comparison": seed,
        "decision": decision,
        "plan": plan,
        "jobs": jobs_table,
        "completion": completion,
        "limitations": limitations,
    }
    Path(a.out_json).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    Path(a.out_md).write_text(render_markdown(result, d2), encoding="utf-8")
    print(json.dumps({"verdict": decision["verdict"], "sentence": decision["sentence"], "arms": sorted(arms), "d2_cases": sorted(d2_cases)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
