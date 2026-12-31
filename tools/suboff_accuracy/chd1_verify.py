#!/usr/bin/env python3
"""CH-D1 independent recomputation for the SP1-D1 stability-gate challenge.

Everything here is recomputed from the per-job micro JSON files of
``docs/suboff_accuracy/SP1_data`` with independently written estimators
(no import of the SP1 analysis modules for the numbers).  The script writes a
single intermediate JSON (``CHD1_recompute.json``) that feeds the challenge
report.

Sections
--------
K4  stitching: per-job step ranges, contiguity, and overlap re-simulation
    comparison (a resumed job re-simulates steps beyond the previous
    checkpoint; the two copies are compared step by step).
K1/K2/K3  gate readings of the three arms: odd/even, Nyquist bin ratios,
    sub-window scans after step 1000, classification label, block envelopes.
K4  block-boundary detector: local jump ratio and pre/post detrended Nyquist
    amplitude at every splice.
K5  late-window growth-rate fits with four estimators plus a permutation
    sign-stability test.
K6  the fp64 L=30 diagnostic cases.
K7  section 9 of the results markdown against the shared ledger (optional
    ``--ledger`` argument; only run identifiers and counts are stored).
K8  branch test suite and the switch-off checksum (optional, guarded).
K9  regeneration of the results markdown/JSON from the micro JSON and diff.
K10 pre-registration fidelity: verbatim quotes, hash, GATE_* constants.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

#: Gate constants copied from the pre-registration (not imported from the
#: SP1 modules, so that any drift would show up as a mismatch below).
GATE = {
    "GATE_ODD_EVEN_REL": 1.0e-3,
    "GATE_NYQUIST_FRACTION": 1.0e-2,
    "GATE_NYQUIST_TO_NEXT": 3.0,
    "GATE_NYQUIST_AMP_REL": 1.0e-3,
    "GATE_SHORT_PERIOD_STEPS": 8.0,
    "GATE_SIGN_FLIP_RATE": 0.25,
}
GATE_HALF_DRIFT_PCT = 2.0
GATE_LINEAR_TREND_PCT = 1.0
D1_STEPS = 4000
D2_STEPS = 1000
LATE_FIRST = 2000
FALSIFY_AFTER = 1000
GROWTH_BLOCK = 20
BOUNDARY_HALF = 20
BOUNDARY_MIN_AMPLITUDE = 1.0e-5
NOISE_FLOOR_FRACTION = 0.1
PERMUTATIONS = 2000
PERMUTATION_SEED = 20261231


# ---------------------------------------------------------------------------
# basic estimators (independent implementations)
# ---------------------------------------------------------------------------
def odd_even_stats(x: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(x, dtype=np.float64)
    n = a.size - (a.size % 2)
    odd, even = a[1:n:2], a[0:n:2]
    diffs = odd - even
    scale = float(np.mean((np.abs(odd) + np.abs(even)) / 2.0))
    mean_diff = float(np.mean(diffs))
    mean_abs = float(np.mean(np.abs(diffs)))
    return {
        "n_samples": int(a.size),
        "scale": scale,
        "mean_diff": mean_diff,
        "odd_even_rel": abs(mean_diff) / scale if scale > 0.0 else 0.0,
        "alternation_index": mean_abs / scale if scale > 0.0 else 0.0,
        "coherence": abs(mean_diff) / mean_abs if mean_abs > 0.0 else 0.0,
    }


def nyquist_stats(x: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(x, dtype=np.float64)
    n = a.size - (a.size % 2)
    a = a[:n]
    if n < 4:
        return {
            "n_samples": int(n),
            "nyquist_to_next": 0.0,
            "nyquist_fraction": 0.0,
            "nyquist_amp_rel": 0.0,
            "dominant_period_steps": None,
            "dominant_is_nyquist": False,
            "dominant_amp_rel": 0.0,
            "dominant_to_next": 0.0,
            "detrended_rms": 0.0,
        }
    t = np.arange(n, dtype=np.float64)
    t -= t.mean()
    x0 = a - a.mean()
    denom = float(np.sum(t * t))
    slope = float(np.sum(t * x0) / denom) if denom > 0.0 else 0.0
    resid = x0 - slope * t
    power = np.abs(np.fft.rfft(resid)) ** 2
    power[0] = 0.0
    nyq = float(power[-1])
    others = power[1:-1]
    total = 2.0 * float(np.sum(others)) + nyq
    one = power.copy()
    one[1:-1] *= 2.0
    k_dom = int(np.argmax(one[1:]) + 1)
    next_power = 2.0 * float(np.max(others)) if others.size else 0.0
    scale = float(np.mean(np.abs(a)))
    others_dom = np.delete(one, k_dom)
    others_dom[0] = 0.0
    dom_next = float(np.max(others_dom)) if others_dom.size else 0.0
    return {
        "n_samples": int(n),
        "nyquist_fraction": nyq / total if total > 0.0 else 0.0,
        "nyquist_to_next": nyq / next_power if next_power > 0.0 else float("inf"),
        "nyquist_amp_rel": (math.sqrt(nyq) / float(n) / scale) if scale > 0.0 else 0.0,
        "dominant_period_steps": float(n) / float(k_dom),
        "dominant_is_nyquist": bool(k_dom == n // 2),
        "dominant_amp_rel": (math.sqrt(float(one[k_dom])) / float(n) / scale) if scale > 0.0 else 0.0,
        "dominant_to_next": float(one[k_dom]) / dom_next if dom_next > 0.0 else float("inf"),
        "detrended_rms": float(np.sqrt(np.mean(resid**2))),
    }


def drift_and_trend(x: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(x, dtype=np.float64)
    n = a.size
    half = n // 2
    mean = float(np.mean(a))
    if half < 1 or mean == 0.0:
        return {"half_mean_drift_pct": None, "linear_trend_pct": None}
    early = float(np.mean(a[:half]))
    late = float(np.mean(a[half:]))
    t = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    slope = float(np.sum(t * (a - mean)) / np.sum(t * t)) if np.sum(t * t) > 0.0 else 0.0
    return {
        "half_mean_drift_pct": abs(late - early) / abs(mean) * 100.0,
        "linear_trend_pct": abs(slope) * (n - 1) / abs(mean) * 100.0,
    }


def classify(x: Sequence[float]) -> dict[str, Any]:
    oe = odd_even_stats(x)
    ny = nyquist_stats(x)
    dr = drift_and_trend(x)
    trips = []
    if oe["odd_even_rel"] >= GATE["GATE_ODD_EVEN_REL"]:
        trips.append("odd_even_rel")
    if (
        ny["nyquist_fraction"] >= GATE["GATE_NYQUIST_FRACTION"]
        and ny["nyquist_to_next"] >= GATE["GATE_NYQUIST_TO_NEXT"]
        and ny["nyquist_amp_rel"] >= GATE["GATE_NYQUIST_AMP_REL"]
    ):
        trips.append("nyquist_peak")
    dom_period = ny.get("dominant_period_steps")
    if (
        not ny.get("dominant_is_nyquist")
        and dom_period is not None
        and dom_period <= GATE["GATE_SHORT_PERIOD_STEPS"]
        and ny["dominant_amp_rel"] >= GATE["GATE_NYQUIST_AMP_REL"]
        and ny["dominant_to_next"] >= GATE["GATE_NYQUIST_TO_NEXT"]
    ):
        trips.append("short_period_peak")
    if "nyquist_peak" in trips or ("odd_even_rel" in trips and ny.get("dominant_is_nyquist")):
        label = "period2"
    elif "short_period_peak" in trips:
        label = "grid_scale_oscillation"
    elif trips:
        label = "sub_nyquist_oscillation"
    else:
        drift, trend = dr["half_mean_drift_pct"], dr["linear_trend_pct"]
        if drift is None or trend is None:
            label = "nonstationary"
        elif drift <= GATE_HALF_DRIFT_PCT and trend <= GATE_LINEAR_TREND_PCT:
            label = "stationary"
        elif drift > GATE_HALF_DRIFT_PCT and trend > GATE_LINEAR_TREND_PCT:
            label = "transient"
        else:
            label = "nonstationary"
    crit1 = oe["odd_even_rel"] < GATE["GATE_ODD_EVEN_REL"]
    crit2 = (
        ny["nyquist_amp_rel"] < GATE["GATE_NYQUIST_AMP_REL"]
        and ny["nyquist_to_next"] < GATE["GATE_NYQUIST_TO_NEXT"]
    )
    return {
        "n_samples": int(len(x)),
        "odd_even": oe,
        "nyquist": ny,
        "drift": dr,
        "label": label,
        "gate_trips": trips,
        "prereg_criterion_1_odd_even": bool(crit1),
        "prereg_criterion_2_nyquist": bool(crit2),
        "prereg_gate_pass": bool(crit1 and crit2),
    }


def subwindow_scan(x: Sequence[float], after: int, width: int) -> dict[str, Any]:
    a = np.asarray(x, dtype=np.float64)
    worst = {"value": 0.0, "start_step": None}
    first_above = None
    n_windows = 0
    for i in range(int(after), a.size - width + 1, width):
        seg = a[i : i + width]
        v = odd_even_stats(seg)["odd_even_rel"]
        n_windows += 1
        if v > worst["value"]:
            worst = {"value": float(v), "start_step": int(i + 1)}
        if first_above is None and v >= GATE["GATE_ODD_EVEN_REL"]:
            first_above = int(i + 1)
    return {
        "after_step": int(after),
        "width": int(width),
        "n_windows": n_windows,
        "worst_odd_even_rel": worst,
        "first_above_gate_start_step": first_above,
    }


# ---------------------------------------------------------------------------
# stitching
# ---------------------------------------------------------------------------
def _job_meta(job: dict[str, Any]) -> dict[str, Any]:
    drv = job.get("driver") or {}
    run = job.get("run") or {}
    return {
        "name": job.get("name"),
        "job_index": int(drv.get("job_index", 1)),
        "start_step_declared": int(drv.get("start_step") or 0),
        "checkpoint_step": drv.get("checkpoint_step"),
        "steps_completed": int(run.get("steps_completed", 0)),
        "rc": int(run.get("rc", 0)),
        "dtype_observed": drv.get("dtype_observed"),
        "inlet_sponge": drv.get("inlet_sponge"),
        "far_field_once": drv.get("far_field_once"),
    }


def stitch_jobs(jobs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Independent stitching of per-job ke_roi series.

    Rule (same physics as checkpoint/resume, derived here from the job
    metadata): a job starts at its declared start step, or, when the driver
    block did not record a start step for a resumed job (start 0 with
    job_index > 1), at the end of the stitched history.  A job stopped by the
    wall-clock budget or by an exception contributes only the steps up to its
    checkpoint; a completed job contributes all its steps.  Steps beyond the
    checkpoint of the stopping job are re-simulated by the next job and are
    excluded from the stitched series, but the two copies are compared below.
    """
    ordered = sorted(jobs, key=lambda j: _job_meta(j)["job_index"])
    series: list[float] = []
    bounds: list[int] = []
    rows: list[dict[str, Any]] = []
    overlaps: list[dict[str, Any]] = []
    prev_global_start = None
    prev_done = None
    prev_values: list[float] | None = None
    cur = 0
    for job in ordered:
        meta = _job_meta(job)
        values = [float(v) for v in job["series"]["ke_roi"]]
        start = meta["start_step_declared"]
        inferred = False
        if start != cur:
            if meta["job_index"] > 1:
                start = cur
                inferred = True
            else:
                raise ValueError(f"job {meta['job_index']} starts at {start}, history ends at {cur}")
        done = meta["steps_completed"]
        ckpt = meta["checkpoint_step"]
        if meta["rc"] == 0:
            keep = done
        else:
            keep = 0 if ckpt is None else max(0, min(done, int(ckpt) - start))
        if len(values) < keep:
            raise ValueError(f"job {meta['job_index']} has {len(values)} samples, needs {keep}")
        if start > 0:
            bounds.append(int(start))
        # overlap of this job's simulated range with the previous job's tail
        if prev_global_start is not None and prev_values is not None and prev_done is not None:
            prev_end = prev_global_start + prev_done
            ov_start = start
            ov_end = min(prev_end, start + done)
            if ov_end > ov_start:
                n_ov = ov_end - ov_start
                a = np.asarray(
                    prev_values[ov_start - prev_global_start : ov_start - prev_global_start + n_ov],
                    dtype=np.float64,
                )
                b = np.asarray(values[:n_ov], dtype=np.float64)
                diff = np.abs(a - b)
                rel = diff / np.maximum(np.abs(a), 1e-30) if a.size else diff
                first_div = None
                for k in range(n_ov):
                    if diff[k] > 1.0e-9:
                        first_div = int(ov_start + k)
                        break
                overlaps.append(
                    {
                        "from_job": meta["job_index"] - 1,
                        "to_job": meta["job_index"],
                        "step_range": [int(ov_start), int(ov_end - 1)],
                        "n_steps": int(n_ov),
                        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
                        "max_rel_diff": float(rel.max()) if rel.size else 0.0,
                        "first_step_diff_gt_1e-9": first_div,
                    }
                )
        series.extend(values[:keep])
        rows.append(
            {
                **meta,
                "start_step": int(start),
                "start_inferred": inferred,
                "steps_kept": int(keep),
                "global_range": [int(start), int(start + keep - 1)] if keep > 0 else None,
            }
        )
        prev_global_start, prev_done, prev_values = start, done, values
        cur += keep
    arr = np.asarray(series, dtype=np.float64)
    # contiguity checks
    contiguous = True
    pos = 0
    for row in rows:
        keep = row["steps_kept"]
        if row["start_step"] != pos:
            contiguous = False
        pos += keep
    contiguous = contiguous and pos == arr.size
    return {
        "series": arr,
        "steps": int(arr.size),
        "boundaries": bounds,
        "jobs": rows,
        "overlaps": overlaps,
        "contiguous": bool(contiguous),
        "no_duplicate_steps": bool(contiguous),
        "n_boundaries": len(bounds),
    }


# ---------------------------------------------------------------------------
# growth-rate estimators
# ---------------------------------------------------------------------------
def detrended_envelope(x: Sequence[float], block: int = GROWTH_BLOCK) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    b = block - (block % 2)
    n = (a.size // b) * b
    out = []
    t = np.arange(b, dtype=np.float64)
    design = np.stack([np.ones(b), t, (-1.0) ** t], axis=1)
    pinv = np.linalg.pinv(design)
    for i in range(0, n, b):
        out.append(abs(float((pinv @ a[i : i + b])[2])))
    return np.asarray(out, dtype=np.float64)


def block_oe_envelope(x: Sequence[float], block: int = GROWTH_BLOCK) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    b = block - (block % 2)
    out = []
    for i in range(0, a.size - b + 1, b):
        seg = a[i : i + b]
        out.append(abs(float(np.mean(seg[1::2]) - np.mean(seg[0::2]))))
    return np.asarray(out, dtype=np.float64)


def abs_delta_envelope(x: Sequence[float], block: int = GROWTH_BLOCK) -> np.ndarray:
    d = np.abs(np.diff(np.asarray(x, dtype=np.float64)))
    n = (d.size // block) * block
    return np.asarray([float(d[i : i + block].mean()) for i in range(0, n, block)])


def nyquist_mean_envelope(x: Sequence[float], block: int = GROWTH_BLOCK) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    b = block - (block % 2)
    sign = (-1.0) ** np.arange(b)
    return np.asarray(
        [abs(float(np.mean(a[i : i + b] * sign))) for i in range(0, a.size - b + 1, b)],
        dtype=np.float64,
    )


def loglinear_fit(envelope: Sequence[float], block: int = GROWTH_BLOCK) -> dict[str, Any]:
    e = np.asarray(envelope, dtype=np.float64)
    pos = e > 0.0
    if int(pos.sum()) < 3:
        return {"rate_per_step": None, "r2": None, "n_blocks": int(e.size)}
    idx = np.arange(e.size, dtype=np.float64)[pos]
    y = np.log(e[pos])
    xm, ym = idx.mean(), y.mean()
    denom = float(np.sum((idx - xm) ** 2))
    if denom <= 0.0:
        return {"rate_per_step": None, "r2": None, "n_blocks": int(e.size)}
    slope = float(np.sum((idx - xm) * (y - ym)) / denom)
    resid = y - (ym + slope * (idx - xm))
    sst = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / sst if sst > 0.0 else None
    return {
        "rate_per_step": slope / float(block),
        "rate_per_block": slope,
        "r2": r2,
        "n_blocks": int(e.size),
    }


def growth_block(series: Sequence[float], first: int) -> dict[str, Any]:
    seg = np.asarray(series, dtype=np.float64)[int(first) :]
    envs = {
        "primary_detrended_fit": detrended_envelope(seg),
        "tool_block_odd_even": block_oe_envelope(seg),
        "abs_delta": abs_delta_envelope(seg),
        "block_meanz_nyquist": nyquist_mean_envelope(seg),
    }
    out = {"window": [int(first), int(first + seg.size)], "block": GROWTH_BLOCK}
    for name, env in envs.items():
        fit = loglinear_fit(env, GROWTH_BLOCK)
        out[name] = {
            "rate_per_step": fit["rate_per_step"],
            "r2": fit["r2"],
            "n_blocks": fit["n_blocks"],
        }
    # half-median ratio estimator of the detrended envelope
    ep = envs["primary_detrended_fit"]
    half = ep.size // 2
    if half >= 1:
        m1 = float(np.median(ep[:half]))
        m2 = float(np.median(ep[half:]))
        out["half_median_ratio"] = {
            "rate_per_step": (
                math.log(m2 / m1) / (seg.size / 2.0) if m1 > 0.0 and m2 > 0.0 else None
            ),
            "first_half_median": m1,
            "second_half_median": m2,
        }
    else:
        out["half_median_ratio"] = {"rate_per_step": None}
    # permutation sign stability of the primary fit
    rng = np.random.default_rng(PERMUTATION_SEED)
    obs = out["primary_detrended_fit"]["rate_per_step"]
    pos = 0
    at_least = 0
    if obs is not None and ep.size >= 3:
        for _ in range(PERMUTATIONS):
            fit = loglinear_fit(rng.permutation(ep), GROWTH_BLOCK)
            s = fit["rate_per_step"]
            if s is None:
                continue
            if s > 0.0:
                pos += 1
            if abs(s) >= abs(obs):
                at_least += 1
        out["permutation"] = {
            "n_permutations": PERMUTATIONS,
            "fraction_positive_slope": pos / float(PERMUTATIONS),
            "p_two_sided_abs_slope": at_least / float(PERMUTATIONS),
        }
    else:
        out["permutation"] = None
    return out


# ---------------------------------------------------------------------------
# block-boundary artifact detector
# ---------------------------------------------------------------------------
def boundary_report(series: Sequence[float], boundaries: Sequence[int]) -> dict[str, Any]:
    a = np.asarray(series, dtype=np.float64)
    d = np.abs(np.diff(a))
    env = detrended_envelope(a, GROWTH_BLOCK)
    rows = []
    for b in boundaries:
        b = int(b)
        if b <= 0 or b >= a.size:
            continue
        jump = float(abs(a[b] - a[b - 1]))
        lo, hi = max(1, b - BOUNDARY_HALF), min(a.size, b + BOUNDARY_HALF + 1)
        loc = [float(d[i - 1]) for i in range(lo, hi) if i != b]
        local_median = float(np.median(loc)) if loc else 0.0
        jump_ratio = jump / local_median if local_median > 0.0 else float("inf")
        pre = detrended_envelope(a[max(0, b - GROWTH_BLOCK) : b], GROWTH_BLOCK)
        post = detrended_envelope(a[b : min(a.size, b + GROWTH_BLOCK)], GROWTH_BLOCK)
        amp_pre = float(pre[-1]) if pre.size else 0.0
        amp_post = float(post[0]) if post.size else 0.0
        scale_pre = float(np.mean(np.abs(a[max(0, b - GROWTH_BLOCK) : b]))) if b > 0 else 0.0
        scale_post = float(np.mean(np.abs(a[b : min(a.size, b + GROWTH_BLOCK)]))) if b < a.size else 0.0
        rel_pre = 2.0 * amp_pre / scale_pre if scale_pre > 0.0 else 0.0
        rel_post = 2.0 * amp_post / scale_post if scale_post > 0.0 else 0.0
        ratio = rel_post / rel_pre if rel_pre > 0.0 else float("inf")
        material = bool(ratio > 2.0 and rel_post >= BOUNDARY_MIN_AMPLITUDE)
        rows.append(
            {
                "boundary_step": b,
                "jump": jump,
                "local_median_abs_dke": local_median,
                "jump_ratio": jump_ratio,
                "rel_amp_pre20": rel_pre,
                "rel_amp_post20": rel_post,
                "amp_post_over_pre": ratio,
                "material_restart_artifact": material,
            }
        )
    flagged = [r for r in rows if r["material_restart_artifact"]]
    # context: distribution of adjacent 20-step block amplitude ratios away
    # from the boundaries (how large a ratio occurs naturally in this series)
    rel_blocks = []
    for k in range(env.size):
        seg = a[k * GROWTH_BLOCK : (k + 1) * GROWTH_BLOCK]
        sc = float(np.mean(np.abs(seg))) if seg.size else 0.0
        rel_blocks.append(2.0 * float(env[k]) / sc if sc > 0.0 else 0.0)
    adj = []
    bset = {int(b) for b in boundaries}
    for k in range(1, len(rel_blocks)):
        blk_start = k * GROWTH_BLOCK
        if any(abs(blk_start - b) < GROWTH_BLOCK for b in bset):
            continue
        if rel_blocks[k - 1] > 0.0:
            adj.append(rel_blocks[k] / rel_blocks[k - 1])
    adj_stats = (
        {
            "p50": float(np.percentile(adj, 50)),
            "p90": float(np.percentile(adj, 90)),
            "p99": float(np.percentile(adj, 99)),
            "max": float(np.max(adj)),
            "n_pairs": len(adj),
        }
        if adj
        else None
    )
    return {
        "block": GROWTH_BLOCK,
        "min_amplitude_for_flag": BOUNDARY_MIN_AMPLITUDE,
        "boundaries": rows,
        "n_boundaries": len(rows),
        "max_jump_ratio": max((r["jump_ratio"] for r in rows), default=None),
        "median_jump_ratio": float(np.median([r["jump_ratio"] for r in rows])) if rows else None,
        "max_amp_post_over_pre": max(
            (r["amp_post_over_pre"] for r in rows if math.isfinite(r["amp_post_over_pre"])),
            default=None,
        ),
        "flagged_material": flagged,
        "interior_adjacent_block_ratio": adj_stats,
        "clean": len(flagged) == 0,
        "interior_block_envelope_median": float(np.median(env)) if env.size else None,
    }


# ---------------------------------------------------------------------------
# data loading and sections
# ---------------------------------------------------------------------------
def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def arm_report(jobs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    st = stitch_jobs(jobs)
    ke = st["series"]
    full = classify(ke)
    late = classify(ke[LATE_FIRST:])
    scan250 = subwindow_scan(ke, FALSIFY_AFTER, 250)
    scan100 = subwindow_scan(ke, FALSIFY_AFTER, 100)
    window_1000_2000 = odd_even_stats(ke[1000:2000])["odd_even_rel"]
    growth = {
        "full": growth_block(ke, 0),
        "late_half": growth_block(ke, LATE_FIRST),
        "last_1000": growth_block(ke, max(0, ke.size - 1000)),
    }
    dtypes = sorted({str(r["dtype_observed"]) for r in st["jobs"]})
    flags = sorted({(bool(r["inlet_sponge"]), bool(r["far_field_once"])) for r in st["jobs"]})
    prereg_pass = bool(
        full["prereg_criterion_1_odd_even"]
        and full["prereg_criterion_2_nyquist"]
        and late["prereg_criterion_1_odd_even"]
        and late["prereg_criterion_2_nyquist"]
    )
    return {
        "steps": st["steps"],
        "dtypes_observed": dtypes,
        "switch_flags": [list(f) for f in flags],
        "contiguous": st["contiguous"],
        "no_duplicate_steps": st["no_duplicate_steps"],
        "boundaries": st["boundaries"],
        "jobs": st["jobs"],
        "overlaps": st["overlaps"],
        "gate": {
            "full_window": full,
            "late_half": late,
            "prereg_gate_pass": prereg_pass,
            "late_odd_even_ge_gate": bool(
                late["odd_even"]["odd_even_rel"] >= GATE["GATE_ODD_EVEN_REL"]
            ),
        },
        "subwindow_250": scan250,
        "subwindow_100": scan100,
        "odd_even_window_1000_2000": window_1000_2000,
        "growth": growth,
        "boundary_report": boundary_report(ke, st["boundaries"]),
        "flow_throughs": st["steps"] / 2000.0,
    }


def d2_case_report(jobs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    st = stitch_jobs(jobs)
    ke = st["series"]
    late_first = ke.size // 2
    late = classify(ke[late_first:])
    full = classify(ke)
    job0 = jobs[0]
    cfg = job0.get("configuration") or {}
    drv = job0.get("driver") or {}
    return {
        "steps": st["steps"],
        "config": {
            "geometry": cfg.get("geometry"),
            "solid_handling": cfg.get("solid_handling"),
            "ramp_steps": cfg.get("ramp_steps"),
            "nu_scale": cfg.get("nu_scale"),
            "re": cfg.get("re"),
            "L": cfg.get("L"),
            "inlet_sponge": drv.get("inlet_sponge"),
            "far_field_once": drv.get("far_field_once"),
            "dtype_observed": drv.get("dtype_observed"),
        },
        "contiguous": st["contiguous"],
        "boundaries": st["boundaries"],
        "overlaps": st["overlaps"],
        "late_half": late,
        "full_window": full,
        "growth_late_half": growth_block(ke, late_first),
        "at_noise_floor": bool(
            late["odd_even"]["odd_even_rel"] < NOISE_FLOOR_FRACTION * GATE["GATE_ODD_EVEN_REL"]
        ),
        "above_gate": bool(late["odd_even"]["odd_even_rel"] >= GATE["GATE_ODD_EVEN_REL"]),
        "boundary_report": boundary_report(ke, st["boundaries"]),
        "_series": ke,
    }


def parse_section9(md_text: str) -> list[dict[str, Any]]:
    i = md_text.find("## 9")
    j = md_text.find("## 10")
    rows = []
    for line in md_text[i:j].splitlines():
        if not line.startswith("| sasp1"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        rows.append(
            {
                "prefix": parts[0],
                "job": int(parts[1]),
                "label": parts[2],
                "start": int(parts[3]),
                "steps": int(parts[4]),
                "wall_s": float(parts[5]),
                "rc": int(parts[6]),
                "s_per_step": float(parts[7]),
                "dtype": parts[8],
            }
        )
    return rows


def ledger_section(ledger_path: Path | None, section9_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ledger_available": False,
        "section9_rows": len(section9_rows),
        "section9_by_label": {},
    }
    counts: dict[str, int] = {}
    for r in section9_rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    out["section9_by_label"] = counts
    out["section9_by_arm"] = {
        "B0": sum(1 for r in section9_rows if r["label"] == "B0"),
        "A1": sum(1 for r in section9_rows if r["label"] == "A1"),
        "B2": sum(1 for r in section9_rows if r["label"] == "B2"),
        "probe": sum(1 for r in section9_rows if r["label"] == "probe"),
        "L30": sum(
            1
            for r in section9_rows
            if r["label"] in ("base", "channel", "nu10", "ramp0", "solid_flatplate", "farfield_once")
        ),
    }
    if ledger_path is None or not ledger_path.exists():
        return out
    rows = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("lane") == "SP1-D1":
            rows.append(row)
    out["ledger_available"] = True
    out["ledger_rows"] = len(rows)
    out["ledger_distinct_job_ids"] = len({str(r.get("job_id")) for r in rows})
    with_path = [r for r in rows if r.get("source_path")]
    without_path = [r for r in rows if not r.get("source_path")]
    out["ledger_rows_with_source_path"] = len(with_path)
    out["ledger_rows_without_source_path"] = len(without_path)

    # expected contributing source files from section 9
    expected = set()
    for r in section9_rows:
        if r["label"] == "B0":
            expected.add(f"D1_B0_j{r['job']:02d}.json")
        elif r["label"] == "A1":
            expected.add(f"D1_A1_j{r['job']:02d}.json")
        elif r["label"] == "B2":
            expected.add(f"D1_B2_j{r['job']:02d}.json")
        elif r["label"] == "probe":
            expected.add("D1_B0_probe.json")
    # D2 contributing jobs: compare by stored file list in SP1_data
    data_dir = None
    matched_files = set()
    for r in with_path:
        matched_files.add(Path(str(r["source_path"])).name)
    d1_missing = sorted(f for f in expected if f not in matched_files)
    out["section9_d1_files_missing_in_ledger_with_path"] = d1_missing
    # non-contributing rows: categorize by note text
    categories: dict[str, list[str]] = {
        "initial_exception": [],
        "process_abort_heap_corruption": [],
        "architecture_guard_refused": [],
        "aborted_contributes_50_steps": [],
        "other": [],
    }
    for r in without_path:
        note = str(r.get("note") or "")
        rid = str(r.get("run_id") or "")
        if "REFUSED" in note:
            categories["architecture_guard_refused"].append(rid)
        elif "FrozenInstanceError" in note:
            categories["initial_exception"].append(rid)
        elif "heap corruption" in note or "process aborted" in note:
            categories["process_abort_heap_corruption"].append(rid)
        elif "ABORTED" in note:
            categories["aborted_contributes_50_steps"].append(rid)
        else:
            categories["other"].append(rid)
    out["ledger_rows_without_path_categories"] = {
        k: {"count": len(v), "run_ids": v} for k, v in categories.items()
    }
    contributing = len(with_path) + len(categories["aborted_contributes_50_steps"])
    non_contributing = len(rows) - contributing
    out["contributing_jobs"] = contributing
    out["non_contributing_jobs"] = non_contributing
    out["cap_jobs"] = 24
    out["cap_ratio_contributing"] = contributing / 24.0
    out["cap_ratio_total_submitted"] = len(rows) / 24.0
    out["all_section9_covered"] = bool(
        contributing == len(section9_rows)
        and len(d1_missing) <= len(categories["aborted_contributes_50_steps"])
    )
    return out


def prereg_section(
    prereg_path: Path, results_md: str, period2_src: str, repo_root: Path
) -> dict[str, Any]:
    prereg = load_json(prereg_path)
    i = results_md.find("## 2")
    j = results_md.find("## 3")
    sec2 = results_md[i:j]
    checks = {
        "criterion_1_verbatim": prereg["stability_gate"]["criteria"][0] in sec2,
        "criterion_2_verbatim": prereg["stability_gate"]["criteria"][1] in sec2,
        "falsification_condition_verbatim": prereg["falsification_condition"] in sec2,
        "predicted_sign_verbatim": prereg["predicted_sign"] in sec2,
        "supporting_verbatim": prereg["stability_gate"]["supporting"] in sec2,
    }
    sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    sha_in_md = sha in results_md
    # extract GATE_* values from the source text
    gate_src = {}
    for name in GATE:
        value = None
        for line in period2_src.splitlines():
            if line.replace(" ", "").startswith(name + "="):
                raw = line.split("=", 1)[1].strip()
                try:
                    value = float(raw)
                except ValueError:
                    value = None
                break
        gate_src[name] = value
    gate_match = {
        name: bool(gate_src[name] is not None and abs(gate_src[name] - GATE[name]) < 1e-15)
        for name in GATE
    }
    # branch diff of sp1_period2.py against the base branch (empty = unchanged)
    diff_stat = None
    try:
        proc = subprocess.run(
            ["git", "diff", "--stat", "origin/main", "HEAD", "--", "tools/suboff_accuracy/sp1_period2.py"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            diff_stat = proc.stdout.strip()
    except Exception:
        diff_stat = None
    # creation timestamp quoted in section 2 vs prereg
    created_in_md = str(prereg.get("created_at", "")) in results_md
    return {
        "prereg_sha256": sha,
        "prereg_sha256_in_results_md": bool(sha_in_md),
        "created_at_in_results_md": bool(created_in_md),
        "quotes": checks,
        "gate_constants_from_source": gate_src,
        "gate_constants_expected": GATE,
        "gate_constants_match": gate_match,
        "all_gate_constants_match": all(gate_match.values()),
        "period2_diff_vs_base_empty": (diff_stat == ""),
        "period2_diff_stat": diff_stat,
        "falsification_condition": prereg["falsification_condition"],
        "confirmation_run_status": prereg["confirmation_run"]["status"],
        "window_semantics": {
            "prereg_text": ">= 1e-3 at any time after step 1000",
            "analysis_windows": "non-overlapping 250-step and 100-step windows from step 1001",
            "late_half_implemented": "series[2000:4000]",
            "trailing_tail_unscanned_by_subwindows": {
                "width_100_last_scanned_step": 3900,
                "width_250_last_scanned_step": 3750,
                "run_length": 4000,
            },
        },
    }


def regeneration_section(repo_root: Path, timeout_s: int = 90) -> dict[str, Any]:
    """Run sp1_d1_analysis.py to a unique temp directory and diff the output."""
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="chd1_regen_"))
    out_json = tmp / "SP1_D1_results.json"
    out_md = tmp / "SP1_D1_results.md"
    out_d2 = tmp / "SP1_D2_results.json"
    env = {"PYTHONPATH": "tools/suboff_accuracy"}
    import os

    full_env = dict(os.environ)
    full_env.update(env)
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools" / "suboff_accuracy" / "sp1_d1_analysis.py"),
            "--data-dir",
            "docs/suboff_accuracy/SP1_data",
            "--prereg",
            "docs/suboff_accuracy/SP1_prereg.json",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--d2-out",
            str(out_d2),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=full_env,
    )
    if proc.returncode != 0:
        return {"ok": False, "returncode": proc.returncode, "stderr_tail": proc.stderr[-300:]}
    a = (repo_root / "docs" / "suboff_accuracy" / "SP1_D1_results.md").read_text(encoding="utf-8").splitlines()
    b = out_md.read_text(encoding="utf-8").splitlines()
    diffs = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]

    def _norm(line: str) -> str:
        if line.startswith("Generated "):
            return "Generated <timestamp> by " + line.split(" by ", 1)[-1]
        return line

    an = [_norm(x) for x in a]
    bn = [_norm(x) for x in b]
    numeric_diffs = [(i, x, y) for i, (x, y) in enumerate(zip(an, bn)) if x != y]
    ra = load_json(repo_root / "docs" / "suboff_accuracy" / "SP1_D1_results.json")
    rb = load_json(out_json)
    ra2, rb2 = dict(ra), dict(rb)
    ra2.pop("generated_utc", None)
    rb2.pop("generated_utc", None)
    d2a = load_json(repo_root / "docs" / "suboff_accuracy" / "SP1_D2_results.json")
    d2b = load_json(out_d2)
    return {
        "ok": True,
        "md_lines_reference": len(a),
        "md_lines_regenerated": len(b),
        "md_diff_lines": len(diffs),
        "md_numeric_diff_lines": len(numeric_diffs),
        "md_diff_lines_content": [
            {"line": d[0] + 1, "reference": _norm(d[1])[:120], "regenerated": _norm(d[2])[:120]}
            for d in diffs[:5]
        ],
        "json_identical_except_timestamp": bool(ra2 == rb2),
        "d2_json_identical": bool(d2a == d2b),
    }


def branch_test_section(repo_root: Path, timeout_s: int = 120) -> dict[str, Any]:
    out: dict[str, Any] = {}
    test_files = [
        "tools/suboff_accuracy/sp1_d1_test_analysis.py",
        "tools/suboff_accuracy/sp1_d1_test_switch.py",
    ]
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *test_files],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        import re as _re

        tail = [
            _re.sub(r" in \d+(?:\.\d+)?s", "", line)
            for line in (proc.stdout or "").strip().splitlines()[-3:]
        ]
        out["pytest_returncode"] = proc.returncode
        out["pytest_tail"] = tail
        out["pytest_passed"] = bool(proc.returncode == 0)
        import re

        m = re.search(r"(\d+) passed", proc.stdout or "")
        out["pytest_passed_count"] = int(m.group(1)) if m else None
        out["test_files"] = test_files
    except Exception as exc:  # noqa: BLE001
        out["pytest_error"] = type(exc).__name__
    # independently recompute the switch-off golden checksum (L=16 smoke)
    try:
        tools_dir = str(repo_root / "tools" / "suboff_accuracy")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import sp1_d1_test_switch as T

        hashes, artifact_digest, _ = T.run_state(T.R, 1)
        out["golden_state_match"] = bool(hashes[-1] == T.GOLDEN_STATE_SHA256)
        out["golden_artifact_match"] = bool(artifact_digest == T.GOLDEN_ARTIFACT_SHA256)
        out["golden_state_sha256_prefix"] = hashes[-1][:16]
        out["golden_artifact_sha256_prefix"] = artifact_digest[:16]
    except Exception as exc:  # noqa: BLE001
        out["golden_error"] = type(exc).__name__
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="docs/suboff_accuracy/SP1_data")
    p.add_argument("--prereg", default="docs/suboff_accuracy/SP1_prereg.json")
    p.add_argument("--results-md", default="docs/suboff_accuracy/SP1_D1_results.md")
    p.add_argument("--results-json", default="docs/suboff_accuracy/SP1_D1_results.json")
    p.add_argument("--d2-json", default="docs/suboff_accuracy/SP1_D2_results.json")
    p.add_argument("--out", default="docs/suboff_accuracy/CHD1_recompute.json")
    p.add_argument("--ledger", default=None, help="optional shared ledger (JSONL) for the job reconciliation")
    p.add_argument("--skip-tests", action="store_true", help="skip pytest + golden checksum (K8)")
    p.add_argument("--skip-regen", action="store_true", help="skip analysis regeneration (K9)")
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = repo_root / data_dir
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = repo_root / out_path

    arms: dict[str, Any] = {}
    for arm in ("B0", "A1", "B2"):
        files = sorted(data_dir.glob(f"D1_{arm}_j*.json"))
        jobs = [load_json(f) for f in files]
        arms[arm] = arm_report(jobs)

    d2: dict[str, Any] = {}
    for case in ("base", "channel", "nu10", "ramp0", "solid_flatplate", "farfield_once"):
        files = sorted(data_dir.glob(f"D2_{case}_j*.json")) or sorted(data_dir.glob(f"D2_{case}.json"))
        jobs = [load_json(f) for f in files]
        d2[case] = d2_case_report(jobs)
    base_series = d2["base"].pop("_series")
    solid_series = d2["solid_flatplate"].pop("_series")
    for case in ("channel", "nu10", "ramp0", "farfield_once"):
        d2[case].pop("_series", None)
    base_oe = d2["base"]["late_half"]["odd_even"]["odd_even_rel"]
    for case, rep in d2.items():
        oe = rep["late_half"]["odd_even"]["odd_even_rel"]
        rep["late_odd_even_rel"] = oe
        rep["late_ratio_to_base"] = oe / base_oe if base_oe > 0.0 else None
    d2["solid_flatplate_vs_base"] = {
        "max_abs_diff_ke_roi": float(np.max(np.abs(solid_series - base_series))),
        "mean_abs_diff_ke_roi": float(np.mean(np.abs(solid_series - base_series))),
        "relative_max_diff": float(
            np.max(np.abs(solid_series - base_series)) / max(np.mean(np.abs(base_series)), 1e-30)
        ),
    }

    md_path = Path(args.results_md)
    if not md_path.is_absolute():
        md_path = repo_root / md_path
    results_md = md_path.read_text(encoding="utf-8")
    section9 = parse_section9(results_md)
    ledger_path = Path(args.ledger) if args.ledger else None
    if ledger_path is not None and not ledger_path.is_absolute():
        ledger_path = repo_root / ledger_path

    prereg_path = Path(args.prereg)
    if not prereg_path.is_absolute():
        prereg_path = repo_root / prereg_path

    recompute: dict[str, Any] = {
        "schema": "chd1-recompute-v1",
        "lane": "CH-D1",
        "independent_of_sp1_modules": True,
        "gate_constants_used": GATE,
        "arms": arms,
        "d2_cases": d2,
        "section9": ledger_section(ledger_path, section9),
        "prereg": prereg_section(
            prereg_path,
            results_md,
            (repo_root / "tools" / "suboff_accuracy" / "sp1_period2.py").read_text(encoding="utf-8"),
            repo_root,
        ),
        "regeneration": {"skipped": True} if args.skip_regen else regeneration_section(repo_root),
        "branch_tests": {"skipped": True} if args.skip_tests else branch_test_section(repo_root),
    }
    out_path.write_text(json.dumps(recompute, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    summary = {
        "out": str(out_path),
        "B0_late_oe": arms["B0"]["gate"]["late_half"]["odd_even"]["odd_even_rel"],
        "A1_late_oe": arms["A1"]["gate"]["late_half"]["odd_even"]["odd_even_rel"],
        "B2_late_oe": arms["B2"]["gate"]["late_half"]["odd_even"]["odd_even_rel"],
        "B0_flagged_boundaries": len(arms["B0"]["boundary_report"]["flagged_material"]),
        "A1_flagged_boundaries": [
            r["boundary_step"] for r in arms["A1"]["boundary_report"]["flagged_material"]
        ],
        "B2_flagged_boundaries": len(arms["B2"]["boundary_report"]["flagged_material"]),
        "section9_rows": recompute["section9"]["section9_rows"],
        "ledger_rows": recompute["section9"].get("ledger_rows"),
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
