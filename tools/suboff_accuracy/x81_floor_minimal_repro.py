#!/usr/bin/env python3
"""X81 - viscosity-floor minimal reproduction in the two-viscosity wall-model path.

The production wall-model LES runner relaxes the bulk flow with the *collision*
viscosity of a resolved Reynolds number while the wall law uses the viscosity of
the physical Reynolds number.  A lower bound on the collision viscosity (the
"viscosity floor") is therefore a cap on the bulk-flow Reynolds number.  This
tool runs a small ladder over that floor with the production runner, records the
total force coefficient (control-volume observer) together with the wall-law
friction component, applies the shared stationarity triple to every value and
adjudicates the hypothesis "the floor acts purely as a bulk-flow Reynolds cap".

Sub-commands
    run    execute the ladder with the production runner (raw per-case JSON)
    build  assemble the evidence JSON + Markdown from the raw per-case JSON
    check  recompute every stored number from the raw series (independent code)

The experimental reference is never written here: it is read from the in-repo
anchor file at build time.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "suboff-floor-minimal-repro/v1"
RAW_SCHEMA = SCHEMA + "/raw-case/v1"
ONE_PLUS_K = 1.075

# Shared stationarity triple (thresholds are protocol constants, not tunables).
WARMUP_FTT_MIN = 2.0
HALF_WINDOW_DIFF_PCT_MAX = 2.0
TREND_PCT_MAX = 1.0
CI95_PCT_MAX = 1.0
MIN_BLOCKS = 8
MIN_SAMPLE_FRACTION = 0.20
# the stored series carry 10 significant digits; the control-volume identity is
# therefore checked against the largest component magnitude, not an absolute floor
CV_IDENTITY_TOLERANCE = 1.0e-8

GRID: dict[str, Any] = {
    "nx": 80,
    "ny": 32,
    "nz": 32,
    "hull_length": 20.0,
    "lattice_speed": 0.06,
    "steps": 5334,
    "warmup_steps": 2667,
    "sponge_width": 8,
    "ramp_steps": 0,
    "wall_diagnostic_interval": 500,
    "report_interval": 1000,
    "cv_margin": 10,
}

LADDER: tuple[dict[str, Any], ...] = (
    {"run_id": "x81_nu1e-3_musker", "resolved_reynolds": 1200.0, "wall_law": "musker", "wall_mode": "wall_model_slip"},
    {"run_id": "x81_nu5e-4_musker", "resolved_reynolds": 2400.0, "wall_law": "musker", "wall_mode": "wall_model_slip"},
    {"run_id": "x81_nu2.5e-4_musker", "resolved_reynolds": 4800.0, "wall_law": "musker", "wall_mode": "wall_model_slip"},
    {"run_id": "x81_nu5e-4_log", "resolved_reynolds": 2400.0, "wall_law": "log", "wall_mode": "wall_model_slip"},
    {"run_id": "x81_nu1e-3_stationary", "resolved_reynolds": 1200.0, "wall_law": "musker", "wall_mode": "stationary"},
    {"run_id": "x81_nu5e-4_stationary", "resolved_reynolds": 2400.0, "wall_law": "musker", "wall_mode": "stationary"},
)

ANCHOR_RELATIVE_PATH = "benchmarks/anchors/dtrc-suboff-1989.json"
ANCHOR_ID = "T14-P1"

# Pre-registered bands and falsification thresholds.
R_FLOOR_BAND = (1.05, 3.0)
R_FLOOR_FALSIFY = 10.0
FRIC_SPREAD_PCT_MAX = 5.0
FRIC_SHARE_MAX = 0.5
WALL_LAW_DIFF_PCT_MAX = 10.0
CONTROL_RATIO_BAND = (0.5, 2.0)
RE_IMPLIED_BAND = (0.25, 4.0)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_anchor(repo_root: Path) -> dict[str, Any]:
    """Return the bare-hull anchor (Reynolds number and C_T) from the repo."""
    data = json.loads((repo_root / ANCHOR_RELATIVE_PATH).read_text(encoding="utf-8"))
    for point in data["anchor_points"]:
        if point.get("id") == ANCHOR_ID and "AFF-1" in str(point.get("hull_configuration", "")):
            ct = float(point["C_T"])
            reynolds = float(point["Re"])
            if not (math.isfinite(ct) and ct > 0.0 and math.isfinite(reynolds) and reynolds > 0.0):
                raise ValueError("anchor values must be positive and finite")
            return {
                "source": ANCHOR_RELATIVE_PATH,
                "anchor_id": ANCHOR_ID,
                "reynolds": reynolds,
                "ct": ct,
            }
    raise ValueError("bare-hull anchor not found")


def ittc_cf(reynolds: float) -> float:
    """ITTC-1957 friction line C_F = 0.075 / (log10(Re) - 2)^2."""
    if not (math.isfinite(reynolds) and reynolds > 0.0):
        raise ValueError("Reynolds number must be positive and finite")
    denominator = math.log10(reynolds) - 2.0
    if denominator == 0.0:
        raise ValueError("ITTC-1957 line is singular at Re = 100")
    return 0.075 / (denominator * denominator)


def implied_reynolds(ct: float, one_plus_k: float = ONE_PLUS_K) -> float:
    """Invert (1+k) * C_F(Re) = C_T on the ITTC-1957 line (diagnostic only)."""
    if not (math.isfinite(ct) and ct > 0.0):
        raise ValueError("C_T must be positive and finite")
    if not (math.isfinite(one_plus_k) and one_plus_k > 0.0):
        raise ValueError("form factor must be positive and finite")
    return 10.0 ** (2.0 + math.sqrt(0.075 * one_plus_k / ct))


def t_quantile_975(dof: int) -> float:
    """Two-sided 95% Student-t critical value (Cornish-Fisher expansion).

    The four-term expansion is accurate to better than 1e-4 relative for
    dof >= 7 (the smallest value the >= 8 block rule allows); a 2e-4 relative
    guard is applied so the interval is never narrower than the exact one.
    """
    if isinstance(dof, bool) or not isinstance(dof, (int, np.integer)) or int(dof) < 1:
        raise ValueError("dof must be a positive integer")
    z = 1.959963984540054
    v = float(dof)
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    g3 = (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / 384.0
    g4 = (79.0 * z**9 + 776.0 * z**7 + 1482.0 * z**5 - 1920.0 * z**3 - 945.0 * z) / 92160.0
    value = z + g1 / v + g2 / v**2 + g3 / v**3 + g4 / v**4
    return value * (1.0 + 2.0e-4)


def period2_amplitude(values: Any) -> float:
    """Amplitude of the alternating (period-2) component of a per-step series."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        return float("nan")
    return float(2.0 * abs(np.mean(((-1.0) ** np.arange(x.size)) * x)))


def period2_amplitude_reference(values: Any) -> float:
    """Pure-Python recomputation of :func:`period2_amplitude`."""
    x = [float(v) for v in values]
    if not x:
        return float("nan")
    return 2.0 * abs(math.fsum(v if index % 2 == 0 else -v for index, v in enumerate(x)) / len(x))


def flow_through_steps(grid: dict[str, Any]) -> float:
    """One hull flow-through time in steps: L_hull / u."""
    length = float(grid["hull_length"])
    speed = float(grid["lattice_speed"])
    if length <= 0.0 or speed <= 0.0:
        raise ValueError("hull length and lattice speed must be positive")
    return length / speed


def collision_viscosity(grid: dict[str, Any], resolved_reynolds: float) -> float:
    """Collision viscosity of the runner: u * L / Re_resolved."""
    if resolved_reynolds <= 0.0:
        raise ValueError("resolved Reynolds number must be positive")
    return float(grid["lattice_speed"]) * float(grid["hull_length"]) / float(resolved_reynolds)


def _stationarity_skeleton(total_steps: int, warmup_steps: int, ftt_steps: float) -> dict[str, Any]:
    return {
        "valid": False,
        "stationary": False,
        "total_steps": int(total_steps),
        "warmup_steps": int(warmup_steps),
        "ftt_steps": float(ftt_steps),
        "warmup_ftt": None,
        "block_steps": None,
        "n_blocks": 0,
        "window_samples": 0,
        "sample_fraction": None,
        "mean": None,
        "half_window_diff_pct": None,
        "trend_pct": None,
        "trend_half_pct": None,
        "ci95_pct": None,
        "block_means": None,
        "failed": None,
        "note": "",
    }


def _finish(result: dict[str, Any], failed: str | None, note: str) -> dict[str, Any]:
    result["failed"] = failed
    result["note"] = note
    result["stationary"] = failed is None
    result["valid"] = True
    return result


def protocol_stationarity(series: Any, total_steps: int, warmup_steps: int, ftt_steps: float) -> dict[str, Any]:
    """Shared stationarity triple, fail-closed.

    ``series`` holds the post-warmup samples (steps warmup+1 .. total_steps).
    Blocks are complete flow-through times; the trailing remainder is dropped
    from *every* statistic so that the half-window, trend and interval tests
    all see the same window.  The trend test multiplies the fitted slope of the
    second half by the full window length (the stricter reading of the rule).
    """
    result = _stationarity_skeleton(total_steps, warmup_steps, ftt_steps)
    values = np.asarray(series, dtype=np.float64)
    if total_steps < 1 or warmup_steps < 0 or warmup_steps >= total_steps:
        result["note"] = "invalid step counts"
        return result
    if not (math.isfinite(ftt_steps) and ftt_steps > 0.0):
        result["note"] = "flow-through time must be positive and finite"
        return result
    if values.ndim != 1 or values.size != total_steps - warmup_steps:
        result["note"] = "series length does not match the step counts"
        return result
    if not bool(np.isfinite(values).all()):
        result["note"] = "non-finite samples"
        return result
    warmup_ftt = warmup_steps / ftt_steps
    result["warmup_ftt"] = warmup_ftt
    if warmup_ftt < WARMUP_FTT_MIN:
        result["note"] = "warmup below two flow-through times"
        return result
    block_steps = int(math.floor(ftt_steps))
    result["block_steps"] = block_steps
    n_blocks = values.size // block_steps if block_steps >= 1 else 0
    result["n_blocks"] = int(n_blocks)
    if n_blocks < MIN_BLOCKS:
        result["note"] = "fewer than eight complete flow-through blocks"
        return result
    window = values[: n_blocks * block_steps]
    fraction = window.size / float(total_steps)
    result["window_samples"] = int(window.size)
    result["sample_fraction"] = fraction
    if fraction < MIN_SAMPLE_FRACTION:
        result["note"] = "sample window below 20% of the total steps"
        return result
    mean = float(np.mean(window))
    if abs(mean) < 1e-300:
        result["note"] = "zero mean"
        return result
    half = window.size // 2
    first = window[:half]
    second = window[half : 2 * half]
    m1 = float(np.mean(first))
    m2 = float(np.mean(second))
    half_diff = abs(m1 - m2) / abs(mean) * 100.0
    x = np.arange(second.size, dtype=np.float64)
    slope = float(np.polyfit(x, second, 1)[0])
    trend = abs(slope) * window.size / abs(mean) * 100.0
    trend_half = abs(slope) * second.size / abs(mean) * 100.0
    block_means = [float(np.mean(window[i * block_steps : (i + 1) * block_steps])) for i in range(n_blocks)]
    std = float(np.std(np.asarray(block_means), ddof=1))
    ci = t_quantile_975(n_blocks - 1) * std / math.sqrt(n_blocks)
    result.update(
        {
            "mean": mean,
            "half_window_diff_pct": half_diff,
            "trend_pct": trend,
            "trend_half_pct": trend_half,
            "ci95_pct": ci / abs(mean) * 100.0,
            "block_means": block_means,
        }
    )
    if half_diff > HALF_WINDOW_DIFF_PCT_MAX:
        return _finish(result, "half_window", "half-window mean difference above 2%")
    if trend > TREND_PCT_MAX:
        return _finish(result, "trend", "monotone trend above 1% of the window")
    if result["ci95_pct"] > CI95_PCT_MAX:
        return _finish(result, "ci95", "95% interval above 1% of C_T")
    return _finish(result, None, "stationary")


def protocol_stationarity_reference(
    series: Any, total_steps: int, warmup_steps: int, ftt_steps: float
) -> dict[str, Any]:
    """Independent pure-Python recomputation of the same triple (no numpy)."""
    result = _stationarity_skeleton(total_steps, warmup_steps, ftt_steps)
    values = [float(v) for v in series]
    if total_steps < 1 or warmup_steps < 0 or warmup_steps >= total_steps:
        result["note"] = "invalid step counts"
        return result
    if not (math.isfinite(ftt_steps) and ftt_steps > 0.0):
        result["note"] = "flow-through time must be positive and finite"
        return result
    if len(values) != total_steps - warmup_steps:
        result["note"] = "series length does not match the step counts"
        return result
    if any(not math.isfinite(v) for v in values):
        result["note"] = "non-finite samples"
        return result
    warmup_ftt = warmup_steps / ftt_steps
    result["warmup_ftt"] = warmup_ftt
    if warmup_ftt < WARMUP_FTT_MIN:
        result["note"] = "warmup below two flow-through times"
        return result
    block_steps = int(math.floor(ftt_steps))
    result["block_steps"] = block_steps
    n_blocks = len(values) // block_steps if block_steps >= 1 else 0
    result["n_blocks"] = int(n_blocks)
    if n_blocks < MIN_BLOCKS:
        result["note"] = "fewer than eight complete flow-through blocks"
        return result
    window = values[: n_blocks * block_steps]
    fraction = len(window) / float(total_steps)
    result["window_samples"] = len(window)
    result["sample_fraction"] = fraction
    if fraction < MIN_SAMPLE_FRACTION:
        result["note"] = "sample window below 20% of the total steps"
        return result

    def fmean(items: list[float]) -> float:
        return math.fsum(items) / len(items)

    mean = fmean(window)
    if abs(mean) < 1e-300:
        result["note"] = "zero mean"
        return result
    half = len(window) // 2
    first = window[:half]
    second = window[half : 2 * half]
    m1 = fmean(first)
    m2 = fmean(second)
    half_diff = abs(m1 - m2) / abs(mean) * 100.0
    xs = list(range(len(second)))
    xbar = fmean([float(x) for x in xs])
    sxx = math.fsum((x - xbar) ** 2 for x in xs)
    sxy = math.fsum((x - xbar) * (y - m2) for x, y in zip(xs, second))
    slope = sxy / sxx
    trend = abs(slope) * len(window) / abs(mean) * 100.0
    trend_half = abs(slope) * len(second) / abs(mean) * 100.0
    block_means = [fmean(window[i * block_steps : (i + 1) * block_steps]) for i in range(n_blocks)]
    bmean = fmean(block_means)
    variance = math.fsum((b - bmean) ** 2 for b in block_means) / (n_blocks - 1)
    ci = t_quantile_975(n_blocks - 1) * math.sqrt(variance) / math.sqrt(n_blocks)
    result.update(
        {
            "mean": mean,
            "half_window_diff_pct": half_diff,
            "trend_pct": trend,
            "trend_half_pct": trend_half,
            "ci95_pct": ci / abs(mean) * 100.0,
            "block_means": block_means,
        }
    )
    if half_diff > HALF_WINDOW_DIFF_PCT_MAX:
        return _finish(result, "half_window", "half-window mean difference above 2%")
    if trend > TREND_PCT_MAX:
        return _finish(result, "trend", "monotone trend above 1% of the window")
    if result["ci95_pct"] > CI95_PCT_MAX:
        return _finish(result, "ci95", "95% interval above 1% of C_T")
    return _finish(result, None, "stationary")


def anchor_collision_viscosity(grid: dict[str, Any], anchor_reynolds: float) -> float:
    """Collision viscosity at which the bulk-flow Reynolds number equals the anchor value.

    This follows from the definition of the resolved Reynolds number
    (``collision_nu = u L / Re_res``) and involves no measurement.
    """
    if not (math.isfinite(anchor_reynolds) and anchor_reynolds > 0.0):
        raise ValueError("anchor Reynolds number must be positive and finite")
    return float(grid["lattice_speed"]) * float(grid["hull_length"]) / float(anchor_reynolds)


def build_config(
    spec: dict[str, Any], grid: dict[str, Any], anchor: dict[str, Any], overrides: dict[str, Any] | None = None
) -> Any:
    """Production runner configuration for one ladder point (bare hull, CPU)."""
    from tensorlbm.suboff_wallmodel_les_runner import SuboffWallModelLesConfig

    config = SuboffWallModelLesConfig(
        nx=int(grid["nx"]),
        ny=int(grid["ny"]),
        nz=int(grid["nz"]),
        hull_length=float(grid["hull_length"]),
        hull_type="BARE_HULL",
        mesh_source="suboff",
        reynolds=float(anchor["reynolds"]),
        resolved_reynolds=float(spec["resolved_reynolds"]),
        lattice_speed=float(grid["lattice_speed"]),
        wall_law=str(spec["wall_law"]),
        wall_mode=str(spec["wall_mode"]),
        ramp_steps=int(grid["ramp_steps"]),
        steps=int(grid["steps"]),
        warmup_steps=int(grid["warmup_steps"]),
        report_interval=int(grid["report_interval"]),
        wall_diagnostic_interval=int(grid["wall_diagnostic_interval"]),
        checkpoint_interval=0,
        sponge_width=int(grid["sponge_width"]),
        cv_margin=int(grid["cv_margin"]),
        ct_reference=float(anchor["ct"]),
        reference_source=str(anchor["source"]) + " " + str(anchor["anchor_id"]),
        device="cpu",
    )
    if overrides:
        import dataclasses

        known = {field.name for field in dataclasses.fields(config)}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise ValueError("unknown runner option: " + unknown[0])
        config = dataclasses.replace(config, **overrides)
    config.validate()
    return config


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """Parse ``key=value`` runner overrides (value as JSON, otherwise text)."""
    overrides: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError("override must be key=value: " + item)
        key, _, raw_value = item.partition("=")
        key = key.strip()
        if not key:
            raise ValueError("override key must not be empty")
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        overrides[key] = value
    return overrides


def _run_worker(task: tuple[dict[str, Any], dict[str, Any], int, str, str, dict[str, Any]]) -> dict[str, Any]:
    spec, grid, threads, out_dir, repo_root, overrides = task
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    sys.path.insert(0, str(Path(repo_root) / "src"))
    import torch

    torch.set_num_threads(int(threads))
    from tensorlbm.suboff_wallmodel_les_runner import run_suboff_wallmodel_les

    anchor = load_anchor(Path(repo_root))
    config = build_config(spec, grid, anchor, overrides)
    started = time.time()
    artifact = run_suboff_wallmodel_les(config)
    elapsed = time.time() - started
    series = artifact.get("ct_time_series", [])
    result = artifact["result"]
    raw = {
        "schema": RAW_SCHEMA,
        "run_id": str(spec["run_id"]),
        "overrides": dict(overrides or {}),
        "wall_law": str(spec["wall_law"]),
        "wall_mode": str(spec["wall_mode"]),
        "resolved_reynolds": float(spec["resolved_reynolds"]),
        "collision_nu": collision_viscosity(grid, float(spec["resolved_reynolds"])),
        "wall_nu": float(artifact["configuration"]["wall_nu"]),
        "tau": float(artifact["configuration"]["tau"]),
        "reference_area_lu2": float(result["reference_area"]),
        "steps": int(grid["steps"]),
        "warmup_steps": int(grid["warmup_steps"]),
        "elapsed_s": elapsed,
        "threads": int(threads),
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__)},
        "steps_completed": int(result["steps_completed"]),
        "diverged_at_step": result["diverged_at_step"],
        "finite": bool(result["finite"]),
        "maximum_positivity_limited_fraction": float(result["maximum_positivity_limited_fraction"]),
        "wall_stress_applicability": result["wall_stress_applicability"],
        "runner_stationarity": result["drag_stationarity"],
        "runner_summary": {
            "Ct_cv": float(result["Ct_cv"]),
            "Ct_fric": float(result["Ct_fric"]),
            "Ct_wall_total": float(result["Ct_wall_total"]),
            "observer_difference_pct": float(result["observer_difference_pct"]),
        },
        "series": {
            "step": [int(entry["step"]) for entry in series],
            "ct_cv": [float(entry["ct_cv"]) for entry in series],
            "ct_fric": [float(entry["ct_fric"]) for entry in series],
            "ct_wall_total": [float(entry["ct_wall_total"]) for entry in series],
            "ct_cv_import": [float(entry["ct_cv_import"]) for entry in series],
            "ct_cv_change": [float(entry["ct_cv_change"]) for entry in series],
        },
    }
    path = Path(out_dir) / (str(spec["run_id"]) + ".json")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)
    return {
        "run_id": raw["run_id"],
        "path": str(path),
        "elapsed_s": elapsed,
        "steps_completed": raw["steps_completed"],
        "diverged_at_step": raw["diverged_at_step"],
    }


PROBE_STEPS = 2000
PROBE_BLOCK = 200
PROBE_VARIANTS: tuple[dict[str, Any], ...] = (
    {"name": "baseline", "overrides": {}},
    {"name": "sponge16", "overrides": {"sponge_width": 16}},
    {"name": "kernel_bgk", "overrides": {"collision_kernel": "bgk"}},
    {"name": "kernel_cumulant", "overrides": {"collision_kernel": "cumulant"}},
    {"name": "kernel_mrt", "overrides": {"collision_kernel": "mrt"}},
    {"name": "guo_off", "overrides": {"guo_forcing": False}},
    {"name": "positivity_off", "overrides": {"positivity_limiter": False}},
    {"name": "solid_flatplate", "overrides": {"solid_handling": "flatplate_where"}},
)


def _probe_worker(task: tuple[dict[str, Any], dict[str, Any], int, str, int, str]) -> dict[str, Any]:
    """Exploratory single-knob probe of the period-2 force mode (warm-up 0)."""
    variant, grid, threads, repo_root, probe_steps, parts_dir = task
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    sys.path.insert(0, str(Path(repo_root) / "src"))
    import torch

    torch.set_num_threads(int(threads))
    from tensorlbm.suboff_wallmodel_les_runner import run_suboff_wallmodel_les

    anchor = load_anchor(Path(repo_root))
    spec = {"run_id": "x81_probe_" + str(variant["name"]), "resolved_reynolds": 2400.0, "wall_law": "musker", "wall_mode": "wall_model_slip"}
    probe_grid = dict(grid)
    probe_grid["steps"] = int(probe_steps)
    probe_grid["warmup_steps"] = 0
    probe_grid["report_interval"] = 0
    probe_grid["wall_diagnostic_interval"] = 100000
    config = build_config(spec, probe_grid, anchor, variant["overrides"])
    started = time.time()
    artifact = run_suboff_wallmodel_les(config)
    elapsed = time.time() - started
    series = artifact.get("ct_time_series", [])
    cv = [float(entry["ct_cv"]) for entry in series]
    imp = [float(entry["ct_cv_import"]) for entry in series]
    chg = [float(entry["ct_cv_change"]) for entry in series]
    blocks = [cv[i : i + PROBE_BLOCK] for i in range(0, len(cv) - PROBE_BLOCK + 1, PROBE_BLOCK)]
    record = {
        "name": str(variant["name"]),
        "overrides": dict(variant["overrides"]),
        "steps": int(probe_steps),
        "elapsed_s": elapsed,
        "threads": int(threads),
        "steps_completed": int(artifact["result"]["steps_completed"]),
        "diverged_at_step": artifact["result"]["diverged_at_step"],
        "finite": bool(artifact["result"]["finite"]),
        "tau": float(artifact["configuration"]["tau"]),
        "p2_cv_blocks": [period2_amplitude(block) for block in blocks],
        "p2_import_blocks": [period2_amplitude(imp[i : i + PROBE_BLOCK]) for i in range(0, len(imp) - PROBE_BLOCK + 1, PROBE_BLOCK)],
        "p2_change_blocks": [period2_amplitude(chg[i : i + PROBE_BLOCK]) for i in range(0, len(chg) - PROBE_BLOCK + 1, PROBE_BLOCK)],
        "mean_cv_blocks": [float(np.mean(block)) for block in blocks],
        "cv": cv,
    }
    part = Path(parts_dir) / (record["name"] + ".json")
    part.parent.mkdir(parents=True, exist_ok=True)
    tmp = part.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, part)
    return record


PROBE_CANDIDATE_RATIO = 0.05


def summarize_probe(probe: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-declared candidate rule to a probe result document."""
    variants = list(probe.get("variants", []))
    baseline = next((item for item in variants if item.get("name") == "baseline"), None)
    base_final = None
    if baseline is not None and baseline.get("p2_cv_blocks"):
        base_final = float(baseline["p2_cv_blocks"][-1])
    rows: list[dict[str, Any]] = []
    for item in variants:
        blocks = [float(v) for v in item.get("p2_cv_blocks", [])]
        means = [float(v) for v in item.get("mean_cv_blocks", [])]
        final = blocks[-1] if blocks else None
        first = blocks[0] if blocks else None
        ratio = final / base_final if (final is not None and base_final) else None
        finite = bool(item.get("finite")) and item.get("diverged_at_step") is None
        if item.get("crashed"):
            status = "crashed"
        elif item.get("diverged_at_step") is not None:
            status = "diverged at step " + str(int(item["diverged_at_step"]))
        else:
            status = "completed"
        candidate = bool(
            finite
            and ratio is not None
            and ratio < PROBE_CANDIDATE_RATIO
            and item.get("name") != "baseline"
        )
        rows.append(
            {
                "name": str(item.get("name")),
                "overrides": dict(item.get("overrides") or {}),
                "steps_completed": int(item.get("steps_completed", 0)),
                "diverged_at_step": item.get("diverged_at_step"),
                "finite": finite,
                "status": status,
                "p2_first": first,
                "p2_final": final,
                "p2_max": max(blocks) if blocks else None,
                "p2_final_over_baseline": ratio,
                "mean_first": means[0] if means else None,
                "mean_last": means[-1] if means else None,
                "elapsed_s": float(item.get("elapsed_s", 0.0)),
                "candidate": candidate,
            }
        )
    return {
        "schema": SCHEMA + "/probe-summary/v1",
        "probe_steps": int(probe.get("probe_steps", 0)),
        "probe_block": int(probe.get("probe_block", 0)),
        "resolved_reynolds": float(probe.get("resolved_reynolds", 0.0)),
        "rule": (
            "a variant is a candidate fix if it stays finite and its final 200-step period-2 "
            "amplitude is below 5% of the baseline final amplitude"
        ),
        "baseline_p2_final": base_final,
        "rows": rows,
        "candidates": [row["name"] for row in rows if row["candidate"]],
    }


def render_probe_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# X81 - period-2 force mode probe (exploratory)",
        "",
        f"Probe length {summary['probe_steps']} steps, warm-up 0, block {summary['probe_block']} steps, "
        f"resolved Reynolds number {summary['resolved_reynolds']:.0f}, musker wall law, wall-model slip mode.",
        f"Rule: {summary['rule']}.",
        "",
        "| variant | overrides | status | p2 first | p2 final | p2 max | final / baseline | mean first | mean last | candidate |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summary["rows"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["name"],
                    json.dumps(row["overrides"], sort_keys=True),
                    row["status"],
                    _fmt(row["p2_first"], ".4g"),
                    _fmt(row["p2_final"], ".4g"),
                    _fmt(row["p2_max"], ".4g"),
                    _fmt(row["p2_final_over_baseline"], ".3g"),
                    _fmt(row["mean_first"], ".4g"),
                    _fmt(row["mean_last"], ".4g"),
                    "yes" if row["candidate"] else "no",
                ]
            )
            + " |"
        )
    lines += [
        "",
        f"Candidates: {', '.join(summary['candidates']) if summary['candidates'] else 'none'}.",
        "",
        "This probe is exploratory: it was declared after the first ladder results were seen and cannot "
        "upgrade the ladder verdict.",
        "",
    ]
    return "\n".join(lines)


def summarize_case(raw: dict[str, Any], grid: dict[str, Any]) -> dict[str, Any]:
    """Window statistics of one raw case (window = complete flow-through blocks)."""
    ftt = flow_through_steps(grid)
    total_steps = int(raw["steps"])
    warmup = int(raw["warmup_steps"])
    series = raw["series"]
    steps = [int(s) for s in series["step"]]
    dense = steps == list(range(warmup + 1, total_steps + 1))
    stat = protocol_stationarity(series["ct_cv"], total_steps, warmup, ftt)
    summary: dict[str, Any] = {
        "run_id": str(raw["run_id"]),
        "ftt_steps": ftt,
        "dense_steps": dense,
        "stationarity": stat,
        "ct": stat["mean"],
        "ct_fric": None,
        "ct_wall_total": None,
        "ct_cv_import": None,
        "ct_cv_change": None,
        "cv_identity_max_abs": None,
        "cv_identity_scale": None,
        "ct_fric_stationarity": None,
        "fric_share": None,
        "re_implied": None,
        "re_implied_over_re_res": None,
        "ittc_ct_at_re_res": None,
        "ct_over_ittc_at_re_res": None,
        "period2": None,
        "period2_leakage_bound": None,
    }
    n = int(stat["window_samples"])
    if n <= 0:
        return summary
    edges = [round(n * k / 4) for k in range(5)]
    summary["period2"] = {
        key: [
            period2_amplitude(series[key][edges[index] : edges[index + 1]])
            for index in range(4)
        ]
        for key in ("ct_cv", "ct_cv_import", "ct_cv_change", "ct_fric")
    }
    # an odd block length does not cancel a period-2 component exactly: the residual
    # that leaks into one block mean is at most amplitude / block_steps
    summary["period2_leakage_bound"] = max(summary["period2"]["ct_cv"]) / int(stat["block_steps"])
    arrays = {key: np.asarray(series[key][:n], dtype=np.float64) for key in ("ct_fric", "ct_wall_total", "ct_cv_import", "ct_cv_change")}
    for key, values in arrays.items():
        summary[key] = float(np.mean(values))
    cv = np.asarray(series["ct_cv"][:n], dtype=np.float64)
    summary["cv_identity_max_abs"] = float(np.max(np.abs(cv - (arrays["ct_cv_import"] - arrays["ct_cv_change"]))))
    summary["cv_identity_scale"] = float(
        max(np.max(np.abs(cv)), np.max(np.abs(arrays["ct_cv_import"])), np.max(np.abs(arrays["ct_cv_change"])))
    )
    fric_stat = protocol_stationarity(series["ct_fric"], total_steps, warmup, ftt)
    summary["ct_fric_stationarity"] = {
        key: fric_stat[key] for key in ("stationary", "half_window_diff_pct", "trend_pct", "ci95_pct", "failed")
    }
    mean = stat["mean"]
    if mean is not None and mean > 0.0:
        summary["fric_share"] = summary["ct_fric"] / mean
        summary["re_implied"] = implied_reynolds(mean)
        summary["re_implied_over_re_res"] = summary["re_implied"] / float(raw["resolved_reynolds"])
        ittc = ONE_PLUS_K * ittc_cf(float(raw["resolved_reynolds"]))
        summary["ittc_ct_at_re_res"] = ittc
        summary["ct_over_ittc_at_re_res"] = mean / ittc
    return summary


MUSKER_RUNS = ("x81_nu1e-3_musker", "x81_nu5e-4_musker", "x81_nu2.5e-4_musker")
CONTROL_RUNS = ("x81_nu1e-3_stationary", "x81_nu5e-4_stationary")
LOG_RUN = "x81_nu5e-4_log"


def evaluate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Adjudicate the pre-registered predictions from the case summaries."""
    by_id = {str(case["run_id"]): case for case in cases}

    def usable(run_id: str) -> dict[str, Any] | None:
        case = by_id.get(run_id)
        if case is None or case.get("missing"):
            return None
        return case

    def stationary_ct(run_id: str) -> float | None:
        case = usable(run_id)
        if case is None:
            return None
        stat = case["summary"]["stationarity"]
        if not stat["stationary"] or stat["mean"] is None:
            return None
        return float(stat["mean"])

    def ratio(numerator: float | None, denominator: float | None) -> float | None:
        if numerator is None or denominator is None or denominator == 0.0:
            return None
        return numerator / denominator

    ct = {run_id: stationary_ct(run_id) for run_id in MUSKER_RUNS}
    r_floor = ratio(ct[MUSKER_RUNS[0]], ct[MUSKER_RUNS[1]])
    r_control = ratio(stationary_ct(CONTROL_RUNS[0]), stationary_ct(CONTROL_RUNS[1]))
    control_ratio = ratio(r_control, r_floor)

    fric: list[float] = []
    fric_share: list[float] = []
    re_ratio: list[float] = []
    for run_id in MUSKER_RUNS:
        case = usable(run_id)
        if case is None:
            continue
        summary = case["summary"]
        fric_stat = summary["ct_fric_stationarity"]
        if summary["ct_fric"] is not None and fric_stat is not None and fric_stat["stationary"]:
            fric.append(float(summary["ct_fric"]))
        if summary["stationarity"]["stationary"] and summary["fric_share"] is not None:
            fric_share.append(float(summary["fric_share"]))
        if summary["stationarity"]["stationary"] and summary["re_implied_over_re_res"] is not None:
            re_ratio.append(float(summary["re_implied_over_re_res"]))
    fric_spread = None
    if len(fric) == len(MUSKER_RUNS):
        mean_fric = math.fsum(fric) / len(fric)
        if mean_fric != 0.0:
            fric_spread = (max(fric) - min(fric)) / abs(mean_fric) * 100.0
    fric_share_max = max(fric_share) if len(fric_share) == len(MUSKER_RUNS) else None
    re_ratio_min = min(re_ratio) if len(re_ratio) == len(MUSKER_RUNS) else None
    re_ratio_max = max(re_ratio) if len(re_ratio) == len(MUSKER_RUNS) else None

    wall_law_diff = None
    log_case = usable(LOG_RUN)
    if log_case is not None and ct[MUSKER_RUNS[1]] is not None:
        log_ct = stationary_ct(LOG_RUN)
        wall_law_diff = ratio(abs(log_ct - ct[MUSKER_RUNS[1]]), ct[MUSKER_RUNS[1]])
        if wall_law_diff is not None:
            wall_law_diff *= 100.0

    bulk: dict[str, float] = {}
    for run_id in MUSKER_RUNS:
        case = usable(run_id)
        if case is None:
            continue
        summary = case["summary"]
        if summary["stationarity"]["stationary"] and summary["ct"] is not None and summary["ct_fric"] is not None:
            bulk[run_id] = float(summary["ct"]) - float(summary["ct_fric"])
    r_bulk = ratio(bulk.get(MUSKER_RUNS[0]), bulk.get(MUSKER_RUNS[1]))
    bulk_share = [bulk[run_id] / ct[run_id] for run_id in MUSKER_RUNS if run_id in bulk and ct[run_id]]
    bulk_share_min = min(bulk_share) if len(bulk_share) == len(MUSKER_RUNS) else None
    bulk_share_max = max(bulk_share) if len(bulk_share) == len(MUSKER_RUNS) else None

    monotone = None
    if all(ct[run_id] is not None for run_id in MUSKER_RUNS):
        monotone = bool(ct[MUSKER_RUNS[0]] > ct[MUSKER_RUNS[1]] > ct[MUSKER_RUNS[2]])

    present = [case for case in cases if not case.get("missing")]
    all_nonstationary = bool(present) and all(
        not case["summary"]["stationarity"]["stationary"] for case in present
    )

    predictions: list[dict[str, Any]] = []

    def add(key: str, text: str, observed: Any, status: str) -> None:
        predictions.append({"key": key, "prediction": text, "observed": observed, "status": status})

    if monotone is None:
        add("P1", "C_T decreases monotonically as collision_nu decreases", None, "inconclusive")
    else:
        add("P1", "C_T decreases monotonically as collision_nu decreases", monotone, "confirmed" if monotone else "falsified")

    if r_floor is None:
        add("P2", "R_floor = C_T(1e-3)/C_T(5e-4) within [1.05, 3.0], below 10", None, "inconclusive")
    elif r_floor > R_FLOOR_FALSIFY:
        add("P2", "R_floor = C_T(1e-3)/C_T(5e-4) within [1.05, 3.0], below 10", r_floor, "falsified")
    elif R_FLOOR_BAND[0] <= r_floor <= R_FLOOR_BAND[1]:
        add("P2", "R_floor = C_T(1e-3)/C_T(5e-4) within [1.05, 3.0], below 10", r_floor, "confirmed")
    else:
        add("P2", "R_floor = C_T(1e-3)/C_T(5e-4) within [1.05, 3.0], below 10", r_floor, "outside_band")

    if fric_spread is None:
        add("P3", "relative spread of ct_fric across floors <= 5%", None, "inconclusive")
    else:
        add("P3", "relative spread of ct_fric across floors <= 5%", fric_spread, "confirmed" if fric_spread <= FRIC_SPREAD_PCT_MAX else "falsified")

    if fric_share_max is None:
        add("P4", "ct_fric / C_T <= 0.5 at every floor", None, "inconclusive")
    else:
        add("P4", "ct_fric / C_T <= 0.5 at every floor", fric_share_max, "confirmed" if fric_share_max <= FRIC_SHARE_MAX else "falsified")

    if wall_law_diff is None:
        add("P5", "wall-law change (musker vs log) moves C_T by <= 10%", None, "inconclusive")
    else:
        add("P5", "wall-law change (musker vs log) moves C_T by <= 10%", wall_law_diff, "confirmed" if wall_law_diff <= WALL_LAW_DIFF_PCT_MAX else "falsified")

    if control_ratio is None:
        add("P6", "no-wall-law swing / wall-model swing within [0.5, 2.0]", None, "inconclusive")
    else:
        add("P6", "no-wall-law swing / wall-model swing within [0.5, 2.0]", control_ratio, "confirmed" if CONTROL_RATIO_BAND[0] <= control_ratio <= CONTROL_RATIO_BAND[1] else "falsified")

    if re_ratio_min is None or re_ratio_max is None:
        add("D1", "diagnostic: ITTC-implied Re / Re_res within [0.25, 4.0]", None, "inconclusive")
    else:
        inside = RE_IMPLIED_BAND[0] <= re_ratio_min and re_ratio_max <= RE_IMPLIED_BAND[1]
        add("D1", "diagnostic: ITTC-implied Re / Re_res within [0.25, 4.0]", [re_ratio_min, re_ratio_max], "consistent" if inside else "inconsistent")

    add("D2", "diagnostic: bulk part (C_T - ct_fric) ratio across the two production floors", r_bulk, "informative")

    statuses = [item["status"] for item in predictions if not item["key"].startswith("D")]
    if not present or all_nonstationary:
        overall = "inconclusive"
    elif "falsified" in statuses:
        overall = "falsified"
    elif "inconclusive" in statuses:
        overall = "inconclusive"
    elif "outside_band" in statuses:
        overall = "outside_predicted_band"
    else:
        overall = "confirmed"
    return {
        "ct_musker": ct,
        "r_floor": r_floor,
        "r_control": r_control,
        "control_ratio": control_ratio,
        "fric_spread_pct": fric_spread,
        "fric_share_max": fric_share_max,
        "r_bulk": r_bulk,
        "bulk_share_min": bulk_share_min,
        "bulk_share_max": bulk_share_max,
        "wall_law_diff_pct": wall_law_diff,
        "monotone": monotone,
        "all_nonstationary": all_nonstationary,
        "predictions": predictions,
        "overall": overall,
    }


def _round_series(values: Any, digits: int = 10) -> list[float]:
    return [float(f"{float(value):.{digits}g}") for value in values]


def _empty_summary(run_id: str, grid: dict[str, Any], note: str) -> dict[str, Any]:
    stat = _stationarity_skeleton(int(grid["steps"]), int(grid["warmup_steps"]), flow_through_steps(grid))
    stat["note"] = note
    return {
        "run_id": run_id,
        "ftt_steps": flow_through_steps(grid),
        "dense_steps": False,
        "stationarity": stat,
        "ct": None,
        "ct_fric": None,
        "ct_wall_total": None,
        "ct_cv_import": None,
        "ct_cv_change": None,
        "cv_identity_max_abs": None,
        "cv_identity_scale": None,
        "ct_fric_stationarity": None,
        "fric_share": None,
        "re_implied": None,
        "re_implied_over_re_res": None,
        "ittc_ct_at_re_res": None,
        "ct_over_ittc_at_re_res": None,
    }


def build_evidence(
    raw_dir: Path,
    repo_root: Path,
    generated_utc: str | None = None,
    grid: dict[str, Any] | None = None,
    label: str = "pre-registered ladder",
) -> dict[str, Any]:
    """Assemble the evidence document from the raw per-case JSON files."""
    anchor = load_anchor(repo_root)
    grid = dict(grid or GRID)
    cases: list[dict[str, Any]] = []
    for spec in LADDER:
        run_id = str(spec["run_id"])
        path = raw_dir / (run_id + ".json")
        if not path.exists():
            cases.append(
                {
                    "run_id": run_id,
                    "wall_law": spec["wall_law"],
                    "wall_mode": spec["wall_mode"],
                    "resolved_reynolds": float(spec["resolved_reynolds"]),
                    "collision_nu": collision_viscosity(grid, float(spec["resolved_reynolds"])),
                    "missing": True,
                    "summary": _empty_summary(run_id, grid, "case not run"),
                    "series": None,
                }
            )
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("schema") != RAW_SCHEMA:
            raise ValueError("unexpected raw schema for " + run_id)
        if int(raw["steps"]) != int(grid["steps"]) or int(raw["warmup_steps"]) != int(grid["warmup_steps"]):
            raise ValueError("raw case was produced with a different step plan: " + run_id)
        rounded = {key: _round_series(values) for key, values in raw["series"].items() if key != "step"}
        rounded["step"] = [int(s) for s in raw["series"]["step"]]
        summary = summarize_case(dict(raw, series=rounded), grid)
        cases.append(
            {
                "run_id": run_id,
                "wall_law": raw["wall_law"],
                "wall_mode": raw["wall_mode"],
                "resolved_reynolds": float(raw["resolved_reynolds"]),
                "collision_nu": float(raw["collision_nu"]),
                "wall_nu": float(raw["wall_nu"]),
                "tau": float(raw["tau"]),
                "reference_area_lu2": float(raw["reference_area_lu2"]),
                "steps": int(raw["steps"]),
                "warmup_steps": int(raw["warmup_steps"]),
                "elapsed_s": float(raw["elapsed_s"]),
                "threads": int(raw["threads"]),
                "run_versions": raw.get("versions"),
                "overrides": dict(raw.get("overrides") or {}),
                "steps_completed": int(raw["steps_completed"]),
                "diverged_at_step": raw["diverged_at_step"],
                "finite": bool(raw["finite"]),
                "maximum_positivity_limited_fraction": float(raw["maximum_positivity_limited_fraction"]),
                "wall_stress_applicability": raw["wall_stress_applicability"],
                "runner_summary": raw["runner_summary"],
                "missing": False,
                "summary": summary,
                "series": rounded,
            }
        )
    try:
        import torch

        torch_version = str(torch.__version__)
    except Exception:  # torch is optional for a pure recomputation
        torch_version = None
    nu_anchor = anchor_collision_viscosity(grid, anchor["reynolds"])
    anchor_bound = {
        "collision_nu_at_anchor_re": nu_anchor,
        "tau_minus_half_at_anchor_re": 3.0 * nu_anchor,
        "floor_over_bound": {
            str(case["run_id"]): float(case["collision_nu"]) / nu_anchor
            for case in cases
            if not case.get("missing")
        },
        "statement": (
            "the bulk-flow Reynolds number of a run equals the anchor Reynolds number only when the "
            "collision viscosity is at most this value; the ladder floors are larger by the listed factors "
            "(derived from the definition of the resolved Reynolds number, not a measurement)"
        ),
    }
    return {
        "schema": SCHEMA,
        "generated_utc": generated_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "anchor_bound": anchor_bound,
        "label": label,
        "run_overrides": dict(next((case["overrides"] for case in cases if not case.get("missing")), {})),
        "analysis_versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "torch": torch_version,
        },
        "run_versions_note": (
            "run-time library versions are recorded by the run revision that writes the 'versions' "
            "field of the raw case; earlier revisions leave run_versions null"
        ),
        "description": (
            "Viscosity-floor ladder of the production two-viscosity wall-model LES path at hull "
            "length 20 cells: total force coefficient from the control-volume observer and the "
            "wall-law friction component, each with the shared stationarity triple."
        ),
        "grid": grid,
        "protocol": {
            "warmup_ftt_min": WARMUP_FTT_MIN,
            "half_window_diff_pct_max": HALF_WINDOW_DIFF_PCT_MAX,
            "trend_pct_max": TREND_PCT_MAX,
            "ci95_pct_max": CI95_PCT_MAX,
            "min_blocks": MIN_BLOCKS,
            "min_sample_fraction": MIN_SAMPLE_FRACTION,
            "block_definition": "one hull flow-through time (L_hull / u), complete blocks only",
            "trend_window": "slope of the second half times the full sample window",
            "interval": "Student-t 95% half width of the block means (dof = blocks - 1)",
            "cv_identity_tolerance": "1e-8 of the largest component magnitude (stored series carry 10 significant digits)",
            "ct_normalization": "analytic bare-hull wetted area of the runner (0.5 rho u^2 S)",
        },
        "reference": anchor,
        "cases": cases,
        "evaluation": evaluate(cases),
    }


def summarize_case_reference(case: dict[str, Any], grid: dict[str, Any]) -> dict[str, Any]:
    """Pure-Python recomputation of the case summary from the stored series."""
    total_steps = int(case["steps"])
    warmup = int(case["warmup_steps"])
    series = case["series"]
    stat = protocol_stationarity_reference(series["ct_cv"], total_steps, warmup, flow_through_steps(grid))
    summary = _empty_summary(str(case["run_id"]), grid, stat["note"])
    summary["stationarity"] = stat
    summary["ct"] = stat["mean"]
    steps = [int(s) for s in series["step"]]
    summary["dense_steps"] = steps == list(range(warmup + 1, total_steps + 1))
    n = int(stat["window_samples"])
    if n <= 0:
        return summary

    def fmean(items: list[float]) -> float:
        return math.fsum(items) / len(items)

    for key in ("ct_fric", "ct_wall_total", "ct_cv_import", "ct_cv_change"):
        summary[key] = fmean([float(v) for v in series[key][:n]])
    summary["cv_identity_max_abs"] = max(
        abs(float(a) - (float(b) - float(c)))
        for a, b, c in zip(series["ct_cv"][:n], series["ct_cv_import"][:n], series["ct_cv_change"][:n])
    )
    summary["cv_identity_scale"] = max(
        max(abs(float(v)) for v in series[key][:n]) for key in ("ct_cv", "ct_cv_import", "ct_cv_change")
    )
    edges = [round(n * k / 4) for k in range(5)]
    summary["period2"] = {
        key: [
            period2_amplitude_reference(series[key][edges[index] : edges[index + 1]])
            for index in range(4)
        ]
        for key in ("ct_cv", "ct_cv_import", "ct_cv_change", "ct_fric")
    }
    summary["period2_leakage_bound"] = max(summary["period2"]["ct_cv"]) / int(stat["block_steps"])
    fric_stat = protocol_stationarity_reference(series["ct_fric"], total_steps, warmup, flow_through_steps(grid))
    summary["ct_fric_stationarity"] = {
        key: fric_stat[key] for key in ("stationary", "half_window_diff_pct", "trend_pct", "ci95_pct", "failed")
    }
    mean = stat["mean"]
    if mean is not None and mean > 0.0:
        summary["fric_share"] = summary["ct_fric"] / mean
        summary["re_implied"] = implied_reynolds(mean)
        summary["re_implied_over_re_res"] = summary["re_implied"] / float(case["resolved_reynolds"])
        ittc = ONE_PLUS_K * ittc_cf(float(case["resolved_reynolds"]))
        summary["ittc_ct_at_re_res"] = ittc
        summary["ct_over_ittc_at_re_res"] = mean / ittc
    return summary


def _close(a: Any, b: Any, rel: float = 1e-8, abs_tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    left = float(a)
    right = float(b)
    return abs(left - right) <= max(abs_tol, rel * max(abs(left), abs(right)))


def _compare(stored: Any, recomputed: Any, path: str, problems: list[str]) -> None:
    if isinstance(stored, dict) and isinstance(recomputed, dict):
        if set(stored) != set(recomputed):
            problems.append(path + ": key set differs")
            return
        for key in stored:
            _compare(stored[key], recomputed[key], path + "/" + str(key), problems)
    elif isinstance(stored, list) and isinstance(recomputed, list):
        if len(stored) != len(recomputed):
            problems.append(path + ": length differs")
            return
        for index, (left, right) in enumerate(zip(stored, recomputed)):
            _compare(left, right, f"{path}[{index}]", problems)
    elif isinstance(stored, bool) or isinstance(recomputed, bool):
        if bool(stored) != bool(recomputed):
            problems.append(path + ": flag differs")
    elif isinstance(stored, (int, float)) and isinstance(recomputed, (int, float)):
        if not _close(stored, recomputed):
            problems.append(path + ": value differs")
    elif stored != recomputed:
        problems.append(path + ": value differs")


def check_evidence(evidence: dict[str, Any], repo_root: Path) -> list[str]:
    """Recompute every stored number from the raw series with independent code."""
    problems: list[str] = []
    if evidence.get("schema") != SCHEMA:
        return ["unexpected schema"]
    grid = evidence["grid"]
    ftt = flow_through_steps(grid)
    try:
        anchor = load_anchor(repo_root)
    except Exception as exc:  # anchor unreadable: keep checking the rest
        problems.append("anchor unreadable (" + type(exc).__name__ + ")")
        anchor = evidence["reference"]
    for key in ("reynolds", "ct"):
        if not _close(evidence["reference"][key], anchor[key], rel=1e-12):
            problems.append("reference/" + key + " differs from the in-repo anchor")
    if int(grid["steps"]) <= int(grid["warmup_steps"]):
        problems.append("grid step plan is invalid")
    expected_bound = anchor_collision_viscosity(grid, float(evidence["reference"]["reynolds"]))
    if not _close(evidence["anchor_bound"]["collision_nu_at_anchor_re"], expected_bound, rel=1e-12):
        problems.append("anchor_bound/collision_nu_at_anchor_re differs")
    if not _close(evidence["anchor_bound"]["tau_minus_half_at_anchor_re"], 3.0 * expected_bound, rel=1e-12):
        problems.append("anchor_bound/tau_minus_half_at_anchor_re differs")
    for case in evidence["cases"]:
        if case.get("missing"):
            continue
        expected_ratio = float(case["collision_nu"]) / expected_bound
        if not _close(evidence["anchor_bound"]["floor_over_bound"][str(case["run_id"])], expected_ratio, rel=1e-9):
            problems.append("anchor_bound/floor_over_bound differs for " + str(case["run_id"]))
    if int(grid["warmup_steps"]) / ftt < WARMUP_FTT_MIN:
        problems.append("grid warm-up below two flow-through times")
    if (int(grid["steps"]) - int(grid["warmup_steps"])) // int(math.floor(ftt)) < MIN_BLOCKS:
        problems.append("grid sample window holds fewer than eight complete blocks")
    recomputed: list[dict[str, Any]] = []
    for case in evidence["cases"]:
        run_id = str(case["run_id"])
        if case.get("missing"):
            recomputed.append(case)
            continue
        if dict(case.get("overrides") or {}) != dict(evidence.get("run_overrides") or {}):
            problems.append(run_id + ": runner overrides differ from the run set")
        steps = [int(s) for s in case["series"]["step"]]
        if steps != list(range(int(case["warmup_steps"]) + 1, int(case["steps"]) + 1)):
            problems.append(run_id + ": step numbers are not dense post-warmup samples")
            recomputed.append(case)
            continue
        reference = summarize_case_reference(case, grid)
        _compare(case["summary"], reference, run_id, problems)
        if int(reference["stationarity"]["window_samples"]) > 0:
            scale = float(reference["cv_identity_scale"])
            if float(reference["cv_identity_max_abs"]) > CV_IDENTITY_TOLERANCE * max(scale, 1e-30):
                problems.append(run_id + ": control-volume identity violated")
        expected_nu = collision_viscosity(grid, float(case["resolved_reynolds"]))
        if not _close(expected_nu, case["collision_nu"], rel=1e-12):
            problems.append(run_id + ": collision viscosity inconsistent with Re_res")
        wall_nu = float(grid["lattice_speed"]) * float(grid["hull_length"]) / float(evidence["reference"]["reynolds"])
        if not _close(wall_nu, case["wall_nu"], rel=1e-9):
            problems.append(run_id + ": wall-law viscosity inconsistent with the anchor Reynolds number")
        if int(case["steps_completed"]) != int(case["steps"]) and case["diverged_at_step"] is None:
            problems.append(run_id + ": incomplete run without a divergence record")
        recomputed.append(dict(case, summary=reference))
    evaluation = evaluate(recomputed)
    stored = evidence["evaluation"]
    for key in (
        "r_floor",
        "r_control",
        "control_ratio",
        "fric_spread_pct",
        "fric_share_max",
        "r_bulk",
        "bulk_share_min",
        "bulk_share_max",
        "wall_law_diff_pct",
    ):
        if not _close(evaluation[key], stored[key]):
            problems.append("evaluation/" + key + " differs")
    for key in ("monotone", "all_nonstationary", "overall"):
        if evaluation[key] != stored[key]:
            problems.append("evaluation/" + key + " differs")
    if [item["key"] for item in evaluation["predictions"]] != [item["key"] for item in stored["predictions"]]:
        problems.append("evaluation/predictions keys differ")
    else:
        for left, right in zip(evaluation["predictions"], stored["predictions"]):
            if left["status"] != right["status"]:
                problems.append("evaluation/prediction " + left["key"] + " status differs")
    return problems


def _fmt(value: Any, spec: str = ".6g") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return format(float(value), spec)
    if isinstance(value, list):
        return "[" + ", ".join(_fmt(item, spec) for item in value) + "]"
    return str(value)


def render_markdown(evidence: dict[str, Any]) -> str:
    grid = evidence["grid"]
    ftt = flow_through_steps(grid)
    reference = evidence["reference"]
    lines = [
        "# X81 - viscosity-floor minimal reproduction",
        "",
        f"Generated {evidence['generated_utc']} from the evidence JSON of this run set; "
        "every number below is injected from that file.",
        "",
        f"- Run set: {evidence.get('label', 'pre-registered ladder')}; runner overrides: "
        f"{json.dumps(evidence.get('run_overrides') or {}, sort_keys=True)}.",
        "",
        "## Setup",
        "",
        f"- Grid {grid['nx']} x {grid['ny']} x {grid['nz']}, hull length {grid['hull_length']} cells, "
        f"lattice speed {grid['lattice_speed']}.",
        f"- Steps {grid['steps']}, warm-up {grid['warmup_steps']} "
        f"({grid['warmup_steps'] / ftt:.2f} flow-through times of {ftt:.2f} steps), "
        f"sample {grid['steps'] - grid['warmup_steps']} steps in complete flow-through blocks.",
        f"- Wall-law Reynolds number {reference['reynolds']:.6g} and reference C_T {reference['ct']:.10g} "
        f"read from `{reference['source']}` ({reference['anchor_id']}).",
        "- Stationarity triple: warm-up >= 2 flow-through times, half-window difference <= 2%, "
        "trend <= 1% of the full sample window, 95% interval of >= 8 block means <= 1%.",
        "",
        "## Ladder",
        "",
        "| run | wall law | wall mode | collision_nu | Re_res | C_T | stationary | half-window % | trend % | CI95 % | ct_fric | ct_fric/C_T | Re_implied/Re_res | observer diff % |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for case in evidence["cases"]:
        summary = case["summary"]
        stat = summary["stationarity"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(case["run_id"]),
                    str(case["wall_law"]),
                    str(case["wall_mode"]),
                    _fmt(case["collision_nu"], ".3e"),
                    _fmt(case["resolved_reynolds"], ".0f"),
                    _fmt(summary["ct"], ".6f"),
                    _fmt(stat["stationary"]),
                    _fmt(stat["half_window_diff_pct"], ".3f"),
                    _fmt(stat["trend_pct"], ".3f"),
                    _fmt(stat["ci95_pct"], ".3f"),
                    _fmt(summary["ct_fric"], ".6f"),
                    _fmt(summary["fric_share"], ".4f"),
                    _fmt(summary["re_implied_over_re_res"], ".3f"),
                    _fmt((case.get("runner_summary") or {}).get("observer_difference_pct"), ".1f"),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "A C_T in a row that is not stationary is the window mean of a non-stationary series; it is "
        "not a valid C_T and enters no ratio.",
        "",
        "## Period-2 force diagnostic (exploratory)",
        "",
        "Amplitude of the alternating step-to-step component of the control-volume series per "
        "quarter of the sample window; an odd block length leaks at most amplitude / block_steps "
        "into a block mean.",
        "",
        "| run | p2(ct_cv) by quarter | p2(import) by quarter | p2(change) by quarter | leakage bound |",
        "|---|---|---|---|---|",
    ]
    for case in evidence["cases"]:
        summary = case["summary"]
        period2 = summary.get("period2")
        if period2 is None:
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    str(case["run_id"]),
                    _fmt(period2["ct_cv"], ".4g"),
                    _fmt(period2["ct_cv_import"], ".4g"),
                    _fmt(period2["ct_cv_change"], ".4g"),
                    _fmt(summary["period2_leakage_bound"], ".3g"),
                ]
            )
            + " |"
        )
    lines += ["", "## Pre-registered predictions", "", "| key | prediction | observed | status |", "|---|---|---|---|"]
    for item in evidence["evaluation"]["predictions"]:
        lines.append(
            "| " + " | ".join([item["key"], item["prediction"], _fmt(item["observed"], ".4g"), item["status"]]) + " |"
        )
    evaluation = evidence["evaluation"]
    bound = evidence["anchor_bound"]
    lines += [
        "",
        "## Anchor bound (derived, not measured)",
        "",
        f"- Collision viscosity at which the bulk-flow Reynolds number equals the anchor value: "
        f"{bound['collision_nu_at_anchor_re']:.4e} (tau - 0.5 = {bound['tau_minus_half_at_anchor_re']:.4e}).",
        "- Ladder floors relative to that bound: "
        + ", ".join(f"{key} x{value:.0f}" for key, value in bound["floor_over_bound"].items())
        + ".",
        "",
        "## Verdict",
        "",
        f"Overall: **{evaluation['overall']}** "
        f"(R_floor = {_fmt(evaluation['r_floor'], '.4g')}, "
        f"no-wall-law swing = {_fmt(evaluation['r_control'], '.4g')}, "
        f"their ratio = {_fmt(evaluation['control_ratio'], '.4g')}, "
        f"ct_fric spread = {_fmt(evaluation['fric_spread_pct'], '.3g')} %, "
        f"bulk-part ratio = {_fmt(evaluation['r_bulk'], '.4g')}, "
        f"bulk share = {_fmt(evaluation['bulk_share_min'], '.4g')}..{_fmt(evaluation['bulk_share_max'], '.4g')}).",
        "",
        "## Scope",
        "",
        "- The hull is five cells in diameter at this scale, so the absolute C_T is not transferable "
        "to the full-scale anchor; only the component split and the floor sensitivity are claimed.",
        "- The first-cell wall distance is far outside the applicability band of the wall law at the "
        "physical Reynolds number; the friction component is reported as the runner returns it.",
        "- A C_T that fails the stationarity triple is not a valid C_T and is excluded from the ratios.",
        "## Reproduction",
        "",
        "    python3 tools/suboff_accuracy/x81_floor_minimal_repro.py run --out-dir <raw_dir> --jobs 6 --threads 2",
        "    python3 tools/suboff_accuracy/x81_floor_minimal_repro.py build --raw-dir <raw_dir> --out <evidence.json> --md <evidence.md>",
        "    python3 tools/suboff_accuracy/x81_floor_minimal_repro.py check --evidence <evidence.json>",
        "",
        "- The runner's second force observer (wall-law friction plus boundary-link force) is recorded "
        "as the observer difference; only the control-volume value is used as C_T.",
        "- ct_fric is the traction term imposed by the wall law, a model output used as a mechanism "
        "read-out; no pressure/friction split of the staircase surface force is used as an accuracy "
        "criterion.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one_p = sub.add_parser("probe-one", help="run a single probe variant in this process")
    one_p.add_argument("--variant", required=True)
    one_p.add_argument("--out", required=True)
    one_p.add_argument("--threads", type=int, default=1)
    one_p.add_argument("--steps", type=int, default=0)
    one_p.add_argument("--skip-existing", action="store_true")
    one_p.add_argument("--repo-root", default="")
    probe_p = sub.add_parser("probe", help="exploratory single-knob probe of the period-2 force mode")
    probe_p.add_argument("--out", required=True)
    probe_p.add_argument("--jobs", type=int, default=1)
    probe_p.add_argument("--threads", type=int, default=1)
    probe_p.add_argument("--variants", default="")
    probe_p.add_argument("--steps", type=int, default=0, help="smoke override of the probe length")
    probe_p.add_argument("--skip-existing", action="store_true", help="reuse variant results already on disk")
    probe_p.add_argument("--repo-root", default="")
    one_run_p = sub.add_parser("run-one", help="run a single ladder case in this process")
    one_run_p.add_argument("--case", required=True)
    one_run_p.add_argument("--out-dir", required=True)
    one_run_p.add_argument("--threads", type=int, default=1)
    one_run_p.add_argument("--steps", type=int, default=0)
    one_run_p.add_argument("--warmup", type=int, default=0)
    one_run_p.add_argument("--override", action="append", default=[])
    one_run_p.add_argument("--repo-root", default="")
    run_p = sub.add_parser("run", help="execute the ladder with the production runner")
    run_p.add_argument("--out-dir", required=True)
    run_p.add_argument("--jobs", type=int, default=1)
    run_p.add_argument("--threads", type=int, default=1)
    run_p.add_argument("--cases", default="")
    run_p.add_argument("--steps", type=int, default=0, help="smoke override of the step count")
    run_p.add_argument("--warmup", type=int, default=0, help="smoke override of the warm-up")
    run_p.add_argument("--skip-existing", action="store_true")
    run_p.add_argument("--override", action="append", default=[], help="runner option as key=value (repeatable)")
    run_p.add_argument("--repo-root", default="")
    build_p = sub.add_parser("build", help="assemble evidence JSON and Markdown")
    build_p.add_argument("--raw-dir", required=True)
    build_p.add_argument("--out", required=True)
    build_p.add_argument("--md", default="")
    build_p.add_argument("--generated-utc", default="")
    build_p.add_argument("--label", default="pre-registered ladder")
    build_p.add_argument("--steps", type=int, default=0, help="smoke override of the step count")
    build_p.add_argument("--warmup", type=int, default=0, help="smoke override of the warm-up")
    build_p.add_argument("--repo-root", default="")
    ps_p = sub.add_parser("probe-summary", help="apply the candidate rule to a probe result")
    ps_p.add_argument("--probe", required=True)
    ps_p.add_argument("--out", required=True)
    ps_p.add_argument("--md", default="")
    ps_p.add_argument("--repo-root", default="")
    check_p = sub.add_parser("check", help="recompute every stored number")
    check_p.add_argument("--evidence", required=True)
    check_p.add_argument("--repo-root", default="")
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve() if args.repo_root else default_repo_root()

    if args.command == "probe-one":
        variant = next((v for v in PROBE_VARIANTS if v["name"] == args.variant), None)
        if variant is None:
            print("REFUSED: unknown probe variant")
            return 2
        probe_steps = int(args.steps) or PROBE_STEPS
        out = Path(args.out)
        parts_dir = out.parent / (out.stem + "_parts")
        if args.skip_existing and (parts_dir / (str(variant["name"]) + ".json")).exists():
            print(json.dumps({"name": variant["name"], "skipped": True}))
            return 0
        record = _probe_worker((variant, dict(GRID), int(args.threads), str(repo_root), probe_steps, str(parts_dir)))
        print(
            json.dumps(
                {
                    "name": record["name"],
                    "diverged_at_step": record["diverged_at_step"],
                    "p2_first": record["p2_cv_blocks"][0] if record["p2_cv_blocks"] else None,
                    "p2_last": record["p2_cv_blocks"][-1] if record["p2_cv_blocks"] else None,
                }
            ),
            flush=True,
        )
        return 0

    if args.command == "probe":
        selected = [v for v in PROBE_VARIANTS if not args.variants or v["name"] in args.variants.split(",")]
        if not selected:
            print("REFUSED: no probe variant selected")
            return 2
        probe_steps = int(args.steps) or PROBE_STEPS
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        parts_dir = out.parent / (out.stem + "_parts")
        parts_dir.mkdir(parents=True, exist_ok=True)
        # every variant runs in its own process, so a native crash of one variant
        # cannot take the others down
        pending = []
        for variant in selected:
            part = parts_dir / (str(variant["name"]) + ".json")
            if args.skip_existing and part.exists():
                print(json.dumps({"name": variant["name"], "skipped": True}), flush=True)
                continue
            pending.append(variant)
        jobs = max(1, int(args.jobs))
        running: list[tuple[str, Any]] = []
        while pending or running:
            while pending and len(running) < jobs:
                variant = pending.pop(0)
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "probe-one",
                    "--variant",
                    str(variant["name"]),
                    "--out",
                    str(out),
                    "--threads",
                    str(int(args.threads)),
                    "--steps",
                    str(probe_steps),
                    "--repo-root",
                    str(repo_root),
                ]
                running.append((str(variant["name"]), subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
            for name, process in list(running):
                if process.poll() is None:
                    continue
                stdout, stderr = process.communicate()
                tail = (stdout or "").strip().splitlines()[-1:] or [""]
                print(json.dumps({"name": name, "rc": process.returncode, "last": tail[0][:200], "stderr_tail": (stderr or "")[-200:]}), flush=True)
                running.remove((name, process))
            if running:
                time.sleep(0.5)
        # assemble whatever is on disk, so a crash or a wall-clock cut keeps the finished variants
        results: list[dict[str, Any]] = []
        for variant in selected:
            part = parts_dir / (str(variant["name"]) + ".json")
            if part.exists():
                record = json.loads(part.read_text(encoding="utf-8"))
                if int(record.get("steps", 0)) != probe_steps:
                    raise ValueError("probe part was produced with a different length: " + str(variant["name"]))
                results.append(record)
            else:
                results.append(
                    {
                        "name": str(variant["name"]),
                        "overrides": dict(variant["overrides"]),
                        "steps": probe_steps,
                        "elapsed_s": 0.0,
                        "threads": int(args.threads),
                        "steps_completed": 0,
                        "diverged_at_step": None,
                        "finite": False,
                        "crashed": True,
                        "p2_cv_blocks": [],
                        "p2_import_blocks": [],
                        "p2_change_blocks": [],
                        "mean_cv_blocks": [],
                        "cv": [],
                    }
                )
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "schema": SCHEMA + "/probe/v1",
                    "probe_steps": probe_steps,
                    "probe_block": PROBE_BLOCK,
                    "resolved_reynolds": 2400.0,
                    "variants": results,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        os.replace(tmp, out)
        for record in results:
            print(
                json.dumps(
                    {
                        "name": record["name"],
                        "diverged_at_step": record["diverged_at_step"],
                        "p2_first": record["p2_cv_blocks"][0] if record["p2_cv_blocks"] else None,
                        "p2_last": record["p2_cv_blocks"][-1] if record["p2_cv_blocks"] else None,
                    }
                ),
                flush=True,
            )
        missing = [str(variant["name"]) for variant in selected if not (parts_dir / (str(variant["name"]) + ".json")).exists()]
        return 1 if missing else 0

    if args.command == "run-one":
        spec = next((item for item in LADDER if item["run_id"] == args.case), None)
        if spec is None:
            print("REFUSED: unknown ladder case")
            return 2
        grid = dict(GRID)
        if args.steps:
            grid["steps"] = int(args.steps)
        if args.warmup:
            grid["warmup_steps"] = int(args.warmup)
        if grid["warmup_steps"] >= grid["steps"]:
            print("REFUSED: warm-up must be smaller than the step count")
            return 2
        try:
            overrides = parse_overrides(list(args.override or []))
        except ValueError as exc:
            print("REFUSED: " + str(exc))
            return 2
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        print(json.dumps(_run_worker((spec, grid, int(args.threads), str(out_dir), str(repo_root), overrides))), flush=True)
        return 0

    if args.command == "run":
        grid = dict(GRID)
        if args.steps:
            grid["steps"] = int(args.steps)
        if args.warmup:
            grid["warmup_steps"] = int(args.warmup)
        if grid["warmup_steps"] >= grid["steps"]:
            print("REFUSED: warm-up must be smaller than the step count")
            return 2
        try:
            overrides = parse_overrides(list(args.override or []))
        except ValueError as exc:
            print("REFUSED: " + str(exc))
            return 2
        selected = [s for s in LADDER if not args.cases or s["run_id"] in args.cases.split(",")]
        if not selected:
            print("REFUSED: no ladder case selected")
            return 2
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # every case runs in its own process, so a native crash of one case cannot
        # take the others down; each case writes its own raw file as soon as it ends
        pending = []
        for spec in selected:
            if args.skip_existing and (out_dir / (spec["run_id"] + ".json")).exists():
                print(json.dumps({"run_id": spec["run_id"], "skipped": True}), flush=True)
                continue
            pending.append(spec)
        jobs = max(1, int(args.jobs))
        running: list[tuple[str, Any]] = []
        while pending or running:
            while pending and len(running) < jobs:
                spec = pending.pop(0)
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "run-one",
                    "--case",
                    str(spec["run_id"]),
                    "--out-dir",
                    str(out_dir),
                    "--threads",
                    str(int(args.threads)),
                    "--steps",
                    str(int(grid["steps"])),
                    "--warmup",
                    str(int(grid["warmup_steps"])),
                    "--repo-root",
                    str(repo_root),
                ]
                for item in list(args.override or []):
                    command += ["--override", item]
                running.append((str(spec["run_id"]), subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
            for name, process in list(running):
                if process.poll() is None:
                    continue
                stdout, stderr = process.communicate()
                tail = (stdout or "").strip().splitlines()[-1:] or [""]
                print(json.dumps({"run_id": name, "rc": process.returncode, "last": tail[0][:200], "stderr_tail": (stderr or "")[-200:]}), flush=True)
                running.remove((name, process))
            if running:
                time.sleep(0.5)
        failures = sum(1 for spec in selected if not (out_dir / (spec["run_id"] + ".json")).exists())
        return 1 if failures else 0

    if args.command == "build":
        grid = dict(GRID)
        if args.steps:
            grid["steps"] = int(args.steps)
        if args.warmup:
            grid["warmup_steps"] = int(args.warmup)
        evidence = build_evidence(Path(args.raw_dir), repo_root, args.generated_utc or None, grid, args.label)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(evidence, indent=1) + "\n", encoding="utf-8")
        if args.md:
            Path(args.md).write_text(render_markdown(evidence), encoding="utf-8")
        print(json.dumps({"cases": len(evidence["cases"]), "overall": evidence["evaluation"]["overall"]}))
        return 0

    if args.command == "probe-summary":
        probe = json.loads(Path(args.probe).read_text(encoding="utf-8"))
        if probe.get("schema") != SCHEMA + "/probe/v1":
            print("REFUSED: unexpected probe schema")
            return 2
        summary = summarize_probe(probe)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        if args.md:
            Path(args.md).write_text(render_probe_markdown(summary), encoding="utf-8")
        print(json.dumps({"candidates": summary["candidates"], "baseline_p2_final": summary["baseline_p2_final"]}))
        return 0

    evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    problems = check_evidence(evidence, repo_root)
    for problem in problems[:40]:
        print("PROBLEM " + problem)
    print(json.dumps({"problems": len(problems)}))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
