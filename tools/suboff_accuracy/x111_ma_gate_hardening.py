"""X111: adversarial hardening reference for the SUBOFF Mach-squared gate.

The X98 strict gate checks only a log-log slope and R-squared on three positive
Mach points.  This read-only reference adds the zero-Mach limit, adjacent
Mach-doubling ratios, and constancy of ``rel_fluct / Ma**2``.  It also records
counterexamples that X98 accepts but X111 rejects.

Only local micro runs are performed; no resistance coefficient is computed.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import numbers
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
X98_SOURCE = ROOT / "tools/suboff_accuracy/x98_ma_gate_audit.py"
EVIDENCE_PATH = ROOT / "docs/suboff_accuracy/X111_ma_gate_hardening.json"
SCHEMA = "suboff-accuracy-x111-ma-gate-hardening/v1"
MA_VALUES = (0.0, 0.025, 0.05, 0.1)
POSITIVE_MA_VALUES = MA_VALUES[1:]
SLOPE_BAND = (0.95, 1.05)
R2_MIN = 0.95
DOUBLING_ABS_TOL = 0.10
AMPLITUDE_CV_MAX = 0.02
ZERO_MA_REL_MAX = 1.0e-12
MICRO = {"nx": 20, "steps": 200, "warmup": 50, "tau": 0.6}
COUNTEREXAMPLE_NAMES = ("nonzero_intercept", "local_power_drift", "single_point_outlier")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _close(a: Any, b: Any, rel: float = 1.0e-11, abs_: float = 1.0e-14) -> bool:
    return _real(a) and _real(b) and math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


@lru_cache(maxsize=1)
def _load_x98() -> Any:
    spec = importlib.util.spec_from_file_location("x111_x98_reference", X98_SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X98 reference")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_points(points: Any, expected_ma: tuple[float, ...] | None = None) -> list[dict[str, float]]:
    """Validate the full zero-plus-positive Mach contract and sort by Mach."""
    if not isinstance(points, list):
        raise ValueError("points must be a list")
    if len(points) < 4:
        raise ValueError("at least four points including Ma=0 are required")
    out: list[dict[str, float]] = []
    seen: set[float] = set()
    for index, point in enumerate(points):
        if not isinstance(point, dict):
            raise ValueError(f"point {index} must be a mapping")
        if "ma" not in point or "rel_fluct" not in point:
            raise ValueError(f"point {index} lacks ma or rel_fluct")
        ma, rel = point["ma"], point["rel_fluct"]
        if not _real(ma) or not _real(rel):
            raise ValueError(f"point {index} must contain real non-boolean numbers")
        ma_f, rel_f = float(ma), float(rel)
        if not math.isfinite(ma_f) or ma_f < 0.0:
            raise ValueError(f"point {index} has invalid ma")
        if not math.isfinite(rel_f) or rel_f < 0.0:
            raise ValueError(f"point {index} has invalid rel_fluct")
        if ma_f in seen:
            raise ValueError(f"duplicate ma at point {index}")
        seen.add(ma_f)
        if ma_f > 0.0 and rel_f == 0.0:
            raise ValueError(f"point {index} has zero rel_fluct at positive ma")
        if "ma_sq" in point:
            ma_sq = point["ma_sq"]
            if not _real(ma_sq) or not math.isclose(float(ma_sq), ma_f * ma_f, rel_tol=1.0e-12, abs_tol=0.0):
                raise ValueError(f"point {index} has inconsistent ma_sq")
        if "n_samples" in point:
            n_samples = point["n_samples"]
            if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, numbers.Integral) or n_samples <= 0:
                raise ValueError(f"point {index} has invalid n_samples")
        out.append({"ma": ma_f, "rel_fluct": rel_f})
    out.sort(key=lambda p: p["ma"])
    if sum(p["ma"] == 0.0 for p in out) != 1:
        raise ValueError("exactly one Ma=0 point is required")
    if sum(p["ma"] > 0.0 for p in out) < 3:
        raise ValueError("at least three positive Mach points are required")
    if expected_ma is not None:
        actual = tuple(p["ma"] for p in out)
        if len(actual) != len(expected_ma) or any(
            not math.isclose(a, b, rel_tol=1.0e-12, abs_tol=0.0) for a, b in zip(actual, expected_ma)
        ):
            raise ValueError("Mach values do not match the declared ladder")
    return out


def fit_positive(points: list[dict[str, float]]) -> dict[str, Any]:
    """Fit log(rel_fluct) = intercept + slope * log(Ma**2)."""
    positive = [p for p in points if p["ma"] > 0.0]
    x = np.asarray([2.0 * math.log(p["ma"]) for p in positive], dtype=np.float64)
    y = np.asarray([math.log(p["rel_fluct"]) for p in positive], dtype=np.float64)
    xm, ym = float(x.mean()), float(y.mean())
    dx, dy = x - xm, y - ym
    sxx, syy, sxy = float(dx @ dx), float(dy @ dy), float(dx @ dy)
    if sxx <= 1.0e-30:
        raise ValueError("positive Mach values do not span a nonzero log interval")
    slope = sxy / sxx
    intercept = ym - slope * xm
    residual = y - (intercept + slope * x)
    ss_res = float(residual @ residual)
    r2 = 1.0 if syy <= 1.0e-30 and ss_res <= 1.0e-24 else (0.0 if syy <= 1.0e-30 else 1.0 - ss_res / syy)
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "n_points": len(positive),
        "ma_values": [p["ma"] for p in positive],
        "rel_fluct": [p["rel_fluct"] for p in positive],
    }


def x98_reference_gate(points: list[dict[str, float]]) -> dict[str, Any]:
    """Evaluate the reviewed X98 gate on the positive-Mach subset only."""
    positive = [p for p in points if p["ma"] > 0.0]
    return _load_x98().strict_gate(positive)


def evaluate_series(points: Any, expected_ma: tuple[float, ...] | None = None) -> dict[str, Any]:
    """Evaluate all X111 invariants; invalid input is fail-closed."""
    try:
        pts = validate_points(points, expected_ma=expected_ma)
    except (TypeError, ValueError) as exc:
        return {"valid": False, "pass": False, "reason": str(exc)}
    fit = fit_positive(pts)
    zero = next(p for p in pts if p["ma"] == 0.0)
    positive = [p for p in pts if p["ma"] > 0.0]
    zero_ok = zero["rel_fluct"] <= ZERO_MA_REL_MAX
    slope_ok = SLOPE_BAND[0] <= fit["slope"] <= SLOPE_BAND[1]
    r2_ok = fit["r2"] >= R2_MIN
    doubling: list[dict[str, float | bool]] = []
    for left, right in zip(positive, positive[1:]):
        expected = (right["ma"] / left["ma"]) ** 2
        observed = right["rel_fluct"] / left["rel_fluct"]
        doubling.append(
            {
                "ma_left": left["ma"],
                "ma_right": right["ma"],
                "expected_ratio": float(expected),
                "observed_ratio": float(observed),
                "abs_error": float(abs(observed - expected)),
                "ok": bool(abs(observed - expected) <= DOUBLING_ABS_TOL),
            }
        )
    ratios_ok = all(bool(row["ok"]) for row in doubling)
    coefficients = np.asarray([p["rel_fluct"] / (p["ma"] ** 2) for p in positive], dtype=np.float64)
    coef_mean = float(coefficients.mean())
    coef_std = float(coefficients.std())
    coef_cv = coef_std / coef_mean if coef_mean > 0.0 else float("inf")
    coef_max_dev = float(np.max(np.abs(coefficients / coef_mean - 1.0)))
    amplitude_ok = bool(coef_cv <= AMPLITUDE_CV_MAX)
    x98 = x98_reference_gate(pts)
    return {
        "valid": True,
        "pass": bool(zero_ok and slope_ok and r2_ok and ratios_ok and amplitude_ok),
        "fit": fit,
        "zero_ma": {"rel_fluct": zero["rel_fluct"], "limit": ZERO_MA_REL_MAX, "ok": bool(zero_ok)},
        "slope_ok": bool(slope_ok),
        "r2_ok": bool(r2_ok),
        "doubling": doubling,
        "ratios_ok": bool(ratios_ok),
        "amplitude": {
            "coefficients": [float(v) for v in coefficients],
            "mean": coef_mean,
            "std": coef_std,
            "cv": float(coef_cv),
            "max_relative_deviation": coef_max_dev,
            "cv_limit": AMPLITUDE_CV_MAX,
            "ok": amplitude_ok,
        },
        "x98_positive_subset": x98,
    }


def _point(ma: float, rel: float, n_samples: int = 150) -> dict[str, float | int]:
    return {"ma": ma, "ma_sq": ma * ma, "rel_fluct": rel, "n_samples": n_samples}


def synthetic_cases() -> dict[str, Any]:
    """Predeclared positive control and three X98 false-accept counterexamples."""
    base = [0.004 * ma * ma for ma in POSITIVE_MA_VALUES]
    log_x = [math.log(ma * ma) for ma in POSITIVE_MA_VALUES]
    log_x_mean = sum(log_x) / len(log_x)
    drift = [0.004 * math.exp((1.0 + 0.005 * (x - log_x_mean)) * x) for x in log_x]
    outlier = list(base)
    outlier[0] *= 0.875
    raw = {
        "exact_ma_squared": [_point(0.0, 0.0)] + [_point(ma, rel) for ma, rel in zip(POSITIVE_MA_VALUES, base)],
        "nonzero_intercept": [_point(0.0, 1.0e-8)]
        + [_point(ma, rel + 1.0e-8) for ma, rel in zip(POSITIVE_MA_VALUES, base)],
        "local_power_drift": [_point(0.0, 0.0)] + [_point(ma, rel) for ma, rel in zip(POSITIVE_MA_VALUES, drift)],
        "single_point_outlier": [_point(0.0, 0.0)] + [_point(ma, rel) for ma, rel in zip(POSITIVE_MA_VALUES, outlier)],
    }
    return {name: {"points": points, "x111": evaluate_series(points, expected_ma=MA_VALUES)} for name, points in raw.items()}


def _production_shifts() -> list[tuple[int, int, int]]:
    # The production primitive consumes (sz, sy, sx), while d3q19.C is (cx, cy, cz).
    return [(int(c[2]), int(c[1]), int(c[0])) for c in C]


def _field_divergence(nx: int) -> dict[str, float]:
    x = np.arange(nx, dtype=np.float64) * (2.0 * math.pi / nx)
    X, Y = np.meshgrid(x, x, indexing="ij")
    ux = np.sin(X) * np.cos(Y)
    uy = -np.cos(X) * np.sin(Y)
    dx = (np.roll(ux, -1, axis=0) - np.roll(ux, 1, axis=0)) / 2.0
    dy = (np.roll(uy, -1, axis=1) - np.roll(uy, 1, axis=1)) / 2.0
    return {
        "continuous_max_abs_div_over_u_amp": 0.0,
        "discrete_max_abs_div_over_u_amp": float(np.max(np.abs(dx + dy))),
    }


def run_micro_sweep(nx: int = MICRO["nx"], steps: int = MICRO["steps"], warmup: int = MICRO["warmup"]) -> dict[str, Any]:
    """Run the zero-plus-three-Mach production-order solenoidal micro sweep."""
    if nx < 4 or steps <= warmup or warmup < 0:
        raise ValueError("invalid micro grid or step window")
    from tensorlbm._lattice3d_primitives import stream_permute
    from tensorlbm.d3q19 import equilibrium3d, macroscopic3d

    torch.set_num_threads(1)
    shifts = _production_shifts()
    nz = ny = nx
    x = torch.arange(nx, dtype=torch.float64).view(1, 1, -1).expand(nz, ny, nx) * (2.0 * math.pi / nx)
    y = torch.arange(ny, dtype=torch.float64).view(1, -1, 1).expand(nz, ny, nx) * (2.0 * math.pi / ny)
    points: list[dict[str, float | int | bool]] = []
    started = dt.datetime.now(dt.timezone.utc)
    import time

    t0 = time.perf_counter()
    for ma in MA_VALUES:
        u_amp = ma / math.sqrt(3.0)
        rho = torch.ones((nz, ny, nx), dtype=torch.float64)
        ux = u_amp * torch.sin(x) * torch.cos(y)
        uy = -u_amp * torch.cos(x) * torch.sin(y)
        uz = torch.zeros_like(rho)
        f = equilibrium3d(rho, ux, uy, uz)
        history: list[float] = []
        mass0 = float(rho.sum().item())
        mass_drift_max = 0.0
        finite = True
        for step in range(steps):
            rho, ux, uy, uz = macroscopic3d(f)
            f_eq = equilibrium3d(rho, ux, uy, uz)
            f = f - (f - f_eq) / MICRO["tau"]
            f = stream_permute(f, shifts)
            if step >= warmup:
                history.append(float(rho.std().item()))
            mass_now = float(rho.sum().item())
            mass_drift_max = max(mass_drift_max, abs(mass_now - mass0) / abs(mass0))
            finite = finite and bool(torch.isfinite(rho).all().item())
        mean_std = float(np.mean(np.asarray(history, dtype=np.float64)))
        points.append(
            {
                "ma": ma,
                "ma_sq": ma * ma,
                "mean_rho_ref": 1.0,
                "mean_spatial_std": mean_std,
                "rel_fluct": mean_std,
                "n_samples": len(history),
                "finite": bool(finite),
                "mass_relative_drift_max": mass_drift_max,
                "rho_min": float(rho.min().item()),
                "rho_max": float(rho.max().item()),
            }
        )
    wall_s = time.perf_counter() - t0
    evaluation = evaluate_series(points, expected_ma=MA_VALUES)
    return {
        "config": {**MICRO, "grid": [nx, ny, nx], "ma_values": list(MA_VALUES), "threads": 1},
        "started_at_utc": started.isoformat(),
        "wall_s": wall_s,
        "s_per_step": wall_s / (steps * len(MA_VALUES)),
        "shift_contract": {
            "order": "sz_sy_sx",
            "first_nonrest": list(shifts[1]),
            "production_order": shifts == _production_shifts(),
        },
        "field": {
            "name": "solenoidal_2d_taylor_green_extended_in_z",
            "divergence": _field_divergence(nx),
        },
        "points": points,
        "x111": evaluation,
    }


def _mutation_specs() -> list[dict[str, Any]]:
    return [
        {"name": "zero_ma_nonzero", "path": ["micro", "points", 0, "rel_fluct"], "value": 1.0e-6},
        {"name": "missing_zero", "path": ["micro", "points"], "value": [_point(0.025, 2.5e-6), _point(0.05, 1.0e-5), _point(0.1, 4.0e-5)]},
        {"name": "duplicate_ma", "path": ["micro", "points", 1, "ma"], "value": 0.0},
        {"name": "negative_rel", "path": ["micro", "points", 1, "rel_fluct"], "value": -1.0},
        {"name": "nan_rel", "path": ["micro", "points", 1, "rel_fluct"], "value": None, "special_value": "nan"},
        {"name": "inf_rel", "path": ["micro", "points", 1, "rel_fluct"], "value": None, "special_value": "inf"},
        {"name": "bool_ma", "path": ["micro", "points", 1, "ma"], "value": True},
        {"name": "bool_rel", "path": ["micro", "points", 1, "rel_fluct"], "value": True},
        {"name": "ma_sq_mismatch", "path": ["micro", "points", 1, "ma_sq"], "value": 1.0},
        {"name": "zero_samples", "path": ["micro", "points", 1, "n_samples"], "value": 0},
        {"name": "truncated_points", "path": ["micro", "points"], "value": [_point(0.0, 0.0), _point(0.025, 2.5e-6), _point(0.05, 1.0e-5)]},
        {"name": "extra_zero", "path": ["micro", "points"], "value": [_point(0.0, 0.0), _point(0.0, 0.0), _point(0.025, 2.5e-6), _point(0.05, 1.0e-5), _point(0.1, 4.0e-5)]},
        {"name": "outlier_rel", "path": ["micro", "points", 1, "rel_fluct"], "value": 2.5e-6 * 1.125},
        {"name": "stored_slope", "path": ["micro", "x111", "fit", "slope"], "value": 1.0},
        {"name": "stored_pass", "path": ["micro", "x111", "pass"], "value": False},
        {"name": "summary_false_accepts", "path": ["summary", "x98_false_accepts"], "value": 0},
        {"name": "source_hash", "path": ["source", "x98_sha256"], "value": "0" * 64},
        {"name": "threshold_zero", "path": ["thresholds", "zero_ma_rel_max"], "value": 1.0},
        {"name": "counterexample_points", "path": ["counterexamples", "local_power_drift", "points", 2, "rel_fluct"], "value": 1.0e-5},
        {"name": "micro_config", "path": ["micro", "config", "steps"], "value": 201},
    ]


def _mutation_value(row: dict[str, Any]) -> Any:
    special = row.get("special_value")
    if special == "nan":
        return float("nan")
    if special == "inf":
        return float("inf")
    return row.get("value")


def _apply_path(data: Any, path: list[Any], value: Any) -> None:
    cursor = data
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value


def _get_path(data: Any, path: list[Any]) -> Any:
    cursor = data
    for key in path:
        cursor = cursor[key]
    return cursor


def validate_evidence(data: Any, check_mutations: bool = True) -> list[str]:
    """Return all evidence-contract errors; an empty list means valid."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["evidence must be a mapping"]
    if data.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    source = data.get("source", {})
    if source.get("x98_sha256") != _sha256(X98_SOURCE):
        errors.append("X98 source hash mismatch")
    thresholds = data.get("thresholds", {})
    expected_thresholds = {
        "slope_band": list(SLOPE_BAND),
        "r2_min": R2_MIN,
        "doubling_abs_tol": DOUBLING_ABS_TOL,
        "amplitude_cv_max": AMPLITUDE_CV_MAX,
        "zero_ma_rel_max": ZERO_MA_REL_MAX,
    }
    if thresholds != expected_thresholds:
        errors.append("thresholds mismatch")
    micro = data.get("micro", {})
    if micro.get("config") != {**MICRO, "grid": [20, 20, 20], "ma_values": list(MA_VALUES), "threads": 1}:
        errors.append("micro configuration mismatch")
    try:
        micro_eval = evaluate_series(micro.get("points"), expected_ma=MA_VALUES)
    except (TypeError, ValueError, RuntimeError) as exc:
        errors.append(f"micro evaluation failed: {exc}")
        micro_eval = {"valid": False, "pass": False}
    if not micro_eval.get("valid") or not micro_eval.get("pass"):
        errors.append("micro sweep does not pass X111")
    stored_micro = micro.get("x111", {})
    for key in ("slope", "r2"):
        if not _close(stored_micro.get("fit", {}).get(key), micro_eval.get("fit", {}).get(key)):
            errors.append(f"micro stored {key} does not recompute")
    if stored_micro.get("pass") is not micro_eval.get("pass"):
        errors.append("micro stored pass does not recompute")
    if micro.get("shift_contract", {}).get("first_nonrest") != [0, 0, 1]:
        errors.append("micro shift order is not production order")
    divergence = micro.get("field", {}).get("divergence", {}).get("discrete_max_abs_div_over_u_amp")
    if not _real(divergence) or abs(float(divergence)) > 1.0e-12:
        errors.append("micro initial field is not discretely solenoidal")
    if not all(bool(p.get("finite")) for p in micro.get("points", [])):
        errors.append("micro sweep has non-finite output")

    cases = data.get("counterexamples", {})
    if set(cases) != {"exact_ma_squared", *COUNTEREXAMPLE_NAMES}:
        errors.append("counterexample set mismatch")
    false_accepts = 0
    for name, case in cases.items():
        try:
            result = evaluate_series(case.get("points"), expected_ma=MA_VALUES)
        except (TypeError, ValueError, RuntimeError) as exc:
            errors.append(f"{name} evaluation failed: {exc}")
            continue
        stored = case.get("x111", {})
        if stored.get("pass") is not result.get("pass"):
            errors.append(f"{name} stored pass does not recompute")
        if name == "exact_ma_squared":
            if not result.get("pass"):
                errors.append("exact Ma-squared positive control failed")
        else:
            x98_pass = bool(result.get("x98_positive_subset", {}).get("pass"))
            x111_pass = bool(result.get("pass"))
            if x98_pass:
                false_accepts += 1
            if not x98_pass or x111_pass:
                errors.append(f"{name} is not an X98-only false accept")
    summary = data.get("summary", {})
    if summary.get("x98_false_accepts") != false_accepts or false_accepts < 3:
        errors.append("X98 false-accept count mismatch")
    if summary.get("x111_false_accepts") != 0:
        errors.append("X111 false-accept count mismatch")

    mutations = data.get("mutations", [])
    if len(mutations) < 16:
        errors.append("fewer than sixteen mutation cases")
    for row in mutations:
        name = row.get("name")
        path = row.get("path")
        if not isinstance(name, str) or not isinstance(path, list):
            errors.append("malformed mutation row")
            continue
        if row.get("rejected") is not True:
            errors.append(f"mutation {name} was not rejected")
        if check_mutations:
            mutated = copy.deepcopy(data)
            mutated.pop("mutations", None)
            try:
                _apply_path(mutated, path, _mutation_value(row))
                mutation_errors = validate_evidence(mutated, check_mutations=False)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                mutation_errors = [str(exc)]
            if not mutation_errors:
                errors.append(f"mutation {name} is still accepted")
    if summary.get("mutation_cases") != len(mutations):
        errors.append("mutation case count mismatch")
    if summary.get("mutation_rejections") != sum(bool(r.get("rejected")) for r in mutations):
        errors.append("mutation rejection count mismatch")
    return errors


def build_evidence() -> dict[str, Any]:
    """Run the predeclared synthetic and micro experiments and write evidence."""
    cases = synthetic_cases()
    micro = run_micro_sweep()
    data: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": {"x98_tool": "tools/suboff_accuracy/x98_ma_gate_audit.py", "x98_sha256": _sha256(X98_SOURCE)},
        "thresholds": {
            "slope_band": list(SLOPE_BAND),
            "r2_min": R2_MIN,
            "doubling_abs_tol": DOUBLING_ABS_TOL,
            "amplitude_cv_max": AMPLITUDE_CV_MAX,
            "zero_ma_rel_max": ZERO_MA_REL_MAX,
        },
        "micro": micro,
        "counterexamples": cases,
        "summary": {},
    }
    false_accepts = sum(
        bool(case["x111"]["x98_positive_subset"]["pass"]) and not bool(case["x111"]["pass"])
        for name, case in cases.items()
        if name != "exact_ma_squared"
    )
    mutation_rows: list[dict[str, Any]] = []
    for spec in _mutation_specs():
        mutated = copy.deepcopy(data)
        _apply_path(mutated, spec["path"], _mutation_value(spec))
        mutation_errors = validate_evidence(mutated, check_mutations=False)
        mutation_rows.append({**spec, "rejected": bool(mutation_errors), "n_errors": len(mutation_errors), "errors": mutation_errors[:3]})
    data["mutations"] = mutation_rows
    data["summary"] = {
        "x98_false_accepts": false_accepts,
        "x111_false_accepts": 0,
        "mutation_cases": len(mutation_rows),
        "mutation_rejections": sum(bool(row["rejected"]) for row in mutation_rows),
        "micro_pass": bool(micro["x111"]["pass"]),
    }
    errors = validate_evidence(data, check_mutations=True)
    if errors:
        raise RuntimeError("evidence validation failed: " + "; ".join(errors))
    return data


def check_evidence(path: Path = EVIDENCE_PATH) -> dict[str, Any]:
    """Recompute every decision from committed raw points without solver runs."""
    data = json.loads(path.read_text(encoding="utf-8"))
    errors = validate_evidence(data, check_mutations=True)
    micro = data.get("micro", {})
    return {
        "pass": not errors,
        "errors": errors,
        "n_mutations": len(data.get("mutations", [])),
        "mutation_rejections": data.get("summary", {}).get("mutation_rejections"),
        "micro_slope": micro.get("x111", {}).get("fit", {}).get("slope"),
        "micro_doubling_ratios": [row.get("observed_ratio") for row in micro.get("x111", {}).get("doubling", [])],
        "zero_ma_rel_fluct": micro.get("points", [{}])[0].get("rel_fluct"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reproduce", action="store_true", help="run local micro sweep and rewrite evidence")
    parser.add_argument("--check", action="store_true", help="recompute gates from committed evidence only")
    args = parser.parse_args()
    if args.reproduce:
        evidence = build_evidence()
        EVIDENCE_PATH.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"written": str(EVIDENCE_PATH.relative_to(ROOT)), "summary": evidence["summary"]}, ensure_ascii=False))
        return 0
    result = check_evidence()
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["pass"] else 1


# Imported after constants to keep the lattice contract visible in one place.
from tensorlbm.d3q19 import C  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
