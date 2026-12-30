#!/usr/bin/env python3
"""X168: independent audit of the X128 stair-step geometry experiment.

The audit reruns six small production cases, retains every force sample, and
recomputes the X128-style single-sample coefficient, a dense-tail coefficient,
and the frozen stationarity contract from raw data.  It also measures how the
power-law exponent depends on the relative-difference denominator.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast  # noqa: E402

SCHEMA = "suboff-x168-stairstep-audit/v1"
LANE = "X168"
TARGET = "X128/H5 stair-step geometry error estimation"
CASES = tuple((float(L), float(eps)) for L in (20, 30, 40) for eps in (1e-6, 0.5))
STEPS = 500
WARMUP = 200
RE = 1000.0
U_IN = 0.06
RHO0 = 1.0
LOG_EVERY = 1
TAIL_STEPS = 50
MIN_BLOCKS = 8
REL_TOL = 1e-12
X128_REPORTED = {
    "L20_eps1e-06": 18.993708,
    "L20_eps0.5": 0.693105,
    "L30_eps1e-06": 41.410301,
    "L30_eps0.5": 0.448583,
    "L40_eps1e-06": 57.683338,
    "L40_eps0.5": 0.358120,
}
MUTATIONS = (
    "missing_force_history",
    "nonfinite_force",
    "wrong_L",
    "wrong_eps",
    "wrong_u_in",
    "wrong_re",
    "wrong_warmup",
    "wrong_steps",
    "ct_summary_mismatch",
    "stationary_true_injection",
    "ftt_domain_length_shrink",
    "ci95_blocks_inflated",
    "prereg_target_drift",
    "source_commit_missing",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _strict_load(path: Path) -> dict[str, Any]:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate key: {key}")
            out[key] = value
        return out

    def no_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    with path.open(encoding="utf-8") as handle:
        value = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=no_constant)
    if not isinstance(value, dict):
        raise ValueError("top-level JSON value must be an object")
    return value


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _ct_from_fx(fx: float, L: float, r_over_l: float, u_in: float = U_IN, rho0: float = RHO0) -> float:
    """Independent canonical total-force coefficient used by the audit."""
    return abs(float(fx)) / (0.5 * rho0 * u_in * u_in * math.pi * 2.0 * r_over_l * L * L)


def _linear_trend_percent(steps: np.ndarray, values: np.ndarray) -> float:
    slope = float(np.polyfit(steps, values, 1)[0])
    mean = float(np.mean(values))
    return abs(slope * len(values)) / abs(mean) * 100.0 if mean != 0.0 else math.inf


def _period2(history: list[list[float]]) -> dict[str, Any]:
    fx = np.asarray([row[1] for row in history[-TAIL_STEPS:]], dtype=np.float64)
    odd = fx[0::2]
    even = fx[1::2]
    odd_mean = float(np.mean(odd))
    even_mean = float(np.mean(even))
    amplitude = abs(odd_mean - even_mean) / 2.0
    mean = float(np.mean(fx))
    signs = np.sign(fx)
    return {
        "odd_mean": odd_mean,
        "even_mean": even_mean,
        "alternating_amplitude": amplitude,
        "tail_mean": mean,
        "relative_amplitude_pct": amplitude / abs(mean) * 100.0 if mean != 0.0 else math.inf,
        "sign_flip_fraction": float(np.mean(signs[1:] != signs[:-1])),
        "lag1_correlation": float(np.corrcoef(fx[:-1], fx[1:])[0, 1]),
    }


def _stationarity(history: list[list[float]], cfg: dict[str, Any], grid: list[int]) -> dict[str, Any]:
    fx = np.asarray([row[1] for row in history], dtype=np.float64)
    tail = fx[-TAIL_STEPS:]
    half = len(tail) // 2
    mean_all = float(np.mean(tail))
    half_diff = abs(float(np.mean(tail[:half])) - float(np.mean(tail[half:]))) / abs(mean_all) * 100.0
    trend = _linear_trend_percent(np.arange(1, len(tail) + 1, dtype=np.float64), tail)
    ftt_steps = float(grid[2]) / float(cfg["u_in"])
    warmup_ftt = float(cfg["warmup"]) / ftt_steps
    total_steps = int(cfg["warmup"]) + int(cfg["steps"])
    total_ftt = float(total_steps) / ftt_steps
    sample_fraction = TAIL_STEPS / float(total_steps)
    complete_blocks = int(math.floor(TAIL_STEPS / ftt_steps))
    checks = {
        "warmup_at_least_2_ftt": warmup_ftt >= 2.0,
        "sample_window_at_least_20pct": sample_fraction >= 0.20,
        "half_mean_difference_at_most_2pct": half_diff <= 2.0,
        "trend_at_most_1pct": trend <= 1.0,
        "ci95_at_most_1pct_with_8_blocks": complete_blocks >= MIN_BLOCKS,
    }
    return {
        "domain_Lf": float(grid[2]),
        "ftt_steps": ftt_steps,
        "warmup_flow_through": warmup_ftt,
        "total_flow_through": total_ftt,
        "sample_steps": TAIL_STEPS,
        "sample_fraction": sample_fraction,
        "half_mean_difference_pct": half_diff,
        "trend_pct": trend,
        "complete_ftt_blocks": complete_blocks,
        "ci95_pct": None,
        "checks": checks,
        "stationary": all(checks.values()),
        "total_steps": total_steps,
        "minimum_total_steps_10_ftt": int(math.ceil(10.0 * ftt_steps)),
        "additional_steps_to_10_ftt": max(0, int(math.ceil(10.0 * ftt_steps - total_steps))),
    }


def _fit_power_law(Ls: list[float], diffs: list[float]) -> dict[str, Any]:
    x = np.log(np.asarray(Ls, dtype=np.float64))
    y = np.log(np.asarray(diffs, dtype=np.float64))
    slope, intercept = np.polyfit(x, y, 1)
    p = -float(slope)
    predicted = intercept + slope * x
    ss_res = float(np.sum((y - predicted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    L_for_2pct = math.exp(float(intercept) / p) / (0.02 ** (1.0 / p)) if p > 0.0 else None
    return {"p": p, "a": float(intercept), "R2": r2, "L_for_2pct": L_for_2pct}


def _leave_one_out(Ls: list[float], diffs: list[float]) -> list[float]:
    return [_fit_power_law(Ls[:i] + Ls[i + 1 :], diffs[:i] + diffs[i + 1 :])["p"] for i in range(len(Ls))]


def _run_one(L: float, eps: float) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    key = f"L{int(L)}_eps{eps:g}"
    with tempfile.TemporaryDirectory(prefix="x168_") as tmp:
        fx_path = Path(tmp) / "force.txt"
        cfg = SuboffFastConfig(
            L=L,
            steps=STEPS,
            re=RE,
            u_in=U_IN,
            eps=eps,
            rho0=RHO0,
            warm=WARMUP,
            log_every=LOG_EVERY,
            P=1,
            threads=1,
            pin="none",
            stream="slice",
            init="uniform",
            fx_file=str(fx_path),
            tag=key,
        )
        result = run_suboff_fast(cfg)
        _require("error" not in result, f"solver error for {key}: {result.get('error')}")
        _require(bool(result.get("finite")), f"non-finite solver state for {key}")
        lines = [line.strip() for line in fx_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        _require(lines and lines[0] == "# step fx fy fz", f"bad force header for {key}")
        rows = [line.split() for line in lines[1:]]
        _require(all(len(row) == 4 for row in rows), f"bad force row width for {key}")
        history = [[int(row[0]), float(row[1]), float(row[2]), float(row[3])] for row in rows]
    _require(len(history) == STEPS, f"expected {STEPS} force rows for {key}, got {len(history)}")
    _require([row[0] for row in history] == list(range(1, STEPS + 1)), f"non-sequential force steps for {key}")
    _require(all(_is_number(v) for row in history for v in row[1:]), f"non-finite force sample for {key}")
    r_over_l = float(result["r_over_l"])
    fx_final = history[-1][1]
    fx_tail_mean = float(np.mean([row[1] for row in history[-TAIL_STEPS:]]))
    # X128 negates soft-geometry force and then takes abs; reproduce that path exactly.
    x128_fx = fx_final if eps < 0.1 else -fx_final
    x128_ct = _ct_from_fx(x128_fx, L, r_over_l)
    dense_ct = _ct_from_fx(fx_tail_mean, L, r_over_l)
    config = {
        "L": L,
        "eps": eps,
        "steps": STEPS,
        "warmup": WARMUP,
        "re": RE,
        "u_in": U_IN,
        "rho0": RHO0,
        "log_every": LOG_EVERY,
        "P": 1,
        "threads": 1,
        "stream": "slice",
        "init": "uniform",
    }
    stationarity = _stationarity(history, config, result["grid"])
    return {
        "config": config,
        "grid": result["grid"],
        "r_over_l": r_over_l,
        "force_history": history,
        "solver_summary": {
            "finite": result["finite"],
            "fx_last": result["fx_last"],
            "fx_mean_tail": result["fx_mean_tail"],
            "ms_per_step": result["ms_per_step"],
            "wall_s": result["wall_s"],
        },
        "x128_style": {
            "fx_used": x128_fx,
            "C_T": x128_ct,
            "tail_samples_used_by_x128": 1,
        },
        "dense_tail": {
            "fx_mean": fx_tail_mean,
            "C_T": dense_ct,
            "tail_samples": TAIL_STEPS,
            "relative_change_from_x128": abs(dense_ct - x128_ct) / abs(x128_ct),
        },
        "force_sign": {
            "final": math.copysign(1.0, fx_final),
            "tail_mean": math.copysign(1.0, fx_tail_mean),
            "negative_samples": sum(row[1] < 0.0 for row in history),
            "positive_samples": sum(row[1] > 0.0 for row in history),
        },
        "period2": _period2(history),
        "stationarity": stationarity,
    }


def _reproduce_x128_defaults() -> dict[str, Any]:
    """Run the unchanged X128 helper at its actual default 70/20 settings."""
    import x128_stairstep_geometry as x128

    out: dict[str, Any] = {}
    for L in (20.0, 30.0, 40.0):
        key = f"L{int(L)}_eps0.5"
        print(f"[X168] reproduce X128 default {key}", flush=True)
        result = x128.run_case(L=L, eps=0.5, steps=70, warmup=20, re=RE, u_in=U_IN, rho0=RHO0, tag=key)
        _require("error" not in result, f"X128 default reproduction failed for {key}: {result.get('error')}")
        out[key] = {
            "config": {"L": L, "eps": 0.5, "steps": 70, "warmup": 20, "re": RE, "u_in": U_IN, "rho0": RHO0},
            "C_T": result["C_T"],
            "fx_mean_tail": result["fx_mean_tail"],
            "wall_s": result["wall_s"],
            "prior_x128_reported": X128_REPORTED[key],
            "relative_difference": abs(result["C_T"] - X128_REPORTED[key]) / abs(X128_REPORTED[key]),
        }
    return out


def _analyse(cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    Ls = sorted(float(cases[f"L{int(L)}_eps{eps:g}"]["config"]["L"]) for L, eps in CASES[::2])
    hard = [cases[f"L{int(L)}_eps1e-06"]["x128_style"]["C_T"] for L in Ls]
    soft = [cases[f"L{int(L)}_eps0.5"]["x128_style"]["C_T"] for L in Ls]
    definitions = {
        "hard_denominator": [abs(h - s) / abs(h) for h, s in zip(hard, soft)],
        "soft_denominator": [abs(h - s) / abs(s) for h, s in zip(hard, soft)],
        "symmetric_denominator": [abs(h - s) / (0.5 * (abs(h) + abs(s))) for h, s in zip(hard, soft)],
    }
    fits = {name: _fit_power_law(Ls, values) for name, values in definitions.items()}
    loo = {name: _leave_one_out(Ls, values) for name, values in definitions.items()}
    p_values = [fit["p"] for fit in fits.values()]
    return {
        "L": Ls,
        "C_T_hard_x128_style": hard,
        "C_T_soft_x128_style": soft,
        "relative_differences": definitions,
        "fits": fits,
        "leave_one_out_p": loo,
        "p_range": max(p_values) - min(p_values),
        "p_signs": [1 if p > 0.0 else (-1 if p < 0.0 else 0) for p in p_values],
        "all_stationary": all(case["stationarity"]["stationary"] for case in cases.values()),
        "n_stationary": sum(case["stationarity"]["stationary"] for case in cases.values()),
        "n_not_stationary": sum(not case["stationarity"]["stationary"] for case in cases.values()),
        "max_dense_tail_relative_change": max(case["dense_tail"]["relative_change_from_x128"] for case in cases.values()),
        "max_period2_relative_amplitude_pct": max(case["period2"]["relative_amplitude_pct"] for case in cases.values()),
        "n_period2_relative_amplitude_gt_100pct": sum(case["period2"]["relative_amplitude_pct"] > 100.0 for case in cases.values()),
    }


def build_evidence() -> dict[str, Any]:
    cases: dict[str, dict[str, Any]] = {}
    for L, eps in CASES:
        key = f"L{int(L)}_eps{eps:g}"
        print(f"[X168] run {key}", flush=True)
        cases[key] = _run_one(L, eps)
        print(
            f"[X168] {key}: C_T_x128={cases[key]['x128_style']['C_T']:.10g} "
            f"C_T_dense={cases[key]['dense_tail']['C_T']:.10g} "
            f"stationary={cases[key]['stationarity']['stationary']}",
            flush=True,
        )
    evidence = {
        "schema": SCHEMA,
        "lane": LANE,
        "target": TARGET,
        "prereg_sha256": _sha256(ROOT / "docs/suboff_accuracy/X168_prereg.json"),
        "source_commit": _git_commit(),
        "solver_source_sha256": _sha256(SRC / "tensorlbm/suboff_fast_cpu.py"),
        "prior_x128_reported": X128_REPORTED,
        "cases": cases,
        "analysis": _analyse(cases),
        "resources": {"solver_steps": (WARMUP + STEPS) * len(CASES), "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0},
    }
    evidence["x128_default_reproduction"] = _reproduce_x128_defaults()
    evidence["resources"]["solver_steps"] += 3 * (20 + 70)
    return evidence


def _close(actual: object, expected: float, tol: float = REL_TOL) -> bool:
    if not _is_number(actual) or not _is_number(expected):
        return False
    return math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)


def _validate_case(key: str, case: dict[str, Any]) -> None:
    _require(isinstance(case, dict), f"{key}: case must be an object")
    cfg = case.get("config")
    _require(isinstance(cfg, dict), f"{key}: missing config")
    L, eps_text = key.split("_eps")
    eps = float(eps_text)
    expected_cfg = {
        "L": float(L[1:]), "eps": float(eps), "steps": STEPS, "warmup": WARMUP,
        "re": RE, "u_in": U_IN, "rho0": RHO0, "log_every": LOG_EVERY,
        "P": 1, "threads": 1, "stream": "slice", "init": "uniform",
    }
    _require(set(cfg) == set(expected_cfg), f"{key}: config keys differ")
    for name, expected in expected_cfg.items():
        value = cfg[name]
        _require(type(value) is type(expected), f"{key}: config type mismatch for {name}")
        _require(value == expected, f"{key}: config value mismatch for {name}")
    grid = case.get("grid")
    _require(isinstance(grid, list) and len(grid) == 3 and all(type(v) is int for v in grid), f"{key}: invalid grid")
    _require(grid[2] == int(round(6.0 * expected_cfg["L"])), f"{key}: streamwise grid length mismatch")
    r_over_l = case.get("r_over_l")
    _require(_is_number(r_over_l) and r_over_l > 0.0, f"{key}: invalid r_over_l")
    history = case.get("force_history")
    _require(isinstance(history, list) and len(history) == STEPS, f"{key}: force history length")
    for index, row in enumerate(history, start=1):
        _require(isinstance(row, list) and len(row) == 4, f"{key}: bad force row {index}")
        _require(type(row[0]) is int and row[0] == index, f"{key}: force step mismatch {index}")
        _require(all(_is_number(v) for v in row[1:]), f"{key}: non-finite force row {index}")
    fx_final = history[-1][1]
    fx_tail_mean = float(np.mean([row[1] for row in history[-TAIL_STEPS:]]))
    x128_fx = fx_final if eps < 0.1 else -fx_final
    expected_x128_ct = _ct_from_fx(x128_fx, expected_cfg["L"], r_over_l)
    expected_dense_ct = _ct_from_fx(fx_tail_mean, expected_cfg["L"], r_over_l)
    x128 = case.get("x128_style")
    dense = case.get("dense_tail")
    _require(isinstance(x128, dict) and isinstance(dense, dict), f"{key}: missing coefficient summaries")
    _require(_close(x128.get("C_T"), expected_x128_ct), f"{key}: X128 C_T mismatch")
    _require(_close(dense.get("C_T"), expected_dense_ct), f"{key}: dense C_T mismatch")
    _require(_close(dense.get("relative_change_from_x128"), abs(expected_dense_ct - expected_x128_ct) / abs(expected_x128_ct)), f"{key}: dense delta mismatch")
    expected_stationarity = _stationarity(history, expected_cfg, grid)
    stationarity = case.get("stationarity")
    _require(isinstance(stationarity, dict), f"{key}: missing stationarity")
    for name, expected in expected_stationarity.items():
        if name == "checks":
            _require(stationarity.get(name) == expected, f"{key}: stationarity checks mismatch")
        elif isinstance(expected, float):
            _require(_is_number(stationarity.get(name)) and _close(stationarity.get(name), expected), f"{key}: stationarity {name} mismatch")
        else:
            _require(stationarity.get(name) == expected, f"{key}: stationarity {name} mismatch")
    _require(stationarity["stationary"] is False, f"{key}: expected not stationary")
    _require(stationarity["complete_ftt_blocks"] == 0, f"{key}: expected zero complete FTT blocks")
    expected_period2 = _period2(history)
    period2 = case.get("period2")
    _require(isinstance(period2, dict), f"{key}: missing period-2 metrics")
    for name, expected in expected_period2.items():
        _require(_close(period2.get(name), expected), f"{key}: period-2 {name} mismatch")


def validate_evidence(evidence: dict[str, Any]) -> dict[str, int]:
    _require(evidence.get("schema") == SCHEMA, "schema mismatch")
    _require(evidence.get("lane") == LANE, "lane mismatch")
    _require(evidence.get("target") == TARGET, "target mismatch")
    _require(evidence.get("prereg_sha256") == _sha256(ROOT / "docs/suboff_accuracy/X168_prereg.json"), "prereg hash mismatch")
    source_commit = evidence.get("source_commit")
    _require(isinstance(source_commit, str) and len(source_commit) == 40 and all(c in "0123456789abcdef" for c in source_commit), "invalid source commit")
    _require(evidence.get("solver_source_sha256") == _sha256(SRC / "tensorlbm/suboff_fast_cpu.py"), "solver source hash mismatch")
    _require(evidence.get("prior_x128_reported") == X128_REPORTED, "prior X128 reference table mismatch")
    cases = evidence.get("cases")
    _require(isinstance(cases, dict) and set(cases) == {f"L{int(L)}_eps{eps:g}" for L, eps in CASES}, "case set mismatch")
    for key, case in cases.items():
        _validate_case(key, case)
    analysis = evidence.get("analysis")
    _require(isinstance(analysis, dict), "missing analysis")
    expected_analysis = _analyse(cases)
    _require(analysis.get("n_stationary") == 0 and analysis.get("n_not_stationary") == 6, "stationarity counts mismatch")
    _require(analysis.get("all_stationary") is False, "all_stationary mismatch")
    _require(_close(analysis.get("p_range"), expected_analysis["p_range"]), "p range mismatch")
    _require(analysis.get("p_signs") == expected_analysis["p_signs"], "p signs mismatch")
    _require(_close(analysis.get("max_period2_relative_amplitude_pct"), expected_analysis["max_period2_relative_amplitude_pct"]), "period-2 amplitude mismatch")
    _require(analysis.get("n_period2_relative_amplitude_gt_100pct") == expected_analysis["n_period2_relative_amplitude_gt_100pct"], "period-2 count mismatch")
    for name, fit in expected_analysis["fits"].items():
        _require(_close(analysis["fits"][name]["p"], fit["p"]), f"fit p mismatch: {name}")
        _require(_close(analysis["fits"][name]["R2"], fit["R2"]), f"fit R2 mismatch: {name}")
    defaults = evidence.get("x128_default_reproduction")
    _require(isinstance(defaults, dict) and set(defaults) == {f"L{L}_eps0.5" for L in (20, 30, 40)}, "default reproduction set mismatch")
    for key, row in defaults.items():
        _require(isinstance(row, dict), f"{key}: invalid default reproduction")
        _require(row.get("config") == {"L": float(key[1:key.index("_")]), "eps": 0.5, "steps": 70, "warmup": 20, "re": RE, "u_in": U_IN, "rho0": RHO0}, f"{key}: default config mismatch")
        _require(_is_number(row.get("C_T")) and row["C_T"] > 0.0, f"{key}: invalid default C_T")
        _require(_close(row.get("relative_difference"), abs(row["C_T"] - X128_REPORTED[key]) / abs(X128_REPORTED[key])), f"{key}: default relative difference mismatch")
    resources = evidence.get("resources")
    _require(isinstance(resources, dict) and resources.get("remote_jobs") == 0 and resources.get("gpu_jobs") == 0, "resource accounting mismatch")
    _require(resources.get("solver_steps") == (WARMUP + STEPS) * len(CASES) + 3 * (20 + 70), "solver-step accounting mismatch")
    return {"cases": len(cases), "force_rows": sum(len(case["force_history"]) for case in cases.values()), "not_stationary": 6}


def x128_summary_accepts(evidence: dict[str, Any]) -> bool:
    """Reproduce X128's actual inclusion rule: nonzero force and positive C_T.

    X128 has no evidence validator; this is the effective acceptance path in its
    run_case/main summary flow.  It intentionally ignores provenance, raw force
    history, physical configuration, and stationarity.
    """
    try:
        cases = evidence["cases"]
        return bool(cases) and all(
            "error" not in case
            and _is_number(case.get("fx_mean_tail"))
            and abs(float(case["fx_mean_tail"])) > 1e-12
            and _is_number(case.get("C_T"))
            and float(case["C_T"]) > 0.0
            for case in cases.values()
        )
    except (KeyError, TypeError, ValueError):
        return False


def _legacy_case_view(evidence: dict[str, Any]) -> dict[str, Any]:
    """Adapt the rich audit record to the summary fields X128 actually checks."""
    return {
        "cases": {
            key: {
                "fx_mean_tail": case["solver_summary"]["fx_mean_tail"],
                "C_T": case["x128_style"]["C_T"],
            }
            for key, case in evidence["cases"].items()
        }
    }


def mutate_evidence(evidence: dict[str, Any], mutation: str) -> dict[str, Any]:
    value = json.loads(json.dumps(evidence))
    first = value["cases"]["L20_eps1e-06"]
    if mutation == "missing_force_history":
        first.pop("force_history")
    elif mutation == "nonfinite_force":
        first["force_history"][0][1] = float("nan")
    elif mutation == "wrong_L":
        first["config"]["L"] = 21.0
    elif mutation == "wrong_eps":
        first["config"]["eps"] = 0.6
    elif mutation == "wrong_u_in":
        first["config"]["u_in"] = 0.07
    elif mutation == "wrong_re":
        first["config"]["re"] = 1001.0
    elif mutation == "wrong_warmup":
        first["config"]["warmup"] = 201
    elif mutation == "wrong_steps":
        first["config"]["steps"] = 501
    elif mutation == "ct_summary_mismatch":
        first["x128_style"]["C_T"] *= 2.0
    elif mutation == "stationary_true_injection":
        first["stationarity"]["stationary"] = True
    elif mutation == "ftt_domain_length_shrink":
        first["stationarity"]["domain_Lf"] /= 2.0
    elif mutation == "ci95_blocks_inflated":
        first["stationarity"]["complete_ftt_blocks"] = 8
    elif mutation == "prereg_target_drift":
        value["target"] = "unrelated-target"
    elif mutation == "source_commit_missing":
        value.pop("source_commit")
    else:
        raise ValueError(f"unknown mutation: {mutation}")
    return value


def mutation_audit(evidence: dict[str, Any]) -> dict[str, Any]:
    legacy_view = _legacy_case_view(evidence)
    rows = []
    for mutation in MUTATIONS:
        mutated = mutate_evidence(evidence, mutation)
        legacy = x128_summary_accepts(_legacy_case_view(mutated))
        try:
            validate_evidence(mutated)
            strict = True
            error = ""
        except (ValueError, KeyError, TypeError) as exc:
            strict = False
            error = str(exc)
        rows.append({"mutation": mutation, "x128_summary_accepts": legacy, "x168_strict_accepts": strict, "strict_error": error})
    return {
        "baseline_x128_summary_accepts": x128_summary_accepts(legacy_view),
        "n_mutations": len(rows),
        "n_x128_false_accepts": sum(row["x128_summary_accepts"] for row in rows),
        "n_x168_strict_rejections": sum(not row["x168_strict_accepts"] for row in rows),
        "rows": rows,
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="run six cases and write evidence")
    mode.add_argument("--check", action="store_true", help="strictly validate committed evidence")
    mode.add_argument("--reanalyse", action="store_true", help="recompute derived fields without solver steps")
    mode.add_argument("--reproduce-defaults", action="store_true", help="run the unchanged X128 default soft cases")
    parser.add_argument("--evidence", type=Path, default=ROOT / "docs/suboff_accuracy/X168_x128_stairstep_audit.json")
    args = parser.parse_args(argv)
    if args.run:
        evidence = build_evidence()
        evidence["mutation_audit"] = mutation_audit(evidence)
        _write_json(args.evidence, evidence)
        print(f"[X168] wrote {args.evidence.relative_to(ROOT)}")
        return 0
    evidence = _strict_load(args.evidence)
    if args.reproduce_defaults:
        evidence["prior_x128_reported"] = X128_REPORTED
        evidence["prereg_sha256"] = _sha256(ROOT / "docs/suboff_accuracy/X168_prereg.json")
        evidence["x128_default_reproduction"] = _reproduce_x128_defaults()
        evidence["resources"]["solver_steps"] = (WARMUP + STEPS) * len(CASES) + 3 * (20 + 70)
        evidence["mutation_audit"] = mutation_audit(evidence)
        _write_json(args.evidence, evidence)
        print(f"[X168] reproduced X128 defaults into {args.evidence.relative_to(ROOT)}")
        return 0
    if args.reanalyse:
        evidence["prior_x128_reported"] = X128_REPORTED
        evidence["prereg_sha256"] = _sha256(ROOT / "docs/suboff_accuracy/X168_prereg.json")
        for case in evidence["cases"].values():
            case["period2"] = _period2(case["force_history"])
            case["stationarity"] = _stationarity(case["force_history"], case["config"], case["grid"])
        evidence["analysis"] = _analyse(evidence["cases"])
        evidence["resources"]["solver_steps"] = (WARMUP + STEPS) * len(evidence["cases"])
        if "x128_default_reproduction" in evidence:
            evidence["resources"]["solver_steps"] += 3 * (20 + 70)
        evidence["mutation_audit"] = mutation_audit(evidence)
        _write_json(args.evidence, evidence)
        print(f"[X168] reanalysed {args.evidence.relative_to(ROOT)}")
        return 0
    summary = validate_evidence(evidence)
    audit = evidence.get("mutation_audit")
    _require(isinstance(audit, dict), "missing mutation audit")
    _require(audit.get("n_mutations") == len(MUTATIONS), "mutation count mismatch")
    _require(audit.get("n_x168_strict_rejections") == len(MUTATIONS), "strict mutation rejection count mismatch")
    print(json.dumps({"status": "PASS", **summary, "mutations_rejected": audit["n_x168_strict_rejections"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
