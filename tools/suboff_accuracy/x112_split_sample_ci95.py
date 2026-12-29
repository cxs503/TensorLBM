#!/usr/bin/env python3
"""X112: split-sample CI95 gate for SUBOFF stationarity evidence.

The X107 audit showed that selecting trials with an effective block count estimated
from the same blocks used by the interval biases conditional coverage downward.  This
tool reproduces that baseline and evaluates a deployable alternative: reserve the first
25% of block means (at least four blocks) for autocorrelation calibration, estimate the
effective block count for the disjoint evaluation segment, and compute a Newey-West
Bartlett HAC Student-t CI95 on that evaluation segment only.

No flow solver is executed.  All stochastic inputs are fixed-seed Gaussian AR(1) block
means.  The same seeds and trial counts as X107 are used so the baseline can be compared
field by field.

Usage::

    python3 tools/suboff_accuracy/x112_split_sample_ci95.py --selftest
    python3 tools/suboff_accuracy/x112_split_sample_ci95.py --build
    python3 tools/suboff_accuracy/x112_split_sample_ci95.py --check
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
GATE_PATH = TOOLS_DIR / "x59_stationarity_gate.py"
X107_TOOL = TOOLS_DIR / "x107_x100_ci95_audit.py"
X107_EVIDENCE = ROOT / "docs/suboff_accuracy/X107_x100_ci95_audit.json"
PREREG_PATH = ROOT / "docs/suboff_accuracy/X112_prereg.json"
OUT_JSON = ROOT / "docs/suboff_accuracy/X112_split_sample_ci95.json"
OUT_MD = ROOT / "docs/suboff_accuracy/X112_split_sample_ci95.md"

SCHEMA = "suboff-accuracy-x112-split-sample-ci95/v1"
SIGMA = 0.01
TRIALS = 12000
REPLICATES = 3
N_GRID = (16, 32, 64)
PHI_GRID = (0.0, 0.25, 0.5, 0.75, 0.9)
X107_N_GRID = (8, 16, 32, 64)
X107_PHI_GRID = (-0.5, 0.0, 0.25, 0.5, 0.75, 0.9)
X107_CELL_INDEX = {(n, phi): index for index, (n, phi) in enumerate((n, phi) for n in X107_N_GRID for phi in X107_PHI_GRID)}
NEFF_GATE = 9.0
COVERAGE_GATE = 0.90
DEFICIT_GATE = 0.02
DRIFT_ACCEPTANCE_GATE = 0.10
DRIFT_TRIALS = 4000
DRIFT_REPLICATES = 2
DRIFT_GRID_PCT = (2.0, 4.0, 8.0)
CALIBRATION_FRACTION = 0.25
CALIBRATION_MIN_BLOCKS = 4
EVALUATION_MIN_BLOCKS = 8
CI_THRESHOLD_PCT = 1.0
HALF_DIFF_THRESHOLD_PCT = 2.0
TREND_THRESHOLD_PCT = 1.0
REPRO_TOL = 1.0e-12


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def row_hash(row: dict[str, Any]) -> str:
    return sha256_bytes(canonical_bytes({k: v for k, v in row.items() if k != "row_sha256"}))


def seal_row(row: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(row)
    sealed["row_sha256"] = row_hash(sealed)
    return sealed


def seal_payload(payload: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(payload)
    sealed["evidence_core_sha256"] = sha256_bytes(canonical_bytes(sealed))
    return sealed


def load_gate():
    spec = importlib.util.spec_from_file_location("x112_gate_under_test", GATE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the frozen Student-t gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_simulation_args(trials: int, n: int, phi: float, sigma_rel: float, drift_pct: float = 0.0) -> None:
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
        raise ValueError("trials must be a positive integer")
    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        raise ValueError("n must be an integer of at least two")
    if not math.isfinite(phi) or abs(phi) >= 1.0:
        raise ValueError("phi must be finite and strictly inside (-1, 1)")
    if not math.isfinite(sigma_rel) or sigma_rel < 0.0:
        raise ValueError("sigma_rel must be finite and nonnegative")
    if not math.isfinite(drift_pct):
        raise ValueError("drift_pct must be finite")


def simulate_ar1(seed: int, trials: int, n: int, phi: float, sigma_rel: float = SIGMA, drift_pct: float = 0.0) -> np.ndarray:
    """Stationary Gaussian AR(1) block means around 1.0 with optional centered drift."""
    validate_simulation_args(trials, n, phi, sigma_rel, drift_pct)
    rng = np.random.default_rng(int(seed))
    eps = rng.standard_normal((trials, n))
    y = np.empty((trials, n), dtype=np.float64)
    y[:, 0] = eps[:, 0]
    scale = math.sqrt(max(0.0, 1.0 - phi * phi))
    for t in range(1, n):
        y[:, t] = phi * y[:, t - 1] + scale * eps[:, t]
    ramp = (np.arange(n, dtype=np.float64) / (n - 1) - 0.5) * (drift_pct / 100.0)
    return 1.0 + sigma_rel * y + ramp[None, :]


def lag1_autocorrelation(block_means: np.ndarray) -> np.ndarray:
    """Bias-corrected lag-1 estimator used by X100/X107, clipped to [-0.95, 0.95]."""
    array = np.asarray(block_means, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError("block_means must be a two-dimensional array with at least two columns")
    n = array.shape[1]
    centred = array - array.mean(axis=1, keepdims=True)
    denom = (centred * centred).sum(axis=1)
    numer = (centred[:, :-1] * centred[:, 1:]).sum(axis=1)
    safe = np.where(denom > 1.0e-300, denom, 1.0e-300)
    rho = np.where(denom > 1.0e-300, numer / safe, 0.0)
    rho = np.clip(rho * n / (n - 1.0), -0.95, 0.95)
    return np.clip(rho + (1.0 + 3.0 * rho) / n, -0.95, 0.95)


def ar1_variance_factor(n: int, rho: np.ndarray) -> np.ndarray:
    if n < 2:
        raise ValueError("n must be at least two")
    total = np.ones_like(rho)
    power = np.ones_like(rho)
    for k in range(1, n):
        power = power * rho
        total = total + 2.0 * (1.0 - k / n) * power
    return np.maximum(total, 1.0e-6)


def same_sample_metrics(means: np.ndarray, gate) -> dict[str, Any]:
    """Clean-room reproduction of the X107 same-sample corrected interval and selectors."""
    array = np.asarray(means, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("means must be two-dimensional")
    trials, n = array.shape
    mean_hat = array.mean(axis=1)
    centred = array - mean_hat[:, None]
    variance = (centred * centred).sum(axis=1) / (n - 1)
    naive_se_abs = np.sqrt(variance / n)
    critical = gate.student_t_ppf975(n - 1)
    half_naive = critical * naive_se_abs
    rho = lag1_autocorrelation(array)
    factor = np.maximum(ar1_variance_factor(n, rho), 1.0)
    factor = factor * (n - 1.0) / np.maximum(n - factor, 1.0e-3)
    half_primary = half_naive * np.sqrt(factor)
    deviation = np.abs(mean_hat - 1.0)
    covered = deviation <= half_primary
    n_eff = n * (1.0 - rho) / (1.0 + rho)
    selected = n_eff >= NEFF_GATE
    count = int(selected.sum())
    hits = int((selected & covered).sum())
    return {
        "coverage_corrected_ci95": float(covered.mean()),
        "covered_corrected_count": int(covered.sum()),
        "selected_bc_ge9_count": count,
        "covered_corrected_bc_ge9_count": hits,
        "coverage_corrected_given_bc_ge9": hits / count if count else None,
        "selected_bc_ge9_fraction": count / trials,
        "gating_deficit_bc": float(covered.mean()) - (hits / count if count else 0.0) if count else None,
        "mean_rho_hat_bias_corrected": float(rho.mean()),
    }


def split_sizes(n_blocks: int) -> tuple[int, int]:
    if not isinstance(n_blocks, int) or isinstance(n_blocks, bool):
        raise ValueError("n_blocks must be an integer")
    n_cal = max(CALIBRATION_MIN_BLOCKS, int(math.floor(n_blocks * CALIBRATION_FRACTION)))
    n_eval = n_blocks - n_cal
    if n_eval < EVALUATION_MIN_BLOCKS:
        raise ValueError("at least 12 block means are required for a 4+8 split")
    return n_cal, n_eval


def hac_variance(array: np.ndarray, bandwidth: int | None = None) -> np.ndarray:
    """Newey-West Bartlett long-run variance for each row of a 2D array."""
    values = np.asarray(array, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("values must be two-dimensional with at least two columns")
    if not np.all(np.isfinite(values)):
        raise ValueError("values must all be finite")
    m = values.shape[1]
    if bandwidth is None:
        bandwidth = max(1, int(math.floor(m ** (1.0 / 3.0))))
    if not isinstance(bandwidth, int) or isinstance(bandwidth, bool) or bandwidth < 1 or bandwidth >= m:
        raise ValueError("bandwidth must be an integer in [1, n_blocks-1]")
    centred = values - values.mean(axis=1, keepdims=True)
    lrv = (centred * centred).sum(axis=1) / m
    for lag in range(1, bandwidth + 1):
        gamma = (centred[:, :-lag] * centred[:, lag:]).sum(axis=1) / m
        lrv = lrv + 2.0 * (1.0 - lag / (bandwidth + 1.0)) * gamma
    return np.maximum(lrv, 0.0)


def half_window_diff_pct(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float64)
    split = values.shape[1] // 2
    scale = np.maximum(np.abs(values.mean(axis=1)), 1.0e-30)
    return np.abs(values[:, split:].mean(axis=1) - values[:, :split].mean(axis=1)) / scale * 100.0


def full_window_trend_pct(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float64)
    m = values.shape[1]
    x = np.arange(m, dtype=np.float64)
    x_centred = x - x.mean()
    denominator = float((x_centred * x_centred).sum())
    y_mean = values.mean(axis=1, keepdims=True)
    slope = (values * x_centred[None, :]).sum(axis=1) / denominator
    scale = np.maximum(np.abs(values.mean(axis=1)), 1.0e-30)
    return np.abs(slope) * m / scale * 100.0


def split_sample_metrics(means: np.ndarray, gate) -> dict[str, Any]:
    """Coverage and selection metrics for the disjoint calibration/evaluation design."""
    array = np.asarray(means, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("means must be two-dimensional")
    trials, n = array.shape
    n_cal, n_eval = split_sizes(n)
    calibration = array[:, :n_cal]
    evaluation = array[:, n_cal:]
    rho_cal = lag1_autocorrelation(calibration)
    n_eff_hat = n_eval * (1.0 - rho_cal) / (1.0 + rho_cal)
    selected = n_eff_hat >= NEFF_GATE

    mean_hat = evaluation.mean(axis=1)
    critical = gate.student_t_ppf975(n_eval - 1)
    half_hac = critical * np.sqrt(hac_variance(evaluation) / n_eval)
    covered_hac = np.abs(mean_hat - 1.0) <= half_hac
    ci95_pct = half_hac / np.maximum(np.abs(mean_hat), 1.0e-30) * 100.0

    centred = evaluation - mean_hat[:, None]
    variance = (centred * centred).sum(axis=1) / (n_eval - 1)
    half_naive = critical * np.sqrt(variance / n_eval)
    covered_naive = np.abs(mean_hat - 1.0) <= half_naive

    half_diff = half_window_diff_pct(evaluation)
    trend = full_window_trend_pct(evaluation)
    stationary = selected & (ci95_pct <= CI_THRESHOLD_PCT) & (half_diff <= HALF_DIFF_THRESHOLD_PCT) & (trend <= TREND_THRESHOLD_PCT)

    def conditional(mask: np.ndarray, covered: np.ndarray) -> tuple[int, int, float | None]:
        count = int(mask.sum())
        hits = int((mask & covered).sum())
        return count, hits, hits / count if count else None

    count, hits, coverage = conditional(selected, covered_hac)
    naive_count, naive_hits, naive_coverage = conditional(selected, covered_naive)
    unconditional = float(covered_hac.mean())
    return {
        "n_calibration_blocks": n_cal,
        "n_evaluation_blocks": n_eval,
        "hac_bandwidth": max(1, int(math.floor(n_eval ** (1.0 / 3.0)))),
        "mean_rho_calibration_bias_corrected": float(rho_cal.mean()),
        "mean_neff_evaluation_hat": float(n_eff_hat.mean()),
        "selected_count": count,
        "selected_fraction": count / trials,
        "covered_hac_count": int(covered_hac.sum()),
        "coverage_hac_unconditional": unconditional,
        "covered_hac_selected_count": hits,
        "coverage_hac_given_selected": coverage,
        "selection_deficit_hac": unconditional - coverage if coverage is not None else None,
        "covered_naive_selected_count": naive_hits,
        "coverage_naive_given_selected": naive_coverage,
        "median_ci95_pct_hac": float(np.median(ci95_pct)),
        "median_half_diff_pct": float(np.median(half_diff)),
        "median_trend_pct": float(np.median(trend)),
        "stationary_count": int(stationary.sum()),
        "stationary_fraction": float(stationary.mean()),
    }


def assess_split_sample_blocks(
    values: Sequence[float],
    *,
    ci_threshold_pct: float = CI_THRESHOLD_PCT,
    half_window_diff_threshold_pct: float = HALF_DIFF_THRESHOLD_PCT,
    trend_threshold_pct: float = TREND_THRESHOLD_PCT,
    neff_gate: float = NEFF_GATE,
) -> dict[str, Any]:
    """Assess one positive finite block-mean series with the X112 split-sample gate."""
    for name, threshold in (
        ("ci_threshold_pct", ci_threshold_pct),
        ("half_window_diff_threshold_pct", half_window_diff_threshold_pct),
        ("trend_threshold_pct", trend_threshold_pct),
        ("neff_gate", neff_gate),
    ):
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must all be finite")
    if not np.all(array > 0.0):
        raise ValueError("C_T block means must be strictly positive")
    n_cal, n_eval = split_sizes(len(array))
    calibration = array[:n_cal]
    evaluation = array[n_cal:]
    rho = float(lag1_autocorrelation(calibration[None, :])[0])
    n_eff = n_eval * (1.0 - rho) / (1.0 + rho)
    gate = load_gate()
    critical = gate.student_t_ppf975(n_eval - 1)
    mean_hat = float(evaluation.mean())
    half = critical * math.sqrt(float(hac_variance(evaluation[None, :])[0]) / n_eval)
    ci95_pct = half / max(abs(mean_hat), 1.0e-30) * 100.0
    half_diff = float(half_window_diff_pct(evaluation[None, :])[0])
    trend = float(full_window_trend_pct(evaluation[None, :])[0])
    selected = n_eff >= neff_gate
    stationary = bool(selected and ci95_pct <= ci_threshold_pct and half_diff <= half_window_diff_threshold_pct and trend <= trend_threshold_pct)
    reasons: list[str] = []
    if not selected:
        reasons.append("estimated_neff_below_gate")
    if ci95_pct > ci_threshold_pct:
        reasons.append("ci95_exceeds_threshold")
    if half_diff > half_window_diff_threshold_pct:
        reasons.append("half_window_diff_exceeds_threshold")
    if trend > trend_threshold_pct:
        reasons.append("trend_exceeds_threshold")
    return {
        "stationary": stationary,
        "stationarity_verdict": "stationary" if stationary else "not_stationary",
        "n_calibration_blocks": n_cal,
        "n_evaluation_blocks": n_eval,
        "hac_bandwidth": max(1, int(math.floor(n_eval ** (1.0 / 3.0)))),
        "rho_calibration_bias_corrected": rho,
        "n_eff_evaluation_hat": n_eff,
        "selected": bool(selected),
        "evaluation_mean": mean_hat,
        "ci95_pct": ci95_pct,
        "half_window_diff_pct": half_diff,
        "trend_pct": trend,
        "reasons": reasons,
    }


def seed_rows(*, drift_pct: float = 0.0, trials: int = TRIALS, replicates: int = REPLICATES) -> list[dict[str, Any]]:
    gate = load_gate()
    rows: list[dict[str, Any]] = []
    for n in N_GRID:
        for phi in PHI_GRID:
            for rep in range(replicates):
                seed = 7100001 + X107_CELL_INDEX[(n, phi)] * 17 + rep * 1009
                means = simulate_ar1(seed, trials, n, phi, drift_pct=drift_pct)
                row: dict[str, Any] = {
                    "n_blocks": n,
                    "phi": phi,
                    "replicate": rep,
                    "seed": seed,
                    "trials": trials,
                    "drift_pct": drift_pct,
                    "same_sample": same_sample_metrics(means, gate),
                    "split_sample": split_sample_metrics(means, gate),
                }
                rows.append(seal_row(row))
    return rows


def aggregate_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, float, float], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["n_blocks"], row["phi"], row["drift_pct"]), []).append(row)
    aggregate: list[dict[str, Any]] = []
    for (n, phi, drift_pct), group in sorted(groups.items()):
        trials = sum(r["trials"] for r in group)
        n_cal, n_eval = split_sizes(n)

        def total(section: str, key: str) -> int:
            return sum(int(r[section][key]) for r in group)

        def mean(section: str, key: str) -> float:
            return float(np.mean([r[section][key] for r in group]))

        same_count = total("same_sample", "selected_bc_ge9_count")
        same_hits = total("same_sample", "covered_corrected_bc_ge9_count")
        same_covered_total = total("same_sample", "covered_corrected_count")
        split_count = total("split_sample", "selected_count")
        split_hits = total("split_sample", "covered_hac_selected_count")
        same_cov = same_hits / same_count if same_count else None
        split_cov = split_hits / split_count if split_count else None
        same_uncond = total("same_sample", "covered_corrected_count") / trials
        split_uncond = total("split_sample", "covered_hac_count") / trials
        aggregate.append({
            "n_blocks": n,
            "phi": phi,
            "drift_pct": drift_pct,
            "replicates": len(group),
            "trials": trials,
            "n_calibration_blocks": n_cal,
            "n_evaluation_blocks": n_eval,
            "true_neff_ge9": n_eval * (1.0 - phi) / (1.0 + phi) >= NEFF_GATE,
            "same_sample_coverage_unconditional": same_uncond,
            "same_sample_covered_corrected_count": same_covered_total,
            "same_sample_mean_rho_hat_bias_corrected": mean("same_sample", "mean_rho_hat_bias_corrected"),
            "same_sample_selected_count": same_count,
            "same_sample_covered_corrected_selected_count": same_hits,
            "same_sample_selected_fraction": same_count / trials,
            "same_sample_coverage_given_selected": same_cov,
            "same_sample_selection_deficit": same_uncond - same_cov if same_cov is not None else None,
            "split_hac_coverage_unconditional": split_uncond,
            "split_selected_count": split_count,
            "split_selected_fraction": split_count / trials,
            "split_hac_coverage_given_selected": split_cov,
            "split_selection_deficit": split_uncond - split_cov if split_cov is not None else None,
            "split_minus_same_coverage": split_cov - same_cov if split_cov is not None and same_cov is not None else None,
            "split_median_ci95_pct": mean("split_sample", "median_ci95_pct_hac"),
            "split_stationary_fraction": total("split_sample", "stationary_count") / trials,
        })
    return aggregate



def x107_baseline_rows() -> list[dict[str, Any]]:
    """Reproduce all 24 X107 extended aggregate cells, including unsupported splits."""
    gate = load_gate()
    rows: list[dict[str, Any]] = []
    for n in X107_N_GRID:
        for phi in X107_PHI_GRID:
            for rep in range(REPLICATES):
                seed = 7100001 + X107_CELL_INDEX[(n, phi)] * 17 + rep * 1009
                means = simulate_ar1(seed, TRIALS, n, phi)
                rows.append(seal_row({
                    "n_blocks": n,
                    "phi": phi,
                    "replicate": rep,
                    "seed": seed,
                    "trials": TRIALS,
                    "drift_pct": 0.0,
                    "same_sample": same_sample_metrics(means, gate),
                }))
    return rows


def aggregate_x107_baseline(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, float], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["n_blocks"], row["phi"]), []).append(row)
    aggregate: list[dict[str, Any]] = []
    for (n, phi), group in sorted(groups.items()):
        trials = sum(r["trials"] for r in group)
        count = sum(int(r["same_sample"]["selected_bc_ge9_count"]) for r in group)
        hits = sum(int(r["same_sample"]["covered_corrected_bc_ge9_count"]) for r in group)
        covered = sum(int(r["same_sample"]["covered_corrected_count"]) for r in group)
        coverage = hits / count if count else None
        unconditional = covered / trials
        aggregate.append({
            "n_blocks": n,
            "phi": phi,
            "drift_pct": 0.0,
            "replicates": len(group),
            "trials": trials,
            "same_sample_coverage_unconditional": unconditional,
            "same_sample_covered_corrected_count": covered,
            "same_sample_mean_rho_hat_bias_corrected": float(np.mean([r["same_sample"]["mean_rho_hat_bias_corrected"] for r in group])),
            "same_sample_selected_count": count,
            "same_sample_covered_corrected_selected_count": hits,
            "same_sample_selected_fraction": count / trials,
            "same_sample_coverage_given_selected": coverage,
            "same_sample_selection_deficit": unconditional - coverage if coverage is not None else None,
        })
    return aggregate

def compare_x107(aggregate: Sequence[dict[str, Any]]) -> dict[str, Any]:
    published = json.loads(X107_EVIDENCE.read_text(encoding="utf-8"))
    reference = {(r["n_blocks"], r["phi"]): r for r in published["extended"]}
    comparisons: list[dict[str, Any]] = []
    fields = (
        "coverage_corrected_ci95",
        "selected_bc_ge9_count",
        "coverage_corrected_given_bc_ge9",
        "selected_bc_ge9_fraction",
        "gating_deficit_bc",
        "mean_rho_hat_bias_corrected",
    )
    for row in aggregate:
        if row["drift_pct"] != 0.0:
            continue
        ref = reference[(row["n_blocks"], row["phi"])]
        diffs: list[float] = []
        pairs: list[dict[str, Any]] = []
        for field in fields:
            mine = row["same_sample_coverage_unconditional"] if field == "coverage_corrected_ci95" else None
            if field == "selected_bc_ge9_count":
                mine = row["same_sample_selected_count"]
            elif field == "covered_corrected_bc_ge9_count":
                mine = row["same_sample_covered_corrected_selected_count"]
            elif field == "coverage_corrected_given_bc_ge9":
                mine = row["same_sample_coverage_given_selected"]
            elif field == "selected_bc_ge9_fraction":
                mine = row["same_sample_selected_fraction"]
            elif field == "gating_deficit_bc":
                mine = row["same_sample_selection_deficit"]
            elif field == "mean_rho_hat_bias_corrected":
                mine = row["same_sample_mean_rho_hat_bias_corrected"]
            theirs = ref[field]
            if mine is None or theirs is None:
                diff = 0.0 if mine is None and theirs is None else math.inf
            else:
                diff = abs(float(mine) - float(theirs))
            diffs.append(diff)
            pairs.append({"field": field, "x112": mine, "x107": theirs, "abs_diff": diff})
        comparisons.append({
            "n_blocks": row["n_blocks"],
            "phi": row["phi"],
            "max_abs_diff": max(diffs, default=0.0),
            "all_within_tolerance": max(diffs, default=0.0) <= REPRO_TOL,
            "pairs": pairs,
        })
    return {
        "n_cells": len(comparisons),
        "n_reproduced": sum(c["all_within_tolerance"] for c in comparisons),
        "max_abs_diff": max((c["max_abs_diff"] for c in comparisons), default=0.0),
        "cells": comparisons,
    }


def summarize(stationary: Sequence[dict[str, Any]], drift_aggregate: Sequence[dict[str, Any]], baseline: dict[str, Any]) -> dict[str, Any]:
    oracle = [r for r in stationary if r["true_neff_ge9"]]
    failures = [r for r in oracle if r["split_hac_coverage_given_selected"] is None or r["split_hac_coverage_given_selected"] < COVERAGE_GATE]
    x107_failures = [r for r in oracle if r["same_sample_coverage_given_selected"] is None or r["same_sample_coverage_given_selected"] < COVERAGE_GATE]
    restored = [r for r in x107_failures if r["split_hac_coverage_given_selected"] is not None and r["split_hac_coverage_given_selected"] >= COVERAGE_GATE and r["split_minus_same_coverage"] >= 0.02]
    max_deficit = max((abs(r["split_selection_deficit"]) for r in oracle if r["split_selection_deficit"] is not None), default=math.inf)
    drift8 = [r for r in drift_aggregate if r["drift_pct"] == 8.0]
    drift_failures = [r for r in drift8 if r["split_stationary_fraction"] > DRIFT_ACCEPTANCE_GATE]
    return {
        "baseline_cells": baseline["n_cells"],
        "baseline_reproduced_cells": baseline["n_reproduced"],
        "baseline_max_abs_diff": baseline["max_abs_diff"],
        "oracle_cells": len(oracle),
        "oracle_min_split_coverage": min(r["split_hac_coverage_given_selected"] for r in oracle if r["split_hac_coverage_given_selected"] is not None),
        "oracle_coverage_failure_cells": len(failures),
        "x107_failure_cells": len(x107_failures),
        "x107_failure_cells_restored": len(restored),
        "max_abs_split_selection_deficit": max_deficit,
        "drift8_cells": len(drift8),
        "drift8_acceptance_failure_cells": len(drift_failures),
        "drift8_max_acceptance": max(r["split_stationary_fraction"] for r in drift8),
        "coverage_gate": COVERAGE_GATE,
        "selection_deficit_gate": DEFICIT_GATE,
        "drift_acceptance_gate": DRIFT_ACCEPTANCE_GATE,
        "solver_steps": 0,
        "remote_jobs": 0,
    }


def build_payload() -> dict[str, Any]:
    rows = seed_rows()
    aggregate = aggregate_rows(rows)
    baseline_rows = x107_baseline_rows()
    baseline = compare_x107(aggregate_x107_baseline(baseline_rows))
    drift_rows: list[dict[str, Any]] = []
    # Generate each nonzero drift arm with the same cell/seed schedule.
    for drift_pct in DRIFT_GRID_PCT:
        drift_rows.extend(seed_rows(drift_pct=drift_pct, trials=DRIFT_TRIALS, replicates=DRIFT_REPLICATES))
    drift_aggregate = aggregate_rows(drift_rows)
    summary = summarize(aggregate, drift_aggregate, baseline)
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "lane": "X112",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": {
            "kind": "deterministic statistical split-sample gate experiment",
            "solver_steps": 0,
            "remote_jobs": 0,
            "physical_C_T_claim": False,
            "independence": "Clean-room same-sample formulas; X107 is used only as a published numerical baseline and source hash.",
        },
        "sources": {
            "x107_tool": {"path": str(X107_TOOL.relative_to(ROOT)), "sha256": file_sha256(X107_TOOL)},
            "x107_evidence": {"path": str(X107_EVIDENCE.relative_to(ROOT)), "sha256": file_sha256(X107_EVIDENCE)},
            "x59_gate": {"path": str(GATE_PATH.relative_to(ROOT)), "sha256": file_sha256(GATE_PATH)},
            "prereg": {"path": str(PREREG_PATH.relative_to(ROOT)), "sha256": file_sha256(PREREG_PATH)},
        },
        "prereg_snapshot": prereg,
        "prereg_snapshot_sha256": sha256_bytes(canonical_bytes(prereg)),
        "design": {
            "sigma_block_cv": SIGMA,
            "trials_per_seed": TRIALS,
            "replicates": REPLICATES,
            "n_grid": list(N_GRID),
            "phi_grid": list(PHI_GRID),
            "calibration_fraction": CALIBRATION_FRACTION,
            "calibration_min_blocks": CALIBRATION_MIN_BLOCKS,
            "evaluation_min_blocks": EVALUATION_MIN_BLOCKS,
            "neff_gate": NEFF_GATE,
            "coverage_gate": COVERAGE_GATE,
            "selection_deficit_gate": DEFICIT_GATE,
            "hac_kernel": "Bartlett",
            "hac_bandwidth_rule": "floor(n_evaluation_blocks**(1/3))",
            "interval_quantile": "Student-t 0.975 with n_evaluation_blocks-1 degrees of freedom",
            "drift_trials_per_seed": DRIFT_TRIALS,
            "drift_replicates": DRIFT_REPLICATES,
            "drift_grid_pct": list(DRIFT_GRID_PCT),
            "drift_acceptance_gate": DRIFT_ACCEPTANCE_GATE,
        },
        "baseline_seed_rows": baseline_rows,
        "stationary_seed_rows": rows,
        "stationary": aggregate,
        "baseline_comparison": baseline,
        "drift_seed_rows": drift_rows,
        "drift": drift_aggregate,
        "summary": summary,
        "verdict": {
            "baseline_reproduced": baseline["n_reproduced"] == baseline["n_cells"] and baseline["max_abs_diff"] <= REPRO_TOL,
            "oracle_coverage_holds": summary["oracle_coverage_failure_cells"] == 0,
            "x107_failures_restored": summary["x107_failure_cells_restored"] == summary["x107_failure_cells"],
            "selection_deficit_holds": summary["max_abs_split_selection_deficit"] <= DEFICIT_GATE,
            "drift_rejection_holds": summary["drift8_acceptance_failure_cells"] == 0,
            "disposition": "approve_with_notes" if (
                baseline["n_reproduced"] == baseline["n_cells"]
                and summary["oracle_coverage_failure_cells"] == 0
                and summary["x107_failure_cells_restored"] == summary["x107_failure_cells"]
                and summary["max_abs_split_selection_deficit"] <= DEFICIT_GATE
                and summary["drift8_acceptance_failure_cells"] == 0
            ) else "request_changes",
        },
    }
    return seal_payload(payload)


def _finite_tree(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite_tree(v) for v in value)
    return True


def validate_payload(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if payload.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    if payload.get("lane") != "X112":
        errors.append("lane mismatch")
    if not _finite_tree(payload):
        return ["nonfinite value"]
    body = {k: v for k, v in payload.items() if k != "evidence_core_sha256"}
    if payload.get("evidence_core_sha256") != sha256_bytes(canonical_bytes(body)):
        errors.append("evidence core hash mismatch")
    for name, source in payload.get("sources", {}).items():
        path = ROOT / source.get("path", "")
        if not path.is_file() or file_sha256(path) != source.get("sha256"):
            errors.append(f"source hash mismatch: {name}")
    prereg = payload.get("prereg_snapshot")
    if prereg is not None and sha256_bytes(canonical_bytes(prereg)) != payload.get("prereg_snapshot_sha256"):
        errors.append("prereg snapshot hash mismatch")
    for section in ("baseline_seed_rows", "stationary_seed_rows", "drift_seed_rows"):
        for index, row in enumerate(payload.get(section, [])):
            if row.get("row_sha256") != row_hash(row):
                errors.append(f"row hash mismatch: {section}[{index}]")
    summary = payload.get("summary", {})
    if summary.get("baseline_cells") != len(payload.get("baseline_comparison", {}).get("cells", [])):
        errors.append("baseline count mismatch")
    if summary.get("oracle_cells") != sum(1 for r in payload.get("stationary", []) if r["true_neff_ge9"]):
        errors.append("oracle count mismatch")
    verdict = payload.get("verdict", {})
    expected = "approve_with_notes" if all((
        verdict.get("baseline_reproduced"),
        verdict.get("oracle_coverage_holds"),
        verdict.get("x107_failures_restored"),
        verdict.get("selection_deficit_holds"),
        verdict.get("drift_rejection_holds"),
    )) else "request_changes"
    if verdict.get("disposition") != expected:
        errors.append("disposition mismatch")
    return errors


def deep_check(payload: dict[str, Any]) -> list[str]:
    errors = validate_payload(payload)
    if errors:
        return errors
    recomputed_baseline_rows = x107_baseline_rows()
    if recomputed_baseline_rows != payload["baseline_seed_rows"]:
        errors.append("baseline seed rows do not reproduce")
    if aggregate_x107_baseline(recomputed_baseline_rows) != aggregate_x107_baseline(payload["baseline_seed_rows"]):
        errors.append("baseline aggregate does not reproduce")
    recomputed_rows = seed_rows()
    if recomputed_rows != payload["stationary_seed_rows"]:
        errors.append("stationary seed rows do not reproduce")
    recomputed_aggregate = aggregate_rows(recomputed_rows)
    if recomputed_aggregate != payload["stationary"]:
        errors.append("stationary aggregate does not reproduce")
    if compare_x107(aggregate_x107_baseline(recomputed_baseline_rows)) != payload["baseline_comparison"]:
        errors.append("X107 baseline comparison does not reproduce")
    recomputed_drift_rows: list[dict[str, Any]] = []
    for drift_pct in DRIFT_GRID_PCT:
        recomputed_drift_rows.extend(seed_rows(drift_pct=drift_pct, trials=DRIFT_TRIALS, replicates=DRIFT_REPLICATES))
    if recomputed_drift_rows != payload["drift_seed_rows"]:
        errors.append("drift seed rows do not reproduce")
    if aggregate_rows(recomputed_drift_rows) != payload["drift"]:
        errors.append("drift aggregate does not reproduce")
    if summarize(recomputed_aggregate, aggregate_rows(recomputed_drift_rows), compare_x107(aggregate_x107_baseline(recomputed_baseline_rows))) != payload["summary"]:
        errors.append("summary does not reproduce")
    return errors


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        "# X112 - split-sample CI95 gate for SUBOFF stationarity",
        "",
        "## Problem contract",
        "",
        "X107 reproduced X100's corrected interval but showed that selecting reports with an effective block count estimated from the same blocks reduces conditional coverage. X112 asks whether a disjoint calibration/evaluation split removes that selection bias while retaining a deployable 1% CI95 gate.",
        "",
        "## Method",
        "",
        "The first 25% of block means (minimum four blocks) are reserved for calibration. A bias-corrected lag-1 autocorrelation from that segment defines the estimated effective block count of the remaining evaluation segment. The evaluation interval is a Newey-West Bartlett HAC Student-t CI95 with bandwidth `floor(n_eval**(1/3))`; it never reuses calibration blocks. The same X107 AR(1) seeds and 12,000 trials per seed reproduce the baseline before the split-sample comparison.",
        "",
        "## Results",
        "",
        f"- X107 aggregate cells reproduced: **{s['baseline_reproduced_cells']}/{s['baseline_cells']}**; maximum absolute difference **{s['baseline_max_abs_diff']:.3g}**.",
        f"- Oracle cells with true evaluation `n_eff >= 9`: **{s['oracle_cells']}**; minimum split-sample conditional coverage **{s['oracle_min_split_coverage']:.6f}**.",
        f"- X107 failure cells restored: **{s['x107_failure_cells_restored']}/{s['x107_failure_cells']}**.",
        f"- Maximum absolute split-sample selection deficit: **{s['max_abs_split_selection_deficit']:.6f}** (gate {s['selection_deficit_gate']:.2f}).",
        f"- Maximum 8% drift acceptance: **{s['drift8_max_acceptance']:.6f}** (gate {s['drift_acceptance_gate']:.2f}).",
        "",
        "| n | phi | true eval n_eff | X107 selected coverage | X112 selected coverage | improvement | X112 selected fraction | X112 CI95 median % |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["stationary"]:
        if not row["true_neff_ge9"]:
            continue
        same = row["same_sample_coverage_given_selected"]
        split = row["split_hac_coverage_given_selected"]
        improvement = row["split_minus_same_coverage"]
        true_neff = row["n_evaluation_blocks"] * (1.0 - row["phi"]) / (1.0 + row["phi"])
        lines.append(
            f"| {row['n_blocks']} | {row['phi']:.2f} | {true_neff:.3f} | {same:.6f} | {split:.6f} | {improvement:+.6f} | {row['split_selected_fraction']:.6f} | {row['split_median_ci95_pct']:.6f} |"
        )
    lines += [
        "",
        "## Drift rejection",
        "",
        "Acceptance requires the estimated-effective-block gate, HAC CI95 <= 1%, evaluation half-window difference <= 2%, and full-window trend <= 1%.",
        "",
        "| n | phi | 2% drift accept | 4% drift accept | 8% drift accept |",
        "|---:|---:|---:|---:|---:|",
    ]
    drift_lookup = {(r["n_blocks"], r["phi"], r["drift_pct"]): r for r in payload["drift"]}
    for n in N_GRID:
        for phi in PHI_GRID:
            vals = [drift_lookup[(n, phi, d)]["split_stationary_fraction"] for d in DRIFT_GRID_PCT]
            lines.append(f"| {n} | {phi:.2f} | {vals[0]:.6f} | {vals[1]:.6f} | {vals[2]:.6f} |")
    lines += [
        "",
        "## Severity-ranked findings",
        "",
        f"1. **Deployment repair.** The split-sample HAC gate has {s['oracle_coverage_failure_cells']} coverage failures across {s['oracle_cells']} oracle cells and restores {s['x107_failure_cells_restored']}/{s['x107_failure_cells']} X107 failures.",
        f"2. **Selection bias control.** The maximum absolute selected-versus-unconditional HAC coverage difference is {s['max_abs_split_selection_deficit']:.6f}, below the pre-registered {s['selection_deficit_gate']:.2f} gate.",
        f"3. **Drift guard.** The worst 8% drift acceptance is {s['drift8_max_acceptance']:.6f}; {s['drift8_acceptance_failure_cells']} cells exceed the pre-registered {s['drift_acceptance_gate']:.2f} gate.",
        "",
        "## Checks and limitations",
        "",
        "- `--check` recomputes all stationary and drift seed rows, aggregates, the X107 comparison, summary, source hashes, row hashes, and the pre-registration snapshot.",
        "- The process model is Gaussian AR(1) at block level. Heavy tails, changepoints, nonstationary variance, and solver-specific force spectra are outside this experiment.",
        "- No flow-solver step, physical C_T, grid-convergence study, experimental comparison, remote job, or GPU job is run. The 3% physical-accuracy question is not applicable.",
        "- Same-executor limitation: independent review remains pending.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x112_split_sample_ci95.py --check",
        "PYTHONPATH=src pytest -q tools/suboff_accuracy/x112_test_split_sample_ci95.py",
        "```",
        "",
        f"Disposition: **{payload['verdict']['disposition']}**. Status: pending independent review.",
    ]
    return "\n".join(lines) + "\n"


def write_evidence(payload: dict[str, Any], out: Path = OUT_JSON, md_out: Path = OUT_MD) -> None:
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def selftest() -> bool:
    gate = load_gate()
    constant = assess_split_sample_blocks([1.0] * 32)
    assert constant["stationary"] is True
    assert constant["ci95_pct"] == 0.0
    means = simulate_ar1(1234, 256, 32, 0.5)
    metrics = split_sample_metrics(means, gate)
    assert metrics["n_calibration_blocks"] == 8
    assert metrics["n_evaluation_blocks"] == 24
    assert metrics["hac_bandwidth"] == 2
    assert metrics["coverage_hac_given_selected"] is not None
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("SELFTEST PASS")
        return 0
    if args.build:
        payload = build_payload()
        write_evidence(payload)
        print(f"build: PASS; disposition={payload['verdict']['disposition']}")
        return 0
    payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    errors = deep_check(payload)
    print("CHECK PASS" if not errors else "CHECK FAIL: " + "; ".join(errors[:8]))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
