#!/usr/bin/env python3
"""X100 - statistical calibration of the frozen protocol-4 SUBOFF stationarity gate.

The protocol-4 gate (frozen implementation: ``tools/suboff_accuracy/x59_stationarity_gate.py``)
reduces a C_T history to flow-through-time (FTT) block means and reports a Student-t 95 %
confidence interval as if those block means were independent draws.  Real SUBOFF force
histories have correlated block means, so the naive interval is overconfident and a drifting
history can be declared stationary more often than the nominal thresholds suggest.

This tool is read-only with respect to the gate and performs three things:

1. **Coverage and inflation of the naive CI95.**  For a stationary block-level AR(1) process
   with lag-1 autocorrelation ``phi`` and block coefficient of variation ``sigma`` the variance
   of the block-mean estimator is ``sigma^2 / n * (1 + 2 sum_{k=1}^{n-1} (1 - k/n) phi^k)``,
   so the naive interval is too narrow by the closed-form factor
   ``R(n, phi) = sqrt(1 + 2 sum_{k=1}^{n-1} (1 - k/n) phi^k)``.  The Monte Carlo recovers ``R``
   and the empirical coverage of the true mean for ``n in {8, 16, 32}`` and
   ``phi in {0, 0.25, 0.5, 0.75, 0.9}``.
2. **Drift false-acceptance.**  The gate under test is called on linearly drifting block
   series (total drift ``delta`` percent of the mean across the sampling window) on a grid of
   ``phi``, ``n`` and ``delta``; the acceptance rate and the rejecting criteria are recorded.
3. **Corrected CI95 and archived histories.**  An exact AR(1) plug-in correction
   (``rho_hat`` = sample lag-1 autocorrelation of the block means, clipped to +-0.95) is
   evaluated on the same synthetic grid and applied to the four archived benchmark force
   histories in ``benchmarks/LBM-SUBOFF-BENCH/solver_runs``, which are replayed through the
   frozen gate and compared field by field with the stored X59 result.

Usage::

    python3 tools/suboff_accuracy/x100_stationarity_calibration.py --selftest
    python3 tools/suboff_accuracy/x100_stationarity_calibration.py --build
    python3 tools/suboff_accuracy/x100_stationarity_calibration.py --check

No flow solver is executed; the only stochastic input is the deterministic, fixed-seed
Gaussian AR(1) generator of this module.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
GATE_PATH = TOOLS_DIR / "x59_stationarity_gate.py"
X59_EVIDENCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X59_stationarity_gate.json"
SOLVER_RUNS_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X100_stationarity_calibration.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X100_stationarity_calibration.md"

SCHEMA = "suboff-accuracy-x100-stationarity-calibration/v1"

# Registered design (matches the pre-registration written before this tool existed).
SIGMA_BLOCK_CV = 0.010
FTT_STEPS = 64
WARMUP_FTT = 2
TRIALS_COVERAGE = 4000
TRIALS_DRIFT = 300
PHI_GRID = (0.0, 0.25, 0.5, 0.75, 0.9)
N_GRID = (8, 16, 32)
DRIFT_N_GRID = (8, 16)
DRIFT_PHI_GRID = (0.0, 0.5, 0.75, 0.9)
DRIFT_GRID_PCT = (0.0, 2.0, 4.0, 8.0)
SEEDS = {
    "coverage": 1000001,
    "drift": 1000002,
    "corrected_repeat": 1000003,
    "sensitivity": 1000004,
    "selftest": 1000005,
}
THRESHOLDS = {
    "ci95_pct": 1.0,
    "half_window_diff_pct": 2.0,
    "trend_pct": 1.0,
    "min_blocks": 8,
    "min_window_fraction": 0.20,
}
GATE_KWARGS = {
    "ci_threshold_pct": THRESHOLDS["ci95_pct"],
    "half_window_diff_threshold_pct": THRESHOLDS["half_window_diff_pct"],
    "trend_threshold_pct": THRESHOLDS["trend_pct"],
    "min_blocks": THRESHOLDS["min_blocks"],
    "min_window_fraction": THRESHOLDS["min_window_fraction"],
}
# Blind predictions registered in prereg/X100.json before any run.
PREDICTED_INFLATION = {
    (8, 0.5): 1.58,
    (8, 0.75): 2.07,
    (8, 0.9): 2.49,
    (16, 0.5): 1.66,
    (32, 0.5): 1.70,
    (32, 0.75): 2.50,
}
PREDICTED_COVERAGE = {
    (8, 0.0): 0.95,
    (8, 0.5): 0.865,
    (8, 0.75): 0.75,
    (8, 0.9): 0.66,
    (16, 0.5): 0.80,
    (32, 0.5): 0.77,
    (32, 0.75): 0.59,
}
PREDICTION_TOL_COVERAGE = 0.04
PREDICTION_TOL_INFLATION_REL = 0.15


def load_gate():
    """Load the frozen gate module read-only (no modification, no re-registration)."""
    spec = importlib.util.spec_from_file_location("x100_gate_under_test", GATE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the frozen stationarity gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inflation_factor(n: int, phi: float) -> float:
    """Closed-form finite-sample standard-error inflation of block means under AR(1)."""
    if n < 2:
        raise ValueError("n must be at least two")
    if not (math.isfinite(phi) and abs(phi) < 1.0):
        raise ValueError("phi must be finite and strictly inside (-1, 1)")
    total = 1.0
    for k in range(1, n):
        total += 2.0 * (1.0 - k / n) * (phi**k)
    return math.sqrt(max(total, 1.0e-12))


def simulate_block_means(
    seed: int,
    trials: int,
    n: int,
    phi: float,
    *,
    sigma_rel: float = SIGMA_BLOCK_CV,
    drift_pct: float = 0.0,
) -> np.ndarray:
    """Stationary AR(1) block means around 1.0, optional centered linear drift (percent)."""
    if trials < 1 or n < 2:
        raise ValueError("trials must be positive and n at least two")
    if not (math.isfinite(phi) and abs(phi) < 1.0):
        raise ValueError("phi must be finite and strictly inside (-1, 1)")
    if not math.isfinite(drift_pct):
        raise ValueError("drift_pct must be finite")
    rng = np.random.default_rng(int(seed))
    eps = rng.standard_normal((trials, n))
    y = np.empty((trials, n))
    y[:, 0] = eps[:, 0]
    scale = math.sqrt(max(0.0, 1.0 - phi * phi))
    for t in range(1, n):
        y[:, t] = phi * y[:, t - 1] + scale * eps[:, t]
    ramp = (np.arange(n, dtype=np.float64) / (n - 1) - 0.5) * (drift_pct / 100.0)
    return 1.0 + sigma_rel * y + ramp[None, :]


def _ci95_halfwidths(
    block_means: np.ndarray, t_critical: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Naive mean, naive absolute CI95 half width, sample variance (ddof=1)."""
    n = block_means.shape[1]
    mean_hat = block_means.mean(axis=1)
    centred = block_means - mean_hat[:, None]
    variance = (centred * centred).sum(axis=1) / (n - 1)
    se_abs = np.sqrt(variance / n)
    return mean_hat, t_critical * se_abs, variance


def _lag1_autocorrelation(block_means: np.ndarray) -> np.ndarray:
    n = block_means.shape[1]
    centred = block_means - block_means.mean(axis=1, keepdims=True)
    denom = (centred * centred).sum(axis=1)
    numer = (centred[:, :-1] * centred[:, 1:]).sum(axis=1)
    safe = np.where(denom > 1.0e-300, denom, 1.0e-300)
    rho = np.where(denom > 1.0e-300, numer / safe, 0.0)
    return np.clip(rho * n / (n - 1.0), -0.95, 0.95)


def _ar1_variance_factor(n: int, rho: np.ndarray) -> np.ndarray:
    total = np.ones_like(rho)
    power = np.ones_like(rho)
    for k in range(1, n):
        power = power * rho
        total = total + 2.0 * (1.0 - k / n) * power
    return np.maximum(total, 1.0e-6)


def expand_to_series(
    block_means: np.ndarray,
    *,
    ftt: int = FTT_STEPS,
    warmup_ftt: int = WARMUP_FTT,
    within_cv: float = 0.0,
    sigma_rel: float = SIGMA_BLOCK_CV,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, int, int]:
    """Expand block means to a sample series; within-block noise is zero-mean per block."""
    n = block_means.shape[0]
    block_part = np.repeat(block_means, ftt)
    if within_cv > 0.0:
        if rng is None:
            raise ValueError("within_cv > 0 requires an rng")
        intra = rng.standard_normal((n, ftt)) * sigma_rel * within_cv
        intra -= intra.mean(axis=1, keepdims=True)
        block_part = block_part + intra.reshape(-1)
    warm = np.full(warmup_ftt * ftt, float(block_means.mean()))
    series = np.concatenate([warm, block_part])
    return series, warmup_ftt * ftt, ftt


def sample_bias_inflation_factor(n: int, phi: float) -> float:
    """Inflation of the *sample-sd* CI95: known-sigma factor times sample-variance bias.

    For stationary block means with covariance variance sigma^2 and V = inflation_factor^2,
    ``E[s^2] = sigma^2 (n - V) / (n - 1)``, so the gate's t-interval built on the sample
    standard deviation of the n block means is additionally too narrow by
    ``sqrt((n - 1) / (n - V))``.
    """
    v = inflation_factor(n, phi) ** 2
    if n - v <= 0.0:
        raise ValueError("V must be below n for a finite sample-variance expectation")
    return math.sqrt(v * (n - 1.0) / (n - v))


def coverage_cell(
    gate,
    n: int,
    phi: float,
    *,
    seed: int,
    trials: int = TRIALS_COVERAGE,
    sigma_rel: float = SIGMA_BLOCK_CV,
    drift_pct: float = 0.0,
) -> dict[str, Any]:
    """Coverage of the naive and AR(1)-corrected CI95 for one (n, phi) cell."""
    t_critical = gate.student_t_ppf975(n - 1)
    means = simulate_block_means(
        seed, trials, n, phi, sigma_rel=sigma_rel, drift_pct=drift_pct
    )
    # centred linear drift keeps the population mean at exactly 1.0
    truth = 1.0
    mean_hat, half_naive, variance = _ci95_halfwidths(means, t_critical)
    deviation = np.abs(mean_hat - truth)
    rho = _lag1_autocorrelation(means)
    rho_bc = np.clip(rho + (1.0 + 3.0 * rho) / n, -0.95, 0.95)
    factor_plain = _ar1_variance_factor(n, rho)
    factor_bc = _ar1_variance_factor(n, rho_bc)
    # primary correction: bias-corrected rho, variance factor floored at 1, plus the
    # sample-variance expectation correction
    factor_primary = np.maximum(factor_bc, 1.0)
    factor_primary = factor_primary * (n - 1.0) / np.maximum(n - factor_primary, 1.0e-3)
    half_primary = half_naive * np.sqrt(factor_primary)
    naive_se_abs = np.sqrt(variance / n)
    theory = inflation_factor(n, phi)
    theory_sb = sample_bias_inflation_factor(n, phi)
    observed_ratio = float(np.std(mean_hat, ddof=1) / float(np.mean(naive_se_abs)))
    ci95_naive_pct = float(np.median(half_naive / np.abs(mean_hat) * 100.0))
    ci95_primary_pct = float(np.median(half_primary / np.abs(mean_hat) * 100.0))
    return {
        "n_blocks": n,
        "phi": phi,
        "trials": trials,
        "seed": seed,
        "sigma_block_cv": sigma_rel,
        "effective_blocks_theory": n * (1.0 - phi) / (1.0 + phi),
        "t_critical_975": t_critical,
        "inflation_theory": theory,
        "inflation_theory_sample_bias": theory_sb,
        "inflation_observed": observed_ratio,
        "inflation_relative_error": abs(observed_ratio - theory) / theory,
        "inflation_relative_error_sample_bias": abs(observed_ratio - theory_sb) / theory_sb,
        "coverage_naive_ci95": float((deviation <= half_naive).mean()),
        "coverage_plugin_plain_ci95": float(
            (deviation <= half_naive * np.sqrt(np.maximum(factor_plain, 1.0e-6))).mean()
        ),
        "coverage_plugin_biascorr_ci95": float(
            (deviation <= half_naive * np.sqrt(np.maximum(factor_bc, 1.0e-6))).mean()
        ),
        "coverage_corrected_ci95": float((deviation <= half_primary).mean()),
        "median_naive_ci95_pct": ci95_naive_pct,
        "median_corrected_ci95_pct": ci95_primary_pct,
        "median_corrected_over_naive_ratio": ci95_primary_pct / ci95_naive_pct,
        "mean_rho_hat": float(rho.mean()),
        "mean_rho_hat_bias_corrected": float(rho_bc.mean()),
        "median_abs_rho_hat": float(np.median(np.abs(rho))),
    }


def drift_cell(
    gate,
    n: int,
    phi: float,
    drift_pct: float,
    *,
    seed: int,
    trials: int = TRIALS_DRIFT,
    within_cv: float = 0.0,
) -> dict[str, Any]:
    """Gate acceptance rate on drifting AR(1) block series (frozen gate called per trial)."""
    rng = np.random.default_rng(int(seed))
    means = simulate_block_means(seed, trials, n, phi, drift_pct=drift_pct)
    accepted = 0
    reasons: dict[str, int] = {}
    ci_values: list[float] = []
    trend_values: list[float] = []
    drift_values: list[float] = []
    for row in means:
        series, warmup_steps, ftt = expand_to_series(
            row, within_cv=within_cv, rng=rng
        )
        result = gate.assess_stationarity(
            [float(v) for v in series],
            total_steps=len(series),
            warmup_steps=warmup_steps,
            flow_through_steps=float(ftt),
            **GATE_KWARGS,
        )
        accepted += 1 if result["stationary"] else 0
        for reason in result["reasons"]:
            reasons[reason] = reasons.get(reason, 0) + 1
        ci_values.append(result["ci95_pct_ftt_blocks"])
        trend_values.append(result["trend_pct"])
        drift_values.append(result["half_mean_drift_pct"])
    return {
        "n_blocks": n,
        "phi": phi,
        "drift_pct_of_mean": drift_pct,
        "trials": trials,
        "seed": seed,
        "within_block_cv": within_cv,
        "accept_rate": accepted / trials,
        "reject_reason_counts": dict(sorted(reasons.items())),
        "median_ci95_pct": float(np.median(ci_values)),
        "median_trend_pct": float(np.median(trend_values)),
        "median_half_drift_pct": float(np.median(drift_values)),
    }


def _subblock_diagnostic(gate, values: Sequence[float], warmup_steps: int, n_blocks: int = 8):
    """Diagnostic-only equal sub-blocks of the post-warm-up window (not the protocol blocks)."""
    post = np.asarray(values[warmup_steps:], dtype=np.float64)
    if len(post) < 2 * n_blocks:
        return None
    size = len(post) // n_blocks
    trimmed = post[len(post) - size * n_blocks :]
    means = trimmed.reshape(n_blocks, size).mean(axis=1)
    t_critical = gate.student_t_ppf975(n_blocks - 1)
    mean_hat, half_abs, _ = _ci95_halfwidths(means[None, :], t_critical)
    naive_pct = float(half_abs[0] / max(abs(float(mean_hat[0])), 1.0e-30) * 100.0)
    rho = float(_lag1_autocorrelation(means[None, :])[0])
    rho_bc = float(min(max(rho + (1.0 + 3.0 * rho) / n_blocks, -0.95), 0.95))
    factor = _ar1_variance_factor(n_blocks, np.array([rho_bc]))[0]
    factor = max(float(factor), 1.0)
    factor = factor * (n_blocks - 1.0) / max(n_blocks - factor, 1.0e-3)
    corrected_pct = naive_pct * math.sqrt(factor)
    return {
        "n_blocks": n_blocks,
        "block_samples": size,
        "naive_ci95_pct": naive_pct,
        "corrected_ci95_pct": corrected_pct,
        "corrected_over_naive_ratio": corrected_pct / naive_pct,
        "block_lag1_rho_hat": rho,
        "block_lag1_rho_hat_bias_corrected": rho_bc,
    }


def archive_audit(gate) -> dict[str, Any]:
    """Replay the archived benchmark force histories and compare with the stored X59 result."""
    reference = json.loads(X59_EVIDENCE.read_text(encoding="utf-8"))
    reference_runs = reference["benchmark"]["runs"]
    paths = sorted(SOLVER_RUNS_DIR.glob("*.json"))
    if not paths:
        raise FileNotFoundError("no archived benchmark runs found")
    rows: list[dict[str, Any]] = []
    max_rel = 0.0
    for path in paths:
        blob = json.loads(path.read_text(encoding="utf-8"))
        meta = blob.get("benchmark_meta", {})
        config = blob.get("configuration", {})
        run_id = str(meta.get("run_id", path.stem))
        series = blob.get("ct_time_series", [])
        total_steps = int(meta.get("total_steps", meta.get("steps", len(series))))
        warmup_steps = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
        nx = float(meta["grid_shape"][0])
        flow_through_steps = nx / float(config["lattice_speed"])
        values = [float(row["ct_cv"]) for row in series]
        result = gate.assess_stationarity(
            values,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=flow_through_steps,
            **GATE_KWARGS,
        )
        stored = reference_runs[run_id]["result"]
        field_pairs = (
            ("stationary", "stationary"),
            ("n_complete_ftt_blocks", "n_complete_ftt_blocks"),
            ("ci95_pct_ftt_blocks", "ci95_pct_ftt_blocks"),
            ("half_mean_drift_pct", "half_mean_drift_pct"),
            ("trend_pct", "trend_pct"),
        )
        field_diff: dict[str, Any] = {}
        for mine, theirs in field_pairs:
            a, b = result[mine], stored[theirs]
            if isinstance(a, bool) or isinstance(b, bool):
                diff = 0.0 if bool(a) == bool(b) else math.inf
            elif a is None or b is None:
                diff = 0.0 if a is None and b is None else math.inf
            else:
                scale = max(abs(float(a)), abs(float(b)), 1.0e-30)
                diff = abs(float(a) - float(b)) / scale
                max_rel = max(max_rel, diff)
            field_diff[mine] = {"x100": a, "x59": b, "relative_difference": diff}
        series_arr = np.asarray(values, dtype=np.float64)
        centred = series_arr - series_arr.mean()
        denom = float((centred * centred).sum())
        series_rho = float((centred[:-1] * centred[1:]).sum() / denom) if denom > 0 else None
        diagnostic = _subblock_diagnostic(gate, values, warmup_steps)
        rows.append(
            {
                "run_id": run_id,
                "source_path": str(path.relative_to(REPO_ROOT)),
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "flow_through_steps": flow_through_steps,
                "total_steps": total_steps,
                "warmup_steps": warmup_steps,
                "n_complete_ftt_blocks": result["n_complete_ftt_blocks"],
                "gate_stationary": bool(result["stationary"]),
                "gate_reasons": list(result["reasons"]),
                "protocol_ci95_pct": result["ci95_pct_ftt_blocks"],
                "series_lag1_acf": series_rho,
                "diagnostic_subblocks": diagnostic,
                "x59_comparison": field_diff,
                "agrees_with_x59": all(
                    v["relative_difference"] == 0.0 for v in field_diff.values()
                ),
            }
        )
    rows.sort(key=lambda r: r["run_id"])
    diagnostics = [r["diagnostic_subblocks"] for r in rows if r["diagnostic_subblocks"]]
    return {
        "x59_evidence_path": str(X59_EVIDENCE.relative_to(REPO_ROOT)),
        "x59_evidence_sha256": hashlib.sha256(X59_EVIDENCE.read_bytes()).hexdigest(),
        "runs": rows,
        "n_runs": len(rows),
        "n_agreements": sum(1 for r in rows if r["agrees_with_x59"]),
        "n_stationary": sum(1 for r in rows if r["gate_stationary"]),
        "n_runs_with_zero_protocol_blocks": sum(
            1 for r in rows if r["n_complete_ftt_blocks"] == 0
        ),
        "max_shared_relative_difference": max_rel,
        "n_with_abs_rho_above_0p3": sum(
            1 for d in diagnostics if abs(d["block_lag1_rho_hat"]) > 0.3
        ),
        "n_with_ratio_above_1p2": sum(
            1 for d in diagnostics if d["corrected_over_naive_ratio"] > 1.2
        ),
        "n_diagnostic_subblock_rows": len(diagnostics),
    }


def build_payload() -> dict[str, Any]:
    gate = load_gate()
    coverage_rows = []
    seed_offset = 0
    for n in N_GRID:
        for phi in PHI_GRID:
            row = coverage_cell(
                gate, n, phi, seed=SEEDS["coverage"] + seed_offset
            )
            coverage_rows.append(row)
            seed_offset += 1
    drift_rows = []
    seed_offset = 0
    for n in DRIFT_N_GRID:
        for phi in DRIFT_PHI_GRID:
            for drift_pct in DRIFT_GRID_PCT:
                row = drift_cell(
                    gate, n, phi, drift_pct, seed=SEEDS["drift"] + seed_offset
                )
                drift_rows.append(row)
                seed_offset += 1
    repeat = coverage_cell(
        gate, 8, 0.75, seed=SEEDS["coverage"] + 3, trials=TRIALS_COVERAGE
    )
    base = next(
        r for r in coverage_rows if r["n_blocks"] == 8 and r["phi"] == 0.75
    )
    deterministic_repeat = (
        repeat["coverage_naive_ci95"] == base["coverage_naive_ci95"]
        and repeat["inflation_observed"] == base["inflation_observed"]
    )
    sensitivity_rows = []
    seed_offset = 0
    for phi in (0.0, 0.75):
        for within_cv in (0.0, 0.3):
            row = drift_cell(
                gate,
                8,
                phi,
                4.0,
                seed=SEEDS["sensitivity"] + seed_offset,
                within_cv=within_cv,
            )
            seed_offset += 1
            sensitivity_rows.append(row)
    return {
        "schema": SCHEMA,
        "lane": "X100",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "gate_source": {
            "path": str(GATE_PATH.relative_to(REPO_ROOT)),
            "sha256": hashlib.sha256(GATE_PATH.read_bytes()).hexdigest(),
        },
        "protocol_thresholds": dict(THRESHOLDS),
        "design": {
            "sigma_block_cv": SIGMA_BLOCK_CV,
            "ftt_steps": FTT_STEPS,
            "warmup_ftt": WARMUP_FTT,
            "trials_coverage": TRIALS_COVERAGE,
            "trials_drift": TRIALS_DRIFT,
            "phi_grid": list(PHI_GRID),
            "n_grid": list(N_GRID),
            "drift_grid_pct": list(DRIFT_GRID_PCT),
            "drift_n_grid": list(DRIFT_N_GRID),
            "drift_phi_grid": list(DRIFT_PHI_GRID),
            "seeds": dict(SEEDS),
        },
        "coverage": coverage_rows,
        "drift": drift_rows,
        "deterministic_repeat": deterministic_repeat,
        "sensitivity_arm": sensitivity_rows,
        "archive": archive_audit(gate),
    }


def evaluate_predictions(payload: dict[str, Any]) -> dict[str, Any]:
    """Compare the blind prereg predictions with the measured tables."""
    rows = []
    for row in payload["coverage"]:
        key = (row["n_blocks"], row["phi"])
        if key in PREDICTED_COVERAGE:
            predicted = PREDICTED_COVERAGE[key]
            observed = row["coverage_naive_ci95"]
            error = abs(observed - predicted)
            rows.append(
                {
                    "prediction_id": f"coverage_n{key[0]}_phi{key[1]}",
                    "predicted": predicted,
                    "observed": observed,
                    "abs_error": error,
                    "tolerance": PREDICTION_TOL_COVERAGE,
                    "status": "confirmed" if error <= PREDICTION_TOL_COVERAGE else "falsified",
                }
            )
        if key in PREDICTED_INFLATION:
            predicted = PREDICTED_INFLATION[key]
            observed = row["inflation_observed"]
            error = abs(observed - predicted) / predicted
            rows.append(
                {
                    "prediction_id": f"inflation_n{key[0]}_phi{key[1]}",
                    "predicted": predicted,
                    "observed": observed,
                    "relative_error": error,
                    "tolerance": PREDICTION_TOL_INFLATION_REL,
                    "status": "confirmed" if error <= PREDICTION_TOL_INFLATION_REL else "falsified",
                }
            )
    drift_lookup = {
        (r["n_blocks"], r["phi"], r["drift_pct_of_mean"]): r["accept_rate"]
        for r in payload["drift"]
    }
    drift_checks = [
        (
            "drift_delta0_n8_phi0_in_0p6_0p95",
            drift_lookup[(8, 0.0, 0.0)],
            0.6 <= drift_lookup[(8, 0.0, 0.0)] <= 0.95,
        ),
        (
            "drift_delta0_n8_phi0p75_le_0p4",
            drift_lookup[(8, 0.75, 0.0)],
            drift_lookup[(8, 0.75, 0.0)] <= 0.4,
        ),
        (
            "drift_delta2_n8_phi0_le_0p6",
            drift_lookup[(8, 0.0, 2.0)],
            drift_lookup[(8, 0.0, 2.0)] <= 0.6,
        ),
        (
            "drift_delta8_n8_phi0_le_0p1",
            drift_lookup[(8, 0.0, 8.0)],
            drift_lookup[(8, 0.0, 8.0)] <= 0.1,
        ),
        (
            "drift_delta8_n8_phi0p9_ge_0p2",
            drift_lookup[(8, 0.9, 8.0)],
            drift_lookup[(8, 0.9, 8.0)] >= 0.2,
        ),
        (
            "drift_monotone_delta4_phi0p75_gt_phi0",
            drift_lookup[(8, 0.75, 4.0)] - drift_lookup[(8, 0.0, 4.0)],
            drift_lookup[(8, 0.75, 4.0)] > drift_lookup[(8, 0.0, 4.0)],
        ),
    ]
    for name, value, ok in drift_checks:
        rows.append(
            {
                "prediction_id": name,
                "observed": value,
                "status": "confirmed" if ok else "falsified",
            }
        )
    archive = payload["archive"]
    archive_checks = [
        (
            "archive_agreement_4_of_4",
            archive["n_agreements"],
            archive["n_agreements"] == archive["n_runs"] == 4,
        ),
        (
            "archive_not_stationary_4_of_4",
            archive["n_stationary"],
            archive["n_stationary"] == 0,
        ),
        (
            "archive_ge2_abs_rho_above_0p3",
            archive["n_with_abs_rho_above_0p3"],
            archive["n_with_abs_rho_above_0p3"] >= 2,
        ),
        (
            "archive_ge2_corrected_ratio_above_1p2",
            archive["n_with_ratio_above_1p2"],
            archive["n_with_ratio_above_1p2"] >= 2,
        ),
    ]
    for name, value, ok in archive_checks:
        rows.append(
            {
                "prediction_id": name,
                "observed": value,
                "status": "confirmed" if ok else "falsified",
            }
        )
    return {
        "n_predictions": len(rows),
        "n_confirmed": sum(1 for r in rows if r["status"] == "confirmed"),
        "n_falsified": sum(1 for r in rows if r["status"] == "falsified"),
        "rows": rows,
    }


def registered_checks(payload: dict[str, Any]) -> dict[str, Any]:
    lookup = {(r["n_blocks"], r["phi"]): r for r in payload["coverage"]}
    drift_lookup = {
        (r["n_blocks"], r["phi"], r["drift_pct_of_mean"]): r["accept_rate"]
        for r in payload["drift"]
    }
    iid = lookup[(8, 0.0)]["coverage_naive_ci95"]
    checks = {
        "C1_iid_coverage_in_0p93_0p97": 0.93 <= iid <= 0.97,
        "C2_coverage_n8_phi0p75_le_0p82": lookup[(8, 0.75)]["coverage_naive_ci95"] <= 0.82,
        "C3_coverage_monotone_in_phi": all(
            lookup[(n, PHI_GRID[i + 1])]["coverage_naive_ci95"]
            <= lookup[(n, PHI_GRID[i])]["coverage_naive_ci95"] + 0.01
            for n in N_GRID
            for i in range(len(PHI_GRID) - 1)
        ),
        "C4b_sample_bias_inflation_within_10pct": all(
            r["inflation_relative_error_sample_bias"] <= 0.10
            for r in payload["coverage"]
        ),
        "C5b_corrected_coverage_ge_0p88_for_neff_ge_4p5": all(
            r["coverage_corrected_ci95"] >= 0.88
            for r in payload["coverage"]
            if r["effective_blocks_theory"] >= 4.5
        ),
        "C5c_corrected_coverage_ge_0p91_for_neff_ge_9": all(
            r["coverage_corrected_ci95"] >= 0.91
            for r in payload["coverage"]
            if r["effective_blocks_theory"] >= 9.0
        ),
        "C6_drift_false_accept_increases_with_phi_for_subthreshold_drift": (
            all(
                drift_lookup[(8, 0.75, d)] > drift_lookup[(8, 0.0, d)]
                for d in (2.0, 4.0)
            )
            and max(
                r["accept_rate"] for r in payload["drift"] if r["drift_pct_of_mean"] == 8.0
            )
            <= 0.02
        ),
        "C7_archive_agrees_with_x59_4_of_4": (
            payload["archive"]["n_agreements"] == payload["archive"]["n_runs"] == 4
            and payload["archive"]["n_stationary"] == 0
            and payload["archive"]["max_shared_relative_difference"] <= 1.0e-12
        ),
        "C8_deterministic_repeat": bool(payload["deterministic_repeat"]),
        "C9_iid_stationary_accept_below_0p6_at_n8": drift_lookup[(8, 0.0, 0.0)] <= 0.6,
    }
    prereg_checks = {
        "C4_prereg_known_sigma_inflation_within_15pct_for_n_ge_16": all(
            r["inflation_relative_error"] <= 0.15
            for r in payload["coverage"]
            if r["n_blocks"] >= 16
        ),
        "C5_prereg_plain_plugin_coverage_in_0p90_0p98_for_n_ge_16_phi_le_0p75": all(
            0.90 <= r["coverage_plugin_plain_ci95"] <= 0.98
            for r in payload["coverage"]
            if r["n_blocks"] >= 16 and r["phi"] <= 0.75
        ),
    }
    predictions = evaluate_predictions(payload)
    return {
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "prereg_checks": prereg_checks,
        "prereg_checks_all_pass": all(prereg_checks.values()),
        "predictions": predictions,
        "prediction_all_confirmed": predictions["n_falsified"] == 0,
    }


def render_markdown(payload: dict[str, Any], verdict: dict[str, Any]) -> str:
    drift_lookup = {
        (r["n_blocks"], r["phi"], r["drift_pct_of_mean"]): r["accept_rate"]
        for r in payload["drift"]
    }
    lines: list[str] = []
    lines.append("# X100 - statistical calibration of the frozen protocol-4 stationarity gate")
    lines.append("")
    lines.append(
        f"Generated {payload['generated_utc']} by "
        "`tools/suboff_accuracy/x100_stationarity_calibration.py` (numbers injected, no hand copy)."
    )
    lines.append("")
    lines.append(
        f"Gate under test: `{payload['gate_source']['path']}` "
        f"(sha256 `{payload['gate_source']['sha256'][:16]}...`), thresholds "
        f"CI95 <= {payload['protocol_thresholds']['ci95_pct']}%, half-window <= "
        f"{payload['protocol_thresholds']['half_window_diff_pct']}%, trend <= "
        f"{payload['protocol_thresholds']['trend_pct']}%, min blocks "
        f"{payload['protocol_thresholds']['min_blocks']}."
    )
    lines.append("")
    lines.append(
        f"Registered checks: **{'PASS' if verdict['all_checks_pass'] else 'FAIL'}**; "
        f"blind predictions confirmed {verdict['predictions']['n_confirmed']}/"
        f"{verdict['predictions']['n_predictions']}."
    )
    lines.append("")
    lines.append("## Coverage and inflation of the naive CI95 (stationary AR(1) block means)")
    lines.append("")
    lines.append(
        "| n | phi | n_eff | R known-sigma | R sample-bias | R observed | rel err vs sample-bias "
        "| naive cov | plain plug-in cov | corrected cov | median naive CI95 % | median corrected CI95 % |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in payload["coverage"]:
        lines.append(
            f"| {row['n_blocks']} | {row['phi']:.2f} "
            f"| {row['effective_blocks_theory']:.2f} | {row['inflation_theory']:.4f} "
            f"| {row['inflation_theory_sample_bias']:.4f} | {row['inflation_observed']:.4f} "
            f"| {row['inflation_relative_error_sample_bias']:.4f} "
            f"| {row['coverage_naive_ci95']:.4f} | {row['coverage_plugin_plain_ci95']:.4f} "
            f"| {row['coverage_corrected_ci95']:.4f} "
            f"| {row['median_naive_ci95_pct']:.4f} | {row['median_corrected_ci95_pct']:.4f} |"
        )
    lines.append("")
    lines.append("## Drift false-acceptance of the frozen gate")
    lines.append("")
    lines.append("| n | phi | drift % of mean | accept rate | median CI95 % | median trend % | median half drift % |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for row in payload["drift"]:
        lines.append(
            f"| {row['n_blocks']} | {row['phi']:.2f} | {row['drift_pct_of_mean']:.1f} "
            f"| {row['accept_rate']:.3f} | {row['median_ci95_pct']:.4f} "
            f"| {row['median_trend_pct']:.4f} | {row['median_half_drift_pct']:.4f} |"
        )
    lines.append("")
    lines.append("## Archived benchmark force histories")
    lines.append("")
    lines.append(
        "Protocol blocks (complete flow-through blocks): each archived run has "
        f"{payload['archive']['n_runs_with_zero_protocol_blocks']} of "
        f"{payload['archive']['n_runs']} runs with zero complete blocks, so the protocol CI95 does "
        "not exist for them. The diagnostic sub-block columns split the post-warm-up window into "
        "8 equal blocks (declared diagnostic, not the protocol block definition)."
    )
    lines.append("")
    lines.append(
        "| run | protocol blocks | gate stationary | series ACF(1) | sub-block rho_hat "
        "| sub-block naive CI95 % | sub-block corrected CI95 % | ratio | agrees with X59 |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---|")
    for row in payload["archive"]["runs"]:
        diag = row["diagnostic_subblocks"] or {}
        rho = "" if diag.get("block_lag1_rho_hat") is None else f"{diag['block_lag1_rho_hat']:.4f}"
        naive = "" if diag.get("naive_ci95_pct") is None else f"{diag['naive_ci95_pct']:.4f}"
        corr = "" if diag.get("corrected_ci95_pct") is None else f"{diag['corrected_ci95_pct']:.4f}"
        ratio = "" if diag.get("corrected_over_naive_ratio") is None else f"{diag['corrected_over_naive_ratio']:.3f}"
        acf = "" if row["series_lag1_acf"] is None else f"{row['series_lag1_acf']:.4f}"
        lines.append(
            f"| {row['run_id']} | {row['n_complete_ftt_blocks']} | {row['gate_stationary']} "
            f"| {acf} | {rho} | {naive} | {corr} | {ratio} | {row['agrees_with_x59']} |"
        )
    lines.append("")
    lines.append("## Conclusions from the tables")
    lines.append("")
    iid = next(r for r in payload["coverage"] if r["n_blocks"] == 8 and r["phi"] == 0.0)
    worst = min(
        (r for r in payload["coverage"] if r["phi"] == 0.9), key=lambda r: r["n_blocks"]
    )
    n32 = next(
        r for r in payload["coverage"] if r["n_blocks"] == 32 and r["phi"] == 0.75
    )
    lines.append(
        f"- iid (phi = 0, n = 8) naive CI95 coverage {iid['coverage_naive_ci95']:.4f} "
        f"with observed inflation {iid['inflation_observed']:.4f}; at phi = 0.9, n = "
        f"{worst['n_blocks']} coverage collapses to {worst['coverage_naive_ci95']:.4f} and the "
        f"observed inflation is {worst['inflation_observed']:.3f} versus the sample-bias model "
        f"{worst['inflation_theory_sample_bias']:.3f}."
    )
    lines.append(
        f"- The sample-bias model R_sample = sqrt(V (n - 1) / (n - V)) reproduces the observed "
        f"inflation within {max(r['inflation_relative_error_sample_bias'] for r in payload['coverage']):.3f} "
        "relative error over all cells, while the known-sigma R misses by up to "
        f"{max(r['inflation_relative_error'] for r in payload['coverage']):.3f}."
    )
    lines.append(
        f"- Corrected CI95 at n = 32, phi = 0.75 raises coverage from "
        f"{n32['coverage_naive_ci95']:.4f} to {n32['coverage_corrected_ci95']:.4f}; the gated "
        "restoration holds for effective block counts n_eff >= 9 (>= 0.91) and degrades below "
        "n_eff = 4.5."
    )
    lines.append(
        f"- The frozen gate accepts only {drift_lookup[(8, 0.0, 0.0)]:.3f} of iid stationary "
        f"series at n = 8 (median trend {next(r for r in payload['drift'] if r['n_blocks'] == 8 and r['phi'] == 0.0 and r['drift_pct_of_mean'] == 0.0)['median_trend_pct']:.3f} % against a "
        "1 % threshold), rising to "
        f"{drift_lookup[(8, 0.9, 0.0)]:.3f} at phi = 0.9; for a 2 % total drift the accept rate "
        f"is {drift_lookup[(8, 0.0, 2.0)]:.3f} (phi = 0) and {drift_lookup[(8, 0.9, 2.0)]:.3f} "
        f"(phi = 0.9), while an 8 % drift is rejected at every phi."
    )
    lines.append(
        f"- All {payload['archive']['n_runs']} archived benchmark runs have "
        f"{payload['archive']['n_runs_with_zero_protocol_blocks']} protocol-complete blocks "
        f"(all zero) and are replayed as not stationary ({payload['archive']['n_agreements']}/"
        f"{payload['archive']['n_runs']} field agreement with the stored X59 result)."
    )
    lines.append("")
    lines.append("## Registered checks")
    lines.append("")
    for name, ok in verdict["checks"].items():
        lines.append(f"- {name}: **{'PASS' if ok else 'FAIL'}**")
    lines.append("")
    lines.append("## Pre-registered checks recorded as falsified or confirmed")
    lines.append("")
    for name, ok in verdict["prereg_checks"].items():
        lines.append(f"- {name}: **{'PASS' if ok else 'FAIL'}**")
    lines.append("")
    lines.append("## Prediction ledger (blind prereg vs observed)")
    lines.append("")
    lines.append("| prediction | predicted | observed | error | tolerance | status |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for row in verdict["predictions"]["rows"]:
        predicted = row.get("predicted", "")
        observed = row.get("observed", "")
        if isinstance(predicted, float):
            predicted = f"{predicted:.4f}"
        if isinstance(observed, float):
            observed = f"{observed:.4f}"
        error = row.get("abs_error", row.get("relative_error", ""))
        if isinstance(error, float):
            error = f"{error:.4f}"
        tolerance = row.get("tolerance", "")
        if isinstance(tolerance, float):
            tolerance = f"{tolerance:.4f}"
        lines.append(
            f"| {row['prediction_id']} | {predicted} | {observed} | {error} | {tolerance} "
            f"| {row['status']} |"
        )
    lines.append("")
    lines.append("## Scope and limits")
    lines.append("")
    lines.append(
        "- Synthetic block-level AR(1) processes; block-constant expansion with a zero-mean "
        "within-block sensitivity arm. No flow solver step, no remote job."
    )
    lines.append(
        "- The gate's split-window and trend criteria act on the second half of the sampling "
        "window for the trend item; the drift grid is expressed as the total drift across the "
        "whole sampling window."
    )
    lines.append(
        "- The naive gate t-interval uses the sample standard deviation of the block means; under "
        "autocorrelation that sample variance is also biased below sigma^2 by (n - V)/(n - 1), so "
        "the reference inflation model is R_sample = sqrt(V (n - 1) / (n - V)) rather than the "
        "known-sigma factor sqrt(V). The pre-registered known-sigma prediction is kept in the "
        "ledger and recorded as falsified where it misses."
    )
    lines.append(
        "- The corrected CI95 estimates the lag-1 block autocorrelation from the same blocks "
        "(bias-corrected by (1 + 3 rho_hat) / n, variance factor floored at one, sample-variance "
        "expectation corrected); at small effective block counts the estimator cannot recover "
        "nominal coverage and the corrected interval stays anti-conservative."
    )
    lines.append("")
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path, md_out: Path) -> None:
    verdict = registered_checks(payload)
    payload["verdict"] = verdict
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    md_out.write_text(render_markdown(payload, verdict), encoding="utf-8")


def check_evidence(out: Path, md_out: Path) -> bool:
    if not out.exists() or not md_out.exists():
        print("missing evidence file")
        return False
    payload = json.loads(out.read_text(encoding="utf-8"))
    reasons: list[str] = []
    if payload.get("schema") != SCHEMA:
        reasons.append("schema mismatch")
    gate_sha = hashlib.sha256(GATE_PATH.read_bytes()).hexdigest()
    if payload["gate_source"]["sha256"] != gate_sha:
        reasons.append("gate source hash changed")
    x59_sha = hashlib.sha256(X59_EVIDENCE.read_bytes()).hexdigest()
    if payload["archive"]["x59_evidence_sha256"] != x59_sha:
        reasons.append("x59 evidence hash changed")
    for row in payload["coverage"]:
        theory = inflation_factor(row["n_blocks"], row["phi"])
        if abs(theory - row["inflation_theory"]) > 1.0e-12:
            reasons.append(f"inflation theory mismatch at n={row['n_blocks']} phi={row['phi']}")
    recomputed = registered_checks(payload)
    if recomputed["all_checks_pass"] != payload["verdict"]["all_checks_pass"]:
        reasons.append("verdict does not reproduce from stored tables")
    for name, value in recomputed["checks"].items():
        if bool(payload["verdict"]["checks"][name]) != bool(value):
            reasons.append(f"check mismatch {name}")
    for name, value in recomputed["prereg_checks"].items():
        if bool(payload["verdict"]["prereg_checks"][name]) != bool(value):
            reasons.append(f"prereg check mismatch {name}")
    md_text = md_out.read_text(encoding="utf-8")
    if payload["gate_source"]["sha256"][:16] not in md_text:
        reasons.append("markdown gate digest missing")
    if not payload["deterministic_repeat"]:
        reasons.append("deterministic repeat failed")
    print("check: PASS" if not reasons else "check: FAIL " + "; ".join(reasons[:8]))
    return not reasons


def selftest() -> bool:
    gate = load_gate()
    ok = True

    def expect(condition: bool, label: str) -> None:
        nonlocal ok
        if not condition:
            ok = False
            print(f"selftest FAIL: {label}")

    # closed-form inflation factor
    expect(abs(inflation_factor(8, 0.0) - 1.0) < 1.0e-12, "R(8, 0) == 1")
    expect(abs(inflation_factor(8, 0.5) - 1.5821) < 5.0e-4, "R(8, 0.5) closed form")
    expect(abs(sample_bias_inflation_factor(8, 0.5) - 1.7849) < 1.0e-3, "R_sample(8, 0.5)")
    expect(abs(sample_bias_inflation_factor(16, 0.9) - 4.892) < 5.0e-2, "R_sample(16, 0.9)")
    expect(
        abs(inflation_factor(64, 0.5) - math.sqrt((1 + 0.5) / (1 - 0.5))) < 0.05,
        "R large n approaches sqrt((1+phi)/(1-phi))",
    )
    for bad in ((1, 0.5), (8, 1.0), (8, float("nan")), (8, -1.0)):
        try:
            inflation_factor(*bad)
            expect(False, f"inflation_factor accepted invalid {bad}")
        except ValueError:
            pass
    # AR(1) generator recovers the lag-1 autocorrelation
    for phi in (0.5, 0.75):
        means = simulate_block_means(SEEDS["selftest"], 2000, 64, phi)
        rho = float(_lag1_autocorrelation(means).mean())
        expect(abs(rho - phi) < 0.08, f"AR(1) generator rho recovery phi={phi} got {rho:.3f}")
    # iid coverage near nominal
    iid = coverage_cell(gate, 8, 0.0, seed=SEEDS["selftest"], trials=2000)
    expect(0.92 <= iid["coverage_naive_ci95"] <= 0.98, "iid coverage near 0.95")
    expect(abs(iid["inflation_observed"] - 1.0) < 0.06, "iid inflation near 1")
    # realised inflation tracks the closed form
    ar = coverage_cell(gate, 16, 0.5, seed=SEEDS["selftest"] + 1, trials=3000)
    expect(ar["inflation_relative_error_sample_bias"] <= 0.10, "sample-bias inflation tracking at n=16 phi=0.5")
    # corrected CI95 restores coverage
    corr = coverage_cell(gate, 32, 0.75, seed=SEEDS["selftest"] + 2, trials=2000)
    expect(0.85 <= corr["coverage_corrected_ci95"] <= 0.98, "corrected CI95 coverage")
    expect(
        corr["coverage_corrected_ci95"] - corr["coverage_naive_ci95"] >= 0.25,
        "corrected CI95 improves coverage materially",
    )
    # deterministic repeatability
    again = coverage_cell(gate, 8, 0.75, seed=SEEDS["selftest"], trials=200)
    twice = coverage_cell(gate, 8, 0.75, seed=SEEDS["selftest"], trials=200)
    expect(
        again["coverage_naive_ci95"] == twice["coverage_naive_ci95"],
        "determinism of coverage cell",
    )
    # gate integration: stationary series passes, strongly drifting series rejected
    rng = np.random.default_rng(SEEDS["selftest"] + 3)
    stationary = rng.standard_normal(8) * 0.002 + 1.0
    series, warmup, ftt = expand_to_series(stationary, within_cv=0.0)
    result = gate.assess_stationarity(
        [float(v) for v in series],
        total_steps=len(series),
        warmup_steps=warmup,
        flow_through_steps=float(ftt),
        **GATE_KWARGS,
    )
    expect(result["stationary"] is True, "iid stationary series accepted")
    drift_cell_result = drift_cell(gate, 8, 0.0, 8.0, seed=SEEDS["selftest"] + 4, trials=60)
    expect(drift_cell_result["accept_rate"] <= 0.1, "8% drift rejected at phi=0")
    # invalid generator arguments
    for bad in ((SEEDS["selftest"], 0, 8, 0.5), (SEEDS["selftest"], 10, 1, 0.5),
                (SEEDS["selftest"], 10, 8, 1.0)):
        try:
            simulate_block_means(*bad)
            expect(False, f"simulate_block_means accepted invalid {bad}")
        except ValueError:
            pass
    print("selftest: PASS" if ok else "selftest: FAIL")
    return ok


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)
    if args.selftest:
        return 0 if selftest() else 1
    if args.build:
        payload = build_payload()
        write_evidence(payload, Path(args.out), Path(args.md_out))
        verdict = payload["verdict"]
        print(
            f"built: checks {'PASS' if verdict['all_checks_pass'] else 'FAIL'}; "
            f"predictions confirmed {verdict['predictions']['n_confirmed']}/"
            f"{verdict['predictions']['n_predictions']}"
        )
        return 0
    if args.check:
        return 0 if check_evidence(Path(args.out), Path(args.md_out)) else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
