#!/usr/bin/env python3
"""X82 - uncertainty-aware audit of SUBOFF drag sensitivities.

The module replays the archived X56 dense force histories.  It does not run a
flow solver.  Point elasticities are recomputed from the raw histories and then
paired circular moving-block bootstrap distributions are formed for the two
multi-sample tail windows.  All source runs are non-stationary start-up
transients, so every elasticity is diagnostic rather than a valid C_T.

Usage:
    python3 tools/suboff_accuracy/x82_uncertainty_sensitivity.py
    python3 tools/suboff_accuracy/x82_uncertainty_sensitivity.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X56_sensitivity_robustness.json"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X82_uncertainty_sensitivity.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X82_uncertainty_sensitivity.md"

SCHEMA = "suboff-accuracy/x82-uncertainty-sensitivity/v1"
SOURCE_SCHEMA = "suboff-acc/x56-sensitivity-robustness/v1"
PARAMS = (
    "u_in",
    "re",
    "eps",
    "r_over_l",
    "l_over_d_mult",
    "nose_len_mult",
    "stern_len_mult",
)
WINDOWS = ("last1", "tail20", "tail50")
TAIL_WINDOWS = ("tail20", "tail50")
LENGTHS = (12, 20)
H_VALUES = (0.01, 0.05, 0.1)
BLOCK_LENGTHS = (3, 5, 10)
BOOTSTRAP_REPLICATES = 2000
SEED = 20261229


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return float(math.fsum(float(value) for value in values) / len(values))


def window_indices(n_samples: int, window: str) -> slice:
    """Return the same tail-window convention used by X56."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if window == "last1":
        count = 1
    elif window == "tail20":
        count = max(1, n_samples // 5)
    elif window == "tail50":
        count = max(1, n_samples // 2)
    else:
        raise ValueError(f"unknown window: {window}")
    return slice(n_samples - count, n_samples)


def window_mean(values: Sequence[float], window: str) -> float:
    return _mean(values[window_indices(len(values), window)])


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_float(value: Any, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _relative_difference(observed: float, expected: float) -> float:
    scale = max(abs(expected), 1.0e-15)
    return abs(observed - expected) / scale


def load_source(path: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    """Load and validate the archived X56 evidence."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("schema") != SOURCE_SCHEMA:
        raise ValueError("unexpected X56 source schema")
    runs = obj.get("runs")
    elasticities = obj.get("elasticities")
    design = obj.get("design")
    if not isinstance(runs, dict) or len(runs) != 100:
        raise ValueError("X56 source must contain exactly 100 runs")
    if not isinstance(elasticities, list) or len(elasticities) != 126:
        raise ValueError("X56 source must contain exactly 126 elasticities")
    if not isinstance(design, dict):
        raise ValueError("X56 source is missing design metadata")
    if tuple(design.get("params", ())) != PARAMS:
        raise ValueError("X56 parameter order differs from the frozen audit")
    if tuple(design.get("windows", ())) != WINDOWS:
        raise ValueError("X56 window order differs from the frozen audit")
    return obj


def run_tag(length: int, param: str, h_rel: float, sign: int, repeat: int = 0) -> str:
    if length not in LENGTHS:
        raise ValueError("unsupported hull length")
    if param not in PARAMS:
        raise ValueError("unknown parameter")
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or +1")
    return f"L{length}_{param}_h{h_rel:g}_s{sign:+d}_r{repeat}"


def _validate_history(run: dict[str, Any], expected_steps: int | None = None) -> list[float]:
    history = run.get("fx_history")
    if not isinstance(history, list) or not history:
        raise ValueError("run has no dense fx_history")
    values: list[float] = []
    for expected_step, row in enumerate(history, start=1):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("fx_history rows must be [step, fx]")
        step = _finite_float(row[0], "fx step")
        if step != expected_step:
            raise ValueError("fx_history steps must be dense, one-based integers")
        values.append(_finite_float(row[1], "fx value"))
    if expected_steps is not None and len(values) != expected_steps:
        raise ValueError("fx_history length differs from declared steps")
    return values


def infer_ct_scale(run: dict[str, Any]) -> float:
    """Infer fx/C_T scale from archived window means and require consistency."""
    fx_means = run.get("fx_window_means")
    ct_means = run.get("ct_window_means")
    if not isinstance(fx_means, dict) or not isinstance(ct_means, dict):
        raise ValueError("run is missing archived window means")
    scales: list[float] = []
    for window in WINDOWS:
        fx_value = _positive_float(fx_means.get(window), f"fx_window_means.{window}")
        ct_value = _positive_float(ct_means.get(window), f"ct_window_means.{window}")
        scales.append(fx_value / ct_value)
    reference = scales[-1]
    max_rel = max(_relative_difference(value, reference) for value in scales)
    if max_rel > 1.0e-12:
        raise ValueError(f"inconsistent fx/C_T window scales: {max_rel:.3e}")
    return reference


def ct_history(run: dict[str, Any], expected_steps: int | None = None) -> list[float]:
    """Reconstruct a C_T series from raw fx and the archived normalization."""
    fx_values = _validate_history(run, expected_steps)
    scale = infer_ct_scale(run)
    ct_values = [value / scale for value in fx_values]
    if not all(math.isfinite(value) and value > 0.0 for value in ct_values):
        raise ValueError("reconstructed C_T history must be finite and positive")
    return ct_values


def elasticity(ct_plus: float, ct_minus: float, ct_base: float, h_rel: float) -> dict[str, float]:
    """Return the four X56 elasticity estimators from positive C_T means."""
    ct_plus = _positive_float(ct_plus, "ct_plus")
    ct_minus = _positive_float(ct_minus, "ct_minus")
    ct_base = _positive_float(ct_base, "ct_base")
    h_rel = _finite_float(h_rel, "h_rel")
    if not 0.0 < h_rel < 1.0:
        raise ValueError("h_rel must lie in (0, 1)")
    return {
        "log_central": (math.log(ct_plus) - math.log(ct_minus)) / (2.0 * h_rel),
        "linear_central": (ct_plus - ct_minus) / (2.0 * h_rel * ct_base),
        "one_sided_plus": (ct_plus / ct_base - 1.0) / h_rel,
        "one_sided_minus": (ct_minus / ct_base - 1.0) / (-h_rel),
    }


def _source_ct_series(source: dict[str, Any]) -> dict[str, list[float]]:
    steps = int(source["design"]["steps"])
    return {tag: ct_history(run, steps) for tag, run in source["runs"].items()}


def recompute_point_elasticities(source: dict[str, Any]) -> dict[str, Any]:
    """Recompute X56 rows and independently validate their raw-force lineage."""
    series = _source_ct_series(source)
    raw_history_max_rel = 0.0
    for tag, run in source["runs"].items():
        for window in WINDOWS:
            raw_value = window_mean(series[tag], window)
            archived_value = _positive_float(run["ct_window_means"].get(window), f"{tag}.{window}")
            raw_history_max_rel = max(raw_history_max_rel, _relative_difference(raw_value, archived_value))
    if raw_history_max_rel > 1.0e-12:
        raise ValueError(f"raw force histories do not reproduce archived C_T windows: {raw_history_max_rel:.3e}")
    published = source["elasticities"]
    expected_keys = {
        (length, param, h_rel, window)
        for length in LENGTHS
        for param in PARAMS
        for h_rel in H_VALUES
        for window in WINDOWS
    }
    seen: set[tuple[int, str, float, str]] = set()
    rows: list[dict[str, Any]] = []
    max_rel = 0.0
    for raw in published:
        length = int(raw["length_lu"])
        param = str(raw["param"])
        h_rel = float(raw["h_rel"])
        window = str(raw["window"])
        key = (length, param, h_rel, window)
        if key not in expected_keys or key in seen:
            raise ValueError(f"unexpected or duplicate elasticity key: {key}")
        seen.add(key)
        base_tag = f"L{length}_base_start"
        plus_tag = run_tag(length, param, h_rel, 1)
        minus_tag = run_tag(length, param, h_rel, -1)
        for tag in (base_tag, plus_tag, minus_tag):
            if tag not in series:
                raise ValueError(f"missing archived run: {tag}")
        # X56 published these full-precision window means.  They are used for
        # exact point-estimate reproduction; the dense fx lineage was checked
        # above and is used independently for the bootstrap distributions.
        ct_base = _positive_float(source["runs"][base_tag]["ct_window_means"].get(window), "ct_base")
        ct_plus = _positive_float(source["runs"][plus_tag]["ct_window_means"].get(window), "ct_plus")
        ct_minus = _positive_float(source["runs"][minus_tag]["ct_window_means"].get(window), "ct_minus")
        values = elasticity(ct_plus, ct_minus, ct_base, h_rel)
        row: dict[str, Any] = {
            "length_lu": length,
            "param": param,
            "h_rel": h_rel,
            "window": window,
            "ct_base": ct_base,
            "ct_plus": ct_plus,
            "ct_minus": ct_minus,
        }
        for metric, value in values.items():
            expected = _finite_float(raw.get(metric), f"published.{metric}")
            difference = _relative_difference(value, expected)
            max_rel = max(max_rel, difference)
            row[metric] = value
            row[f"published_{metric}"] = expected
            row[f"rel_diff_{metric}"] = difference
        rows.append(row)
    if seen != expected_keys:
        raise ValueError(f"missing elasticity rows: {sorted(expected_keys - seen)}")
    return {
        "rows": rows,
        "row_count": len(rows),
        "max_relative_difference": max_rel,
        "raw_history_max_relative_difference": raw_history_max_rel,
        "raw_history_pass": raw_history_max_rel <= 1.0e-12,
        "pass": max_rel <= 1.0e-12 and raw_history_max_rel <= 1.0e-12,
    }


def circular_block_index_matrix(
    n_samples: int,
    block_length: int,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build paired circular moving-block indices with shape (B, n_samples)."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if block_length <= 0 or block_length > n_samples:
        raise ValueError("block_length must lie in [1, n_samples]")
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    n_blocks = int(math.ceil(n_samples / block_length))
    starts = rng.integers(0, n_samples, size=(replicates, n_blocks))
    offsets = np.arange(block_length, dtype=np.int64)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n_samples
    return indices.reshape(replicates, -1)[:, :n_samples]


def _group_seed(length: int, h_rel: float, window: str, block_length: int) -> np.random.SeedSequence:
    window_index = TAIL_WINDOWS.index(window)
    return np.random.SeedSequence([SEED, length, int(round(h_rel * 1000)), window_index, block_length])


def bootstrap_group(
    base: Sequence[float],
    plus: dict[str, Sequence[float]],
    minus: dict[str, Sequence[float]],
    *,
    length: int,
    h_rel: float,
    window: str,
    block_length: int,
    replicates: int = BOOTSTRAP_REPLICATES,
    point_values: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Paired circular block bootstrap for all seven parameters in one group."""
    if window not in TAIL_WINDOWS:
        raise ValueError("bootstrap requires a multi-sample tail window")
    if set(plus) != set(PARAMS) or set(minus) != set(PARAMS):
        raise ValueError("plus/minus maps must contain exactly the frozen parameters")
    base_window = np.asarray(base[window_indices(len(base), window)], dtype=np.float64)
    n_samples = len(base_window)
    if n_samples < 2:
        raise ValueError("tail window must contain at least two samples")
    series: list[np.ndarray] = [base_window]
    for param in PARAMS:
        for mapping in (plus, minus):
            values = mapping[param]
            if len(values) != len(base):
                raise ValueError("paired histories must have equal length")
            window_values = np.asarray(values[window_indices(len(values), window)], dtype=np.float64)
            if len(window_values) != n_samples:
                raise ValueError("paired tail windows must have equal length")
            series.append(window_values)
    stack = np.vstack(series)
    if not np.all(np.isfinite(stack)) or not np.all(stack > 0.0):
        raise ValueError("bootstrap histories must be finite and positive")

    rng = np.random.default_rng(_group_seed(length, h_rel, window, block_length))
    indices = circular_block_index_matrix(n_samples, block_length, replicates, rng)
    sampled_means = stack[:, indices].mean(axis=2)
    base_means = sampled_means[0]
    values = np.empty((replicates, len(PARAMS)), dtype=np.float64)
    for index, param in enumerate(PARAMS):
        plus_means = sampled_means[1 + 2 * index]
        minus_means = sampled_means[2 + 2 * index]
        values[:, index] = (np.log(plus_means) - np.log(minus_means)) / (2.0 * h_rel)

    valid = np.all(np.isfinite(values), axis=1)
    values = values[valid]
    if len(values) == 0:
        raise ValueError("bootstrap produced no valid replicates")
    if point_values is None:
        point_values = {param: float(np.median(values[:, index])) for index, param in enumerate(PARAMS)}

    rows: list[dict[str, Any]] = []
    for index, param in enumerate(PARAMS):
        samples = values[:, index]
        point = _finite_float(point_values[param], f"point_values.{param}")
        low, high = np.percentile(samples, [2.5, 97.5])
        if point == 0.0:
            sign_stability = None
        else:
            sign_stability = float(np.mean(np.sign(samples) == np.sign(point)))
        rows.append(
            {
                "param": param,
                "point_log_central": point,
                "ci95_low": float(low),
                "ci95_high": float(high),
                "ci95_half_width": float((high - low) / 2.0),
                "median": float(np.median(samples)),
                "sign_stability": sign_stability,
                "ci95_includes_zero": bool(low <= 0.0 <= high),
            }
        )

    order = np.argsort(-np.abs(values), axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(1, len(PARAMS) + 1)[None, :], axis=1)
    ranking: list[dict[str, Any]] = []
    for index, param in enumerate(PARAMS):
        probabilities = [float(np.mean(ranks[:, index] == rank)) for rank in range(1, len(PARAMS) + 1)]
        ranking.append(
            {
                "param": param,
                "rank_probabilities": probabilities,
                "top1_probability": probabilities[0],
                "mean_rank": float(np.mean(ranks[:, index])),
                "median_rank": float(np.median(ranks[:, index])),
            }
        )
    return {
        "length_lu": length,
        "h_rel": h_rel,
        "window": window,
        "block_length": block_length,
        "n_samples": n_samples,
        "replicates_requested": replicates,
        "replicates_valid": int(len(values)),
        "replicates_invalid": int(replicates - len(values)),
        "rows": rows,
        "ranking": ranking,
    }


def build_bootstrap(source: dict[str, Any], point: dict[str, Any], *, replicates: int, block_lengths: Iterable[int]) -> list[dict[str, Any]]:
    """Build all predeclared length/step/window/block groups."""
    series = _source_ct_series(source)
    point_lookup = {
        (row["length_lu"], row["param"], row["h_rel"], row["window"]): row["log_central"]
        for row in point["rows"]
    }
    groups: list[dict[str, Any]] = []
    for block_length in block_lengths:
        for length in LENGTHS:
            base = series[f"L{length}_base_start"]
            for h_rel in H_VALUES:
                plus = {param: series[run_tag(length, param, h_rel, 1)] for param in PARAMS}
                minus = {param: series[run_tag(length, param, h_rel, -1)] for param in PARAMS}
                for window in TAIL_WINDOWS:
                    point_values = {
                        param: point_lookup[(length, param, h_rel, window)] for param in PARAMS
                    }
                    groups.append(
                        bootstrap_group(
                            base,
                            plus,
                            minus,
                            length=length,
                            h_rel=h_rel,
                            window=window,
                            block_length=block_length,
                            replicates=replicates,
                            point_values=point_values,
                        )
                    )
    return groups


def _group_rows(group: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["param"]: row for row in group["rows"]}


def _group_ranking(group: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["param"]: row for row in group["ranking"]}


def summarize_groups(groups: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize primary and block-length robustness results."""
    primary = [group for group in groups if group["block_length"] == 5]
    if len(primary) != 12:
        raise ValueError("primary analysis requires exactly twelve block-length-5 groups")
    eps_top1 = [float(_group_ranking(group)["eps"]["top1_probability"]) for group in primary]
    u_rank2 = [float(_group_ranking(group)["u_in"]["rank_probabilities"][1]) for group in primary]
    u_sign = [float(_group_rows(group)["u_in"]["sign_stability"]) for group in primary]
    zero_crossings = {
        param: sum(bool(_group_rows(group)[param]["ci95_includes_zero"]) for group in primary)
        for param in PARAMS
    }
    robustness_eps = [
        float(_group_ranking(group)["eps"]["top1_probability"])
        for group in groups
        if group["block_length"] in BLOCK_LENGTHS
    ]
    decision_rows: list[dict[str, Any]] = []
    for param in PARAMS:
        point_values = [abs(float(_group_rows(group)[param]["point_log_central"])) for group in primary]
        ci_half_widths = [float(_group_rows(group)[param]["ci95_half_width"]) for group in primary]
        sign_values = [float(_group_rows(group)[param]["sign_stability"]) for group in primary]
        top1_values = [float(_group_ranking(group)[param]["top1_probability"]) for group in primary]
        rank_values = [float(_group_ranking(group)[param]["mean_rank"]) for group in primary]
        decision_rows.append(
            {
                "param": param,
                "median_abs_point_elasticity": float(np.median(point_values)),
                "median_ci95_half_width": float(np.median(ci_half_widths)),
                "max_ci95_half_width": max(ci_half_widths),
                "min_sign_stability": min(sign_values),
                "mean_top1_probability": float(np.mean(top1_values)),
                "mean_rank": float(np.mean(rank_values)),
                "zero_crossing_groups": zero_crossings[param],
            }
        )
    decision_rows.sort(key=lambda row: (-row["mean_top1_probability"], row["mean_rank"], row["param"]))
    return {
        "primary_group_count": len(primary),
        "eps_top1_min_primary": min(eps_top1),
        "eps_top1_all_primary_pass": all(value >= 0.95 for value in eps_top1),
        "u_in_rank2_min_primary": min(u_rank2),
        "u_in_rank2_all_primary_pass": all(value >= 0.90 for value in u_rank2),
        "u_in_sign_stability_min_primary": min(u_sign),
        "u_in_sign_all_primary_pass": all(value >= 0.99 for value in u_sign),
        "zero_crossing_groups_by_param": zero_crossings,
        "zero_crossing_max_groups": max(zero_crossings.values()),
        "zero_crossing_params_ge_6": [param for param, count in zero_crossings.items() if count >= 6],
        "robustness_group_count": len(robustness_eps),
        "eps_top1_min_robustness": min(robustness_eps),
        "eps_top1_all_robustness_pass": len(robustness_eps) == 36 and all(value >= 0.95 for value in robustness_eps),
        "decision_table": decision_rows,
    }


def build_evidence(
    source_path: Path = DEFAULT_SOURCE,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    block_lengths: Sequence[int] = BLOCK_LENGTHS,
) -> dict[str, Any]:
    """Build the complete deterministic X82 evidence payload."""
    started = time.perf_counter()
    source = load_source(source_path)
    point = recompute_point_elasticities(source)
    groups = build_bootstrap(source, point, replicates=replicates, block_lengths=block_lengths)
    summary = summarize_groups(groups)
    source_runs = source["runs"]
    nonstationary = sum(not bool(run["stationarity"]["stationary"]) for run in source_runs.values())
    checks = {
        "H1_reproduction": bool(point["pass"]),
        "H2_eps_rank": bool(summary["eps_top1_all_primary_pass"]),
        "H3_inflow_rank": bool(summary["u_in_rank2_all_primary_pass"] and summary["u_in_sign_all_primary_pass"]),
        "H4_zero_crossing": bool(summary["zero_crossing_max_groups"] >= 6),
        "H5_block_length": bool(summary["eps_top1_all_robustness_pass"]),
    }
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "path": _display_path(source_path),
            "sha256": _sha256_file(source_path),
            "schema": source["schema"],
            "created_at": source["created_at"],
            "run_count": len(source_runs),
            "nonstationary_run_count": nonstationary,
        },
        "method": {
            "point_estimator": "log-central elasticity from archived C_T window means, with dense fx lineage independently validated",
            "normalization": "fx/C_T scale inferred independently from all three archived windows",
            "bootstrap": "paired circular moving-block bootstrap; identical indices across base/plus/minus and all parameters",
            "replicates": replicates,
            "block_lengths": list(block_lengths),
            "primary_block_length": 5,
            "seed": SEED,
            "ci_method": "2.5th and 97.5th percentiles",
            "windows": list(TAIL_WINDOWS),
            "last1_treatment": "not bootstrapped; single-sample window has no temporal resampling distribution",
        },
        "reproduction": point,
        "groups": groups,
        "summary": summary,
        "hypothesis_checks": checks,
        "hypothesis_confirmed": [key for key, value in checks.items() if value],
        "hypothesis_falsified": [key for key, value in checks.items() if not value],
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "valid_C_T_claim": False,
            "C_T": None,
            "C_T_ref": None,
            "stationarity": "not_stationary",
            "note": "Temporal bootstrap of deterministic non-stationary micro-runs; not physical or model uncertainty.",
        },
        "generator_sha256": _sha256_file(Path(__file__)),
        "wall_s": time.perf_counter() - started,
    }


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.{digits}g}"


def render_markdown(evidence: dict[str, Any]) -> str:
    """Render a compact, number-only report from the evidence payload."""
    source = evidence["source"]
    reproduction = evidence["reproduction"]
    summary = evidence["summary"]
    checks = evidence["hypothesis_checks"]
    lines = [
        "# X82 - uncertainty-aware SUBOFF drag-sensitivity audit",
        "",
        "## Scope and method",
        "",
        f"- Replayed **{source['run_count']}** archived X56 runs; **{source['nonstationary_run_count']}** are non-stationary.",
        "- Recomputed all point elasticities from archived C_T window means and independently validated every window against dense force histories.",
        f"- Applied {evidence['method']['replicates']} paired circular moving-block replicates per group at block lengths {evidence['method']['block_lengths']}.",
        "- The same resampled indices were used for base/plus/minus histories and for all seven parameters within a group.",
        "- No solver step or remote job was run. Every elasticity is diagnostic; no valid C_T or experimental-error claim is made.",
        "",
        "## Point-estimate reproduction",
        "",
        f"- Rows reproduced: **{reproduction['row_count']}/126**.",
        f"- Maximum elasticity relative difference: **{reproduction['max_relative_difference']:.3e}** (gate <= 1e-12).",
        f"- Maximum raw-force-to-window relative difference: **{reproduction['raw_history_max_relative_difference']:.3e}** (gate <= 1e-12).",
        "",
        "## Predeclared hypothesis checks",
        "",
        "| Check | Result | Key number |",
        "|---|---|---:|",
        f"| H1 exact reproduction | {_fmt(checks['H1_reproduction'])} | {reproduction['max_relative_difference']:.3e} |",
        f"| H2 eps rank 1 in all primary groups | {_fmt(checks['H2_eps_rank'])} | min top-1 probability {summary['eps_top1_min_primary']:.6f} |",
        f"| H3 u_in rank 2 and negative in all primary groups | {_fmt(checks['H3_inflow_rank'])} | min rank-2 probability {summary['u_in_rank2_min_primary']:.6f}; min sign stability {summary['u_in_sign_stability_min_primary']:.6f} |",
        f"| H4 a parameter CI95 crosses zero in >=6 groups | {_fmt(checks['H4_zero_crossing'])} | max {summary['zero_crossing_max_groups']}/12 |",
        f"| H5 eps rank 1 across block lengths | {_fmt(checks['H5_block_length'])} | min top-1 probability {summary['eps_top1_min_robustness']:.6f} over {summary['robustness_group_count']} groups |",
        "",
        "## Decision table",
        "",
        "| Parameter | Median abs. point elasticity | Median CI95 half-width | Min sign stability | Mean top-1 probability | Mean rank | Zero-crossing groups |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["decision_table"]:
        lines.append(
            f"| {row['param']} | {_fmt(row['median_abs_point_elasticity'])} | {_fmt(row['median_ci95_half_width'])} | {_fmt(row['min_sign_stability'])} | "
            f"{_fmt(row['mean_top1_probability'])} | {_fmt(row['mean_rank'])} | {row['zero_crossing_groups']}/12 |"
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- The bootstrap quantifies temporal variability inside each archived 60-step transient; it does not measure physical, geometric, or model-form uncertainty.",
            "- Tail20 contains only 12 samples. Block-length checks 3/5/10 are reported, but none turns the source runs into stationary solutions.",
            "- A high rank probability means the diagnostic ordering is stable under the declared resampling, not that the parameter is causally safest to optimize in a validated SUBOFF calculation.",
            "",
            "Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def _stable_payload(evidence: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in evidence.items() if key not in {"generated_at", "wall_s"}}


def check_evidence(evidence_path: Path = DEFAULT_OUT, source_path: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    """Recompute and require exact agreement on every stable evidence field."""
    saved = json.loads(evidence_path.read_text(encoding="utf-8"))
    recomputed = build_evidence(source_path)
    problems: list[str] = []
    if saved.get("schema") != SCHEMA:
        problems.append("schema mismatch")
    if _stable_payload(saved) != _stable_payload(recomputed):
        saved_stable = _stable_payload(saved)
        recomputed_stable = _stable_payload(recomputed)
        for key in sorted(set(saved_stable) | set(recomputed_stable)):
            if saved_stable.get(key) != recomputed_stable.get(key):
                problems.append(key)
    return {
        "pass": not problems,
        "problems": problems,
        "saved_source_sha256": saved.get("source", {}).get("sha256"),
        "recomputed_source_sha256": recomputed["source"]["sha256"],
        "reproduction_pass": recomputed["reproduction"]["pass"],
        "hypothesis_checks": recomputed["hypothesis_checks"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        result = check_evidence(args.out, args.source)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["pass"] else 1
    evidence = build_evidence(args.source)
    args.out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.md.write_text(render_markdown(evidence), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": _display_path(args.out),
                "md": _display_path(args.md),
                "reproduction_rows": evidence["reproduction"]["row_count"],
                "reproduction_max_rel": evidence["reproduction"]["max_relative_difference"],
                "groups": len(evidence["groups"]),
                "hypothesis_checks": evidence["hypothesis_checks"],
                "wall_s": evidence["wall_s"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if evidence["reproduction"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
