#!/usr/bin/env python3
"""X122: independent contract audit of the H6 convergence analysis.

The audit replays the archived H6 window table from raw force series, then
recomputes the frozen protocol quantities with a separate implementation.  It
also runs synthetic counterexamples through both paths.  No flow solver is
invoked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import numbers
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.special import stdtrit

REPO_ROOT = Path(__file__).resolve().parents[2]
H6_SCRIPT_REL = "tools/suboff_accuracy/h6_analysis.py"
H6_JSON_REL = "docs/suboff_accuracy/h6_existing_analysis.json"
H6_MD_REL = "docs/suboff_accuracy/H6_statistical_convergence.md"
RUNS_REL = "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
X49_REL = "tools/suboff_accuracy/x49_bench_update.py"
X59_REL = "tools/suboff_accuracy/x59_stationarity_gate.py"
DEFAULT_JSON_REL = "docs/suboff_accuracy/X122_h6_stationarity_audit.json"
DEFAULT_MD_REL = "docs/suboff_accuracy/X122_h6_stationarity_audit.md"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _scale(values: Sequence[float]) -> float:
    value = abs(_mean(values))
    return value if value > 1.0e-30 else 1.0e-30


def _validate_series(values: Sequence[float], total_steps: int, warmup_steps: int) -> None:
    if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")
    if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool):
        raise ValueError("warmup_steps must be an integer")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
    if len(values) != total_steps:
        raise ValueError("len(values) must equal total_steps")
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise ValueError("values must contain only real numeric samples, not booleans")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError("values must be a finite one-dimensional numeric series")


def _validate_flow_inputs(domain_length_lu: float, lattice_speed: float) -> float:
    if isinstance(domain_length_lu, bool) or not isinstance(domain_length_lu, numbers.Real):
        raise ValueError("domain_length_lu must be a real number")
    if isinstance(lattice_speed, bool) or not isinstance(lattice_speed, numbers.Real):
        raise ValueError("lattice_speed must be a real number")
    if not math.isfinite(domain_length_lu) or domain_length_lu <= 0.0:
        raise ValueError("domain_length_lu must be finite and positive")
    if not math.isfinite(lattice_speed) or lattice_speed <= 0.0:
        raise ValueError("lattice_speed must be finite and positive")
    return float(domain_length_lu) / float(lattice_speed)


def h6_flow_through_steps(hull_length_lu: float, lattice_speed: float) -> float:
    """Reproduce H6's hull-length flow-through definition."""
    return _validate_flow_inputs(hull_length_lu, lattice_speed)


def h6_block_average(values: Sequence[float], n_blocks: int) -> list[float]:
    """Reproduce H6's equal-size block averaging."""
    if not isinstance(n_blocks, int) or isinstance(n_blocks, bool) or n_blocks <= 0:
        raise ValueError("n_blocks must be a positive integer")
    n = len(values)
    block_size = max(1, n // n_blocks)
    blocks: list[float] = []
    for index in range(n_blocks):
        start = index * block_size
        end = min(start + block_size, n)
        if end > start:
            blocks.append(_mean(values[start:end]))
    return blocks


def h6_ci95(values: Sequence[float]) -> tuple[float, float]:
    """Reproduce H6's coarse t-table confidence interval."""
    if len(values) < 2:
        return (float(values[0]), float(values[0])) if values else (0.0, 0.0)
    array = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(array))
    std = float(np.std(array, ddof=1))
    n = len(values)
    if n >= 30:
        critical = 1.96
    elif n >= 20:
        critical = 2.09
    elif n >= 10:
        critical = 2.26
    else:
        critical = 2.57
    margin = critical * std / math.sqrt(n)
    return mean - margin, mean + margin


def h6_two_half_test(values: Sequence[float]) -> dict[str, float]:
    """Reproduce H6's split-half and second-half trend calculation."""
    n = len(values)
    mid = n // 2
    half1 = values[:mid]
    half2 = values[mid:]
    mean1 = float(np.mean(half1))
    mean2 = float(np.mean(half2))
    diff = abs(mean1 - mean2)
    if len(half2) >= 3:
        x = np.arange(len(half2))
        y = np.asarray(half2, dtype=np.float64)
        slope, _ = np.polyfit(x, y, 1)
        trend = float(slope * len(half2))
    else:
        trend = 0.0
    scale = max(abs(mean1), abs(mean2), 1.0e-30)
    return {
        "mean_half1": mean1,
        "mean_half2": mean2,
        "abs_diff": diff,
        "rel_diff_pct": diff / scale * 100.0,
        "trend_over_window": trend,
        "trend_pct": trend / scale * 100.0,
    }


def h6_analyze(
    ct_values: Sequence[float],
    *,
    hull_length_lu: float,
    lattice_speed: float,
    flow_through_times: Iterable[float] = (1, 2, 3, 5, 8),
    window_fractions: Iterable[float] = (0.1, 0.2, 0.4),
) -> dict[str, dict[str, Any]]:
    """Clean-room replay of H6's window ladder."""
    ftt = h6_flow_through_steps(hull_length_lu, lattice_speed)
    total_steps = len(ct_values)
    results: dict[str, dict[str, Any]] = {}
    for ftt_mult in flow_through_times:
        target_steps = int(ftt_mult * ftt)
        if target_steps > total_steps:
            continue
        window_values = ct_values[total_steps - target_steps :]
        for fraction in window_fractions:
            window_len = int(len(window_values) * fraction)
            if window_len < 8:
                continue
            sub_values = window_values[-window_len:]
            n_blocks = max(8, len(sub_values) // 10)
            block_means = h6_block_average(sub_values, n_blocks)
            mean_ct = _mean(block_means)
            ci_lo, ci_hi = h6_ci95(block_means)
            ci95_pct = (ci_hi - ci_lo) / max(abs(mean_ct), 1.0e-30) * 100.0
            half_test = h6_two_half_test(sub_values)
            stationary = (
                half_test["rel_diff_pct"] <= 2.0
                and abs(half_test["trend_pct"]) <= 1.0
                and ci95_pct <= 1.0
            )
            key = f"ftt{ftt_mult}_w{int(fraction * 100)}"
            results[key] = {
                "flow_through_time_mult": ftt_mult,
                "window_fraction": fraction,
                "window_steps": window_len,
                "n_blocks": n_blocks,
                "mean_ct": mean_ct,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "ci95_pct": ci95_pct,
                "half_test": half_test,
                "stationary": stationary,
            }
    return results


def _complete_ftt_block_count(n_samples: int, ftt_steps: float) -> int:
    return int(math.floor(n_samples / ftt_steps + 1.0e-12))


def _ftt_block_bounds(index: int, ftt_steps: float) -> tuple[int, int]:
    start = int(math.ceil(index * ftt_steps - 1.0e-12))
    end = int(math.ceil((index + 1) * ftt_steps - 1.0e-12))
    return start, end


def _half_mean_drift_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    split = len(values) // 2
    return abs(_mean(values[split:]) - _mean(values[:split])) / _scale(values) * 100.0


def _full_window_trend_pct(values: Sequence[float]) -> float:
    """Second-half fitted slope times the full sampling-window length."""
    if len(values) < 2:
        return math.inf
    half = values[len(values) // 2 :]
    m = len(half)
    if m < 2:
        return math.inf
    x = np.arange(m, dtype=np.float64)
    x_mean = float(np.mean(x))
    denominator = float(np.sum((x - x_mean) ** 2))
    if denominator <= 0.0:
        return math.inf
    y = np.asarray(half, dtype=np.float64)
    y_mean = float(np.mean(y))
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / denominator)
    return abs(slope) * len(values) / _scale(values) * 100.0


def _ci95_ftt_pct(post: Sequence[float], ftt_steps: float) -> tuple[float | None, list[float]]:
    n_complete = _complete_ftt_block_count(len(post), ftt_steps)
    block_means: list[float] = []
    for index in range(n_complete):
        start, end = _ftt_block_bounds(index, ftt_steps)
        if start < 0 or end > len(post) or end <= start:
            raise ArithmeticError("invalid FTT block boundary")
        block_means.append(_mean(post[start:end]))
    if len(block_means) < 8:
        return None, block_means
    block_mean = _mean(block_means)
    scale = abs(block_mean) if abs(block_mean) > 1.0e-30 else 1.0e-30
    variance = float(np.var(np.asarray(block_means, dtype=np.float64), ddof=1))
    standard_error_pct = math.sqrt(variance / len(block_means)) / scale * 100.0
    critical = float(stdtrit(len(block_means) - 1, 0.975))
    return critical * standard_error_pct, block_means


def protocol_assess(
    values: Sequence[float],
    *,
    total_steps: int,
    warmup_steps: int,
    domain_length_lu: float,
    lattice_speed: float,
) -> dict[str, Any]:
    """Independent frozen-protocol stationarity assessment."""
    _validate_series(values, total_steps, warmup_steps)
    ftt_steps = _validate_flow_inputs(domain_length_lu, lattice_speed)
    post = [float(value) for value in values[warmup_steps:]]
    n_complete = _complete_ftt_block_count(len(post), ftt_steps)
    ci95_pct, block_means = _ci95_ftt_pct(post, ftt_steps)
    drift = _half_mean_drift_pct(post)
    trend = _full_window_trend_pct(post)
    warmup_ftt = warmup_steps / ftt_steps
    window_fraction = len(post) / total_steps
    warmup_ok = warmup_ftt >= 2.0
    window_ok = window_fraction >= 0.20
    split_trend_ok = drift <= 2.0 and trend <= 1.0
    ci_ok = ci95_pct is not None and ci95_pct <= 1.0
    stationary = bool(
        len(post) >= 2
        and warmup_ok
        and window_ok
        and split_trend_ok
        and ci_ok
        and math.isfinite(drift)
        and math.isfinite(trend)
    )
    reasons: list[str] = []
    if not warmup_ok:
        reasons.append("warmup_lt_2_ftt")
    if not window_ok:
        reasons.append("window_lt_20pct")
    if not split_trend_ok:
        reasons.append("split_or_trend_exceeds_threshold")
    if n_complete < 8:
        reasons.append("fewer_than_8_complete_ftt_blocks")
    elif not ci_ok:
        reasons.append("ci95_exceeds_threshold")
    if not math.isfinite(drift) or not math.isfinite(trend):
        reasons.append("nonfinite_metric")
    return {
        "stationary": stationary,
        "flow_through_steps": ftt_steps,
        "warmup_steps": warmup_steps,
        "warmup_ftt": warmup_ftt,
        "window_fraction": window_fraction,
        "n_complete_ftt_blocks": n_complete,
        "ftt_block_means": block_means,
        "half_mean_drift_pct": drift,
        "trend_pct_full_window": trend,
        "ci95_pct": ci95_pct,
        "reasons": reasons,
    }


def _load_run(root: Path, path: Path) -> dict[str, Any]:
    blob = json.loads(path.read_text(encoding="utf-8"))
    meta = blob["benchmark_meta"]
    config = blob["configuration"]
    series = blob["ct_time_series"]
    return {
        "path": path.relative_to(root).as_posix(),
        "run_id": meta["run_id"],
        "meta": meta,
        "config": config,
        "series": series,
        "values": [float(entry["ct_cv"]) for entry in series],
    }


def _numeric_fields(row: dict[str, Any]) -> Iterable[tuple[str, float]]:
    for key in (
        "flow_through_time_mult",
        "window_fraction",
        "window_steps",
        "n_blocks",
        "mean_ct",
        "ci95_lo",
        "ci95_hi",
        "ci95_pct",
    ):
        yield key, float(row[key])
    for key, value in row["half_test"].items():
        yield f"half_test.{key}", float(value)


def compare_h6_rows(
    expected: dict[str, dict[str, Any]], actual: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Compare every scalar in an H6 result row."""
    if set(expected) != set(actual):
        raise ValueError("H6 row keys differ")
    max_abs = 0.0
    max_rel = 0.0
    field_rows: list[dict[str, Any]] = []
    for field, expected_value in _numeric_fields(expected):
        if field.startswith("half_test."):
            actual_value = float(actual["half_test"][field.split(".", 1)[1]])
        else:
            actual_value = float(actual[field])
        abs_diff = abs(actual_value - expected_value)
        rel_diff = abs_diff / max(abs(expected_value), 1.0e-30)
        max_abs = max(max_abs, abs_diff)
        max_rel = max(max_rel, rel_diff)
        field_rows.append(
            {
                "field": field,
                "archived": expected_value,
                "replayed": actual_value,
                "abs_diff": abs_diff,
                "rel_diff": rel_diff,
            }
        )
    if bool(expected["stationary"]) != bool(actual["stationary"]):
        raise ValueError("H6 stationary boolean differs")
    return {
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "stationary_match": True,
        "fields": field_rows,
    }


def _line_number(text: str, needle: str) -> int | None:
    for index, line in enumerate(text.splitlines(), start=1):
        if needle in line:
            return index
    return None


def _source_finding(
    finding_id: str,
    severity: str,
    blocking: bool,
    category: str,
    evidence: list[dict[str, Any]],
    impact: str,
    remediation: str,
) -> dict[str, Any]:
    return {
        "id": finding_id,
        "severity": severity,
        "blocking": blocking,
        "category": category,
        "evidence": evidence,
        "impact": impact,
        "remediation": remediation,
    }


def _contract_findings(root: Path) -> list[dict[str, Any]]:
    h6_py = (root / H6_SCRIPT_REL).read_text(encoding="utf-8")
    h6_md = (root / H6_MD_REL).read_text(encoding="utf-8")
    x49 = (root / X49_REL).read_text(encoding="utf-8")
    x59 = (root / X59_REL).read_text(encoding="utf-8")

    def ev(path: str, needle: str) -> dict[str, Any]:
        line = _line_number((root / path).read_text(encoding="utf-8"), needle)
        if line is None:
            raise ValueError(f"missing evidence needle in {path}: {needle}")
        return {"path": path, "line": line, "needle": needle}

    absolute_line = next(
        (
            index
            for index, line in enumerate(h6_md.splitlines(), start=1)
            if "/root/" in line
        ),
        None,
    )
    governance_evidence = (
        [{"path": H6_MD_REL, "line": absolute_line, "category": "absolute_workspace_path"}]
        if absolute_line is not None
        else []
    )
    return [
        _source_finding(
            "X122-F1",
            "high",
            True,
            "flow_through_uses_hull_length_not_domain_length",
            [
                ev(H6_SCRIPT_REL, 'lattice_length = meta.get("hull_length_lu"'),
                ev(H6_SCRIPT_REL, "return lattice_length / lattice_speed"),
                ev(X49_REL, "streamwise domain cells / lattice_speed"),
            ],
            "All four H6 flow-through times are exactly half the frozen domain-length value; warm-up and sampling budgets are understated by 2x.",
            "Define FTT as streamwise domain cells divided by lattice speed and replay the ladder before using H6 in the error budget.",
        ),
        _source_finding(
            "X122-F2",
            "high",
            True,
            "ci95_uses_equal_blocks_not_complete_ftt_blocks",
            [
                ev(H6_SCRIPT_REL, "n_blocks = max(8, len(sub_values) // 10)"),
                ev(H6_SCRIPT_REL, "block_means = block_average(sub_values, n_blocks)"),
                ev(X59_REL, "if n_complete >= min_blocks:"),
            ],
            "H6 reports finite CI95 values for all 15 windows, while the frozen protocol has fewer than eight complete FTT blocks in every real run and therefore no valid CI95.",
            "Use complete untruncated FTT blocks and report CI95 as unavailable when fewer than eight blocks exist.",
        ),
        _source_finding(
            "X122-F3",
            "high",
            True,
            "stationarity_omits_warmup_and_window_preconditions",
            [
                ev(H6_SCRIPT_REL, "half_test[\"rel_diff_pct\"] <= 2.0"),
                ev(H6_SCRIPT_REL, "and ci95_pct <= 1.0"),
                ev(X59_REL, "warmup_ok = warmup_ftt >= 2.0"),
                ev(X59_REL, "window_ok = window_fraction >= min_window_fraction"),
            ],
            "A constant or low-noise 1200-step series with zero warm-up is called stationary by H6 even though it has no complete domain-FTT block; three synthetic classes reproduce this false pass.",
            "Require warm-up >=2 FTT, sampling window >=20% of total steps, and >=8 complete FTT blocks before evaluating the three statistical items.",
        ),
        _source_finding(
            "X122-F4",
            "medium",
            False,
            "report_threshold_disagrees_with_code_and_protocol",
            [
                ev(H6_MD_REL, "far exceeding the 10% threshold"),
                ev(H6_SCRIPT_REL, "half_test[\"rel_diff_pct\"] <= 2.0"),
                ev(X59_REL, "half_window_diff_threshold_pct: float = 2.0"),
            ],
            "The report's 10% split-half threshold is five times the frozen 2% threshold and contradicts its own implementation.",
            "Bind report numbers to code constants or generate the report from the validated contract.",
        ),
        _source_finding(
            "X122-F5",
            "medium",
            False,
            "report_warmup_recommendation_disagrees_with_protocol",
            [
                ev(H6_MD_REL, "**Warmup**: ≥5 flow-through-times (FTT)"),
                ev(X59_REL, "warmup_ok = warmup_ftt >= 2.0"),
            ],
            "The report recommends >=5 FTT while the frozen protocol requires >=2 FTT; H6 itself performs no warm-up check.",
            "State the frozen >=2 FTT precondition separately from any optional longer-warm-up recommendation.",
        ),
        _source_finding(
            "X122-F6",
            "medium",
            False,
            "statistical_error_attribution_not_supported_by_protocol_ci",
            [
                ev(H6_MD_REL, "**Answer**: Nearly 100%."),
                ev(H6_MD_REL, "primarily due to insufficient statistical sampling"),
            ],
            "Because protocol CI95 is unavailable for all four real runs, H6's arbitrary-block intervals cannot quantify the fraction of error attributable to statistics.",
            "Replace the causal percentage with 'not identifiable from the archived runs' until protocol-valid long runs exist.",
        ),
        _source_finding(
            "X122-F7",
            "low",
            False,
            "markdown_table_silently_omits_duplicate_json_keys",
            [
                {"path": H6_MD_REL, "category": "table_row_count", "value": 13},
                {"path": H6_JSON_REL, "category": "window_key_count", "value": 15},
            ],
            "The JSON contains ftt2_w10 and ftt2_w20, which duplicate earlier tail windows; the Markdown table omits them without declaring deduplication.",
            "Label the table as deduplicated or list all 15 keys with their duplicate relationship.",
        ),
    ] + (
        [
            _source_finding(
                "X122-F8",
                "medium",
                False,
                "absolute_workspace_path_in_public_report",
                governance_evidence,
                "The report contains an absolute workspace path, violating the public-content red line.",
                "Replace it with a repository-relative reproduction command.",
            )
        ]
        if governance_evidence
        else []
    )


def _duplicate_h6_groups(archive: dict[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for run_id, payload in archive.items():
        seen: dict[tuple[Any, ...], list[str]] = {}
        for key, row in payload["results"].items():
            signature = (
                row["window_steps"],
                row["mean_ct"],
                row["ci95_lo"],
                row["ci95_hi"],
                row["half_test"]["mean_half1"],
                row["half_test"]["mean_half2"],
            )
            seen.setdefault(signature, []).append(key)
        for keys in seen.values():
            if len(keys) > 1:
                groups.append({"run_id": run_id, "keys": keys})
    return groups


def _synthetic_cases() -> list[dict[str, Any]]:
    n = 1200
    base = 0.003142
    index = np.arange(n, dtype=np.float64)
    return [
        {
            "name": "constant_zero_warmup",
            "values": [base] * n,
            "description": "Constant C_T with no warm-up and no complete domain-FTT block.",
        },
        {
            "name": "low_noise_zero_warmup",
            "values": [base * (1.0 + 0.0005 * math.sin(0.37 * i)) for i in range(n)],
            "description": "Low-amplitude deterministic noise with no warm-up.",
        },
        {
            "name": "periodic_zero_warmup",
            "values": [base * (1.0 + 0.001 * math.sin(2.0 * math.pi * i / 16.0)) for i in range(n)],
            "description": "Small periodic signal with no warm-up and fewer than eight domain-FTT blocks.",
        },
    ]


def build_report(root: Path) -> dict[str, Any]:
    root = root.resolve()
    archive = json.loads((root / H6_JSON_REL).read_text(encoding="utf-8"))
    run_paths = sorted((root / RUNS_REL).glob("*.json"))
    runs = [_load_run(root, path) for path in run_paths]

    replay_rows: list[dict[str, Any]] = []
    flow_rows: list[dict[str, Any]] = []
    protocol_rows: list[dict[str, Any]] = []
    max_rel = 0.0
    max_abs = 0.0
    for run in runs:
        meta = run["meta"]
        config = run["config"]
        replayed = h6_analyze(
            run["values"],
            hull_length_lu=float(meta["hull_length_lu"]),
            lattice_speed=float(config["lattice_speed"]),
        )
        archived_rows = archive[Path(run["path"]).name]["results"]
        if set(replayed) != set(archived_rows):
            raise ValueError(f"H6 window keys differ for {run['run_id']}")
        for key in sorted(replayed):
            comparison = compare_h6_rows(archived_rows[key], replayed[key])
            max_rel = max(max_rel, comparison["max_rel_diff"])
            max_abs = max(max_abs, comparison["max_abs_diff"])
            replay_rows.append(
                {
                    "run_id": run["run_id"],
                    "key": key,
                    "archived_mean_ct": float(archived_rows[key]["mean_ct"]),
                    "replayed_mean_ct": float(replayed[key]["mean_ct"]),
                    "archived_ci95_pct": float(archived_rows[key]["ci95_pct"]),
                    "replayed_ci95_pct": float(replayed[key]["ci95_pct"]),
                    "archived_stationary": bool(archived_rows[key]["stationary"]),
                    "replayed_stationary": bool(replayed[key]["stationary"]),
                    "max_abs_diff": comparison["max_abs_diff"],
                    "max_rel_diff": comparison["max_rel_diff"],
                }
            )

        hull_length = float(meta["hull_length_lu"])
        domain_length = float(meta["grid_shape"][0])
        lattice_speed = float(config["lattice_speed"])
        h6_ftt = h6_flow_through_steps(hull_length, lattice_speed)
        protocol_ftt = _validate_flow_inputs(domain_length, lattice_speed)
        total_steps = int(meta["steps"])
        warmup_steps = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
        protocol = protocol_assess(
            run["values"],
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            domain_length_lu=domain_length,
            lattice_speed=lattice_speed,
        )
        flow_rows.append(
            {
                "run_id": run["run_id"],
                "hull_length_lu": hull_length,
                "domain_length_lu": domain_length,
                "lattice_speed": lattice_speed,
                "h6_ftt_steps": h6_ftt,
                "protocol_ftt_steps": protocol_ftt,
                "ratio_h6_to_protocol": h6_ftt / protocol_ftt,
                "h6_total_ftt": total_steps / h6_ftt,
                "protocol_total_ftt": total_steps / protocol_ftt,
            }
        )
        protocol_rows.append(
            {
                "run_id": run["run_id"],
                "steps": total_steps,
                "warmup_steps": warmup_steps,
                "protocol_ftt_steps": protocol_ftt,
                "n_complete_ftt_blocks": protocol["n_complete_ftt_blocks"],
                "ci95_pct": protocol["ci95_pct"],
                "stationary": protocol["stationary"],
                "reasons": protocol["reasons"],
                "h6_finite_ci95_row_count": sum(
                    math.isfinite(float(row["ci95_pct"])) for row in archived_rows.values()
                ),
            }
        )

    synthetic_rows: list[dict[str, Any]] = []
    for case in _synthetic_cases():
        h6_rows = h6_analyze(
            case["values"], hull_length_lu=40.0, lattice_speed=0.06
        )
        protocol = protocol_assess(
            case["values"],
            total_steps=len(case["values"]),
            warmup_steps=0,
            domain_length_lu=80.0,
            lattice_speed=0.06,
        )
        synthetic_rows.append(
            {
                "name": case["name"],
                "description": case["description"],
                "h6_stationary_keys": sorted(
                    key for key, row in h6_rows.items() if row["stationary"]
                ),
                "h6_any_stationary": any(row["stationary"] for row in h6_rows.values()),
                "protocol_stationary": protocol["stationary"],
                "protocol_reasons": protocol["reasons"],
                "protocol_n_complete_ftt_blocks": protocol["n_complete_ftt_blocks"],
                "false_pass": any(row["stationary"] for row in h6_rows.values())
                and not protocol["stationary"],
            }
        )

    positive_n = 3000
    positive_values = [
        0.003142 * (1.0 + 0.0002 * math.sin(0.31 * i)) for i in range(positive_n)
    ]
    positive = protocol_assess(
        positive_values,
        total_steps=positive_n,
        warmup_steps=200,
        domain_length_lu=100.0,
        lattice_speed=1.0,
    )

    findings = _contract_findings(root)
    markdown_table_rows = sum(
        1 for line in (root / H6_MD_REL).read_text(encoding="utf-8").splitlines() if line.startswith("| S0-")
    )
    input_paths = [H6_SCRIPT_REL, H6_JSON_REL, H6_MD_REL, X49_REL, X59_REL] + [
        run["path"] for run in runs
    ]
    inputs = [
        {"path": rel, "sha256": _sha256(root / rel)}
        for rel in sorted(set(input_paths))
    ]
    false_pass_count = sum(row["false_pass"] for row in synthetic_rows)
    half_ftt_count = sum(
        math.isclose(row["ratio_h6_to_protocol"], 0.5, rel_tol=0.0, abs_tol=1.0e-15)
        for row in flow_rows
    )
    protocol_ci_null_count = sum(row["ci95_pct"] is None for row in protocol_rows)
    real_conclusion_preserved = all(
        not row["stationary"] for row in protocol_rows
    ) and all(
        not row["stationary"]
        for payload in archive.values()
        for row in payload["results"].values()
    )
    report = {
        "schema": "x122-h6-stationarity-audit-v1",
        "scope": {
            "target": "H6",
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "physical_C_T_accuracy_claim": False,
        },
        "inputs": inputs,
        "h6_replay": {
            "json_row_count": len(replay_rows),
            "markdown_table_row_count": markdown_table_rows,
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "rows": replay_rows,
            "duplicate_groups": _duplicate_h6_groups(archive),
        },
        "flow_through": flow_rows,
        "protocol_replay": protocol_rows,
        "synthetic_counterexamples": synthetic_rows,
        "positive_control": {
            "stationary": positive["stationary"],
            "n_complete_ftt_blocks": positive["n_complete_ftt_blocks"],
            "ci95_pct": positive["ci95_pct"],
            "reasons": positive["reasons"],
        },
        "findings": findings,
        "summary": {
            "h6_rows_reproduced": len(replay_rows),
            "h6_markdown_rows": markdown_table_rows,
            "max_rel_diff": max_rel,
            "ftt_ratio_half_count": half_ftt_count,
            "protocol_ci_null_count": protocol_ci_null_count,
            "h6_finite_ci95_row_count": sum(
                math.isfinite(float(row["ci95_pct"]))
                for payload in archive.values()
                for row in payload["results"].values()
            ),
            "synthetic_false_pass_count": false_pass_count,
            "blocking_finding_count": sum(row["blocking"] for row in findings),
            "contract_finding_count": len(findings),
            "real_not_stationary_conclusion_preserved": real_conclusion_preserved,
            "positive_control_passed": positive["stationary"],
            "audit_hypothesis_supported": bool(
                len(replay_rows) == 15
                and max_rel <= 1.0e-12
                and half_ftt_count == 4
                and protocol_ci_null_count == 4
                and false_pass_count >= 3
                and positive["stationary"]
            ),
            "gate_pass": False,
        },
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# X122 — H6 statistical-convergence contract audit",
        "",
        "## Scope",
        "",
        "Read-only audit of the merged H6 analysis against the frozen stationarity protocol. "
        "No solver step, remote job, GPU job, field cloud, or physical C_T accuracy result was produced.",
        "",
        "## H6 replay",
        "",
        f"- JSON window rows reproduced: **{summary['h6_rows_reproduced']}/15**.",
        f"- Maximum scalar relative difference: **{summary['max_rel_diff']:.3e}**.",
        f"- H6 Markdown table rows: **{summary['h6_markdown_rows']}**; two duplicate JSON keys are silently omitted.",
        "- The real-run `not stationary` conclusion is preserved, but H6's FTT, CI95, and precondition evidence is not protocol-valid.",
        "",
        "## Flow-through and protocol CI",
        "",
        "| Run | H6 FTT steps | Protocol FTT steps | H6/protocol | H6 total FTT | Protocol total FTT | Protocol CI95 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["flow_through"]:
        protocol = next(item for item in report["protocol_replay"] if item["run_id"] == row["run_id"])
        ci = "unavailable" if protocol["ci95_pct"] is None else f"{protocol['ci95_pct']:.6f}%"
        lines.append(
            f"| {row['run_id']} | {row['h6_ftt_steps']:.6f} | {row['protocol_ftt_steps']:.6f} | "
            f"{row['ratio_h6_to_protocol']:.3f} | {row['h6_total_ftt']:.3f} | {row['protocol_total_ftt']:.3f} | {ci} |"
        )
    lines.extend(
        [
            "",
            "All four real runs have zero complete domain-FTT blocks. H6 nevertheless reports finite arbitrary-block CI95 values for all 15 windows.",
            "",
            "## Synthetic counterexamples",
            "",
            "| Case | H6 stationary keys | Protocol stationary | Protocol reasons |",
            "|---|---|---:|---|",
        ]
    )
    for row in report["synthetic_counterexamples"]:
        keys = ", ".join(row["h6_stationary_keys"]) or "none"
        reasons = ", ".join(row["protocol_reasons"])
        lines.append(
            f"| {row['name']} | {keys} | {row['protocol_stationary']} | {reasons} |"
        )
    lines.extend(
        [
            "",
            f"Positive control stationary: **{report['positive_control']['stationary']}**; complete FTT blocks: **{report['positive_control']['n_complete_ftt_blocks']}**.",
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in report["findings"]:
        lines.append(
            f"- **{finding['id']} ({finding['severity']}, blocking={finding['blocking']}) — {finding['category']}.** "
            f"{finding['impact']} Remediation: {finding['remediation']}"
        )
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            "**Request changes to H6 before production use as a frozen-protocol gate.** "
            "The archived runs remain non-stationary under both implementations, so this audit does not reverse that qualitative conclusion. "
            "It rejects the reported flow-through budget, CI95 error attribution, and stationarity contract.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x122_h6_stationarity_audit.py --repo-root .",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x122_h6_stationarity_audit.py --repo-root . --check",
            "PYTHONPATH=src:. python3 -m pytest tools/suboff_accuracy/x122_test_h6_stationarity_audit.py -q",
            "```",
            "",
            "The build command writes deterministic evidence. The check command exits 1 while the real H6 defect is present, even when the saved evidence reproduces exactly.",
            "",
            "Status: **待独立复核**.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_outputs(root: Path, json_path: Path, md_path: Path) -> dict[str, Any]:
    report = build_report(root)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / DEFAULT_JSON_REL)
    parser.add_argument("--md", type=Path, default=REPO_ROOT / DEFAULT_MD_REL)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    report = build_report(root)
    if args.check:
        if not args.out.exists() or not args.md.exists():
            print(json.dumps({"check": "FAIL", "reason": "evidence_missing"}, ensure_ascii=False))
            return 2
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        saved_md = args.md.read_text(encoding="utf-8")
        if saved != report or saved_md != render_markdown(report):
            print(json.dumps({"check": "FAIL", "reason": "evidence_mismatch"}, ensure_ascii=False))
            return 2
        print(
            json.dumps(
                {
                    "check": "PASS",
                    "evidence_reproduced": True,
                    "gate_pass": report["summary"]["gate_pass"],
                    "audit_hypothesis_supported": report["summary"]["audit_hypothesis_supported"],
                    "expected_exit": 1,
                },
                ensure_ascii=False,
            )
        )
        return 1 if not report["summary"]["gate_pass"] else 0
    write_outputs(root, args.out, args.md)
    print(
        json.dumps(
            {
                "wrote": args.out.relative_to(root).as_posix()
                if args.out.is_relative_to(root)
                else str(args.out),
                "markdown": args.md.relative_to(root).as_posix()
                if args.md.is_relative_to(root)
                else str(args.md),
                **report["summary"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
