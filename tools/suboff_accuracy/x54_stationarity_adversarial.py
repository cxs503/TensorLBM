#!/usr/bin/env python3
"""X54 — adversarial audit of the X53 SUBOFF stationarity gate.

The frozen protocol requires a warm-up of at least two flow-through times, a
post-warm-up window of at least 20% of all steps, split-half/trend limits, and
a Student-t 95% interval from at least eight complete flow-through blocks.

This module provides an independent, fail-closed reference and replays
predeclared synthetic cases against a supplied X53 implementation.  It does
not run a flow solver and does not produce a physical C_T.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X54_stationarity_adversarial.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X54_stationarity_adversarial.md"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _scale(values: Sequence[float]) -> float:
    value = abs(_mean(values))
    return value if value > 1e-30 else 1e-30


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function."""
    max_iter = 500
    eps = 1.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise ArithmeticError("incomplete-beta continued fraction did not converge")


def _regularized_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf_positive(t: float, dof: int) -> float:
    x = dof / (dof + t * t)
    return 1.0 - 0.5 * _regularized_beta(dof / 2.0, 0.5, x)


@lru_cache(maxsize=None)
def student_t_ppf975(dof: int) -> float:
    """Return the two-sided Student-t 97.5% quantile without SciPy."""
    if not isinstance(dof, int) or isinstance(dof, bool) or dof < 1:
        raise ValueError("dof must be a positive integer")
    lo = 0.0
    hi = 1.0
    while _student_t_cdf_positive(hi, dof) < 0.975:
        hi *= 2.0
        if hi > 1.0e12:
            raise ArithmeticError("failed to bracket Student-t quantile")
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf_positive(mid, dof) < 0.975:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _half_mean_drift_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    split = len(values) // 2
    return abs(_mean(values[split:]) - _mean(values[:split])) / _scale(values) * 100.0


def _trend_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    half = values[len(values) // 2 :]
    m = len(half)
    if m < 2:
        return math.inf
    x_mean = (m - 1) / 2.0
    denom = sum((i - x_mean) ** 2 for i in range(m))
    if denom <= 0.0:
        return math.inf
    y_mean = _mean(half)
    slope = sum((i - x_mean) * (value - y_mean) for i, value in enumerate(half)) / denom
    return abs(slope) * m / _scale(values) * 100.0


def _complete_ftt_block_count(n_samples: int, ftt_steps: float) -> int:
    return int(math.floor(n_samples / ftt_steps + 1.0e-12))


def _ftt_block_bounds(index: int, ftt_steps: float) -> tuple[int, int]:
    """Half-open ideal-time block mapped to discrete sample indices.

    The ceiling convention assigns a sample on a boundary to the later block.
    It is used only when at least eight complete blocks exist; the complete
    block count itself always uses the exact, untruncated flow-through time.
    """
    start = int(math.ceil(index * ftt_steps - 1.0e-12))
    end = int(math.ceil((index + 1) * ftt_steps - 1.0e-12))
    return start, end


def _ci95_from_blocks(
    block_means: Sequence[float], *, normal_approximation: bool = False
) -> tuple[float, float]:
    n_blocks = len(block_means)
    if n_blocks < 2:
        raise ValueError("at least two block means are required")
    block_mean = _mean(block_means)
    scale = abs(block_mean) if abs(block_mean) > 1e-30 else 1e-30
    variance = sum((value - block_mean) ** 2 for value in block_means) / (n_blocks - 1)
    standard_error_pct = math.sqrt(variance / n_blocks) / scale * 100.0
    critical = 1.96 if normal_approximation else student_t_ppf975(n_blocks - 1)
    return critical * standard_error_pct, critical


def assess_strict(
    values: Sequence[float],
    *,
    total_steps: int,
    warmup_steps: int,
    flow_through_steps: float,
    ci_threshold_pct: float = 1.0,
    half_window_diff_threshold_pct: float = 2.0,
    trend_threshold_pct: float = 1.0,
    min_blocks: int = 8,
    min_window_fraction: float = 0.20,
) -> dict[str, Any]:
    """Independent protocol implementation with exact FTT and t semantics."""
    if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")
    if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool):
        raise ValueError("warmup_steps must be an integer")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
    if not math.isfinite(flow_through_steps) or flow_through_steps < 1.0:
        raise ValueError("flow_through_steps must be finite and at least one step")
    if not isinstance(min_blocks, int) or isinstance(min_blocks, bool) or min_blocks < 2:
        raise ValueError("min_blocks must be an integer of at least two")
    if not 0.0 < min_window_fraction <= 1.0:
        raise ValueError("min_window_fraction must be in (0, 1]")
    for name, value in (
        ("ci_threshold_pct", ci_threshold_pct),
        ("half_window_diff_threshold_pct", half_window_diff_threshold_pct),
        ("trend_threshold_pct", trend_threshold_pct),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if len(array) != total_steps:
        raise ValueError("len(values) must equal total_steps")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must all be finite")

    post = [float(value) for value in array[warmup_steps:]]
    n_post = len(post)
    n_complete = _complete_ftt_block_count(n_post, flow_through_steps)
    block_bounds: list[list[int]] = []
    block_means: list[float] = []
    if n_complete >= min_blocks:
        for index in range(n_complete):
            start, end = _ftt_block_bounds(index, flow_through_steps)
            if start < 0 or end > n_post or end <= start:
                raise ArithmeticError("invalid discrete FTT block boundary")
            block_bounds.append([start, end])
            block_means.append(_mean(post[start:end]))

    ci95, t_critical = _ci95_from_blocks(block_means) if block_means else (None, None)
    ci95_normal, _ = (
        _ci95_from_blocks(block_means, normal_approximation=True) if block_means else (None, None)
    )
    drift = _half_mean_drift_pct(post) if post else math.inf
    trend = _trend_pct(post) if post else math.inf
    warmup_ftt = warmup_steps / flow_through_steps
    window_fraction = n_post / total_steps
    warmup_ok = warmup_ftt >= 2.0
    window_ok = window_fraction >= min_window_fraction
    split_trend_ok = (
        drift <= half_window_diff_threshold_pct and trend <= trend_threshold_pct
    )
    ci_ok = ci95 is not None and ci95 <= ci_threshold_pct
    finite_metrics = math.isfinite(drift) and math.isfinite(trend)
    stationary = bool(
        n_post >= 2
        and warmup_ok
        and window_ok
        and split_trend_ok
        and ci_ok
        and finite_metrics
    )

    reasons: list[str] = []
    if not warmup_ok:
        reasons.append("warmup_lt_2_ftt")
    if not window_ok:
        reasons.append("window_lt_20pct")
    if not split_trend_ok:
        reasons.append("split_or_trend_exceeds_threshold")
    if n_complete < min_blocks:
        reasons.append("fewer_than_required_complete_ftt_blocks")
    elif not ci_ok:
        reasons.append("ci95_exceeds_threshold")
    if not finite_metrics:
        reasons.append("nonfinite_metric")

    return {
        "stationary": stationary,
        "stationarity_verdict": "stationary" if stationary else "not_stationary",
        "flow_through_steps": flow_through_steps,
        "warmup_steps": warmup_steps,
        "warmup_ftt": warmup_ftt,
        "window_fraction": window_fraction,
        "n_post_warmup_samples": n_post,
        "n_complete_ftt_blocks": n_complete,
        "ftt_block_bounds": block_bounds,
        "half_mean_drift_pct": drift,
        "trend_pct": trend,
        "ci95_pct_ftt_blocks": ci95,
        "ci95_pct_normal_approx": ci95_normal,
        "t_critical_975": t_critical,
        "post_warmup_mean": _mean(post) if post else None,
        "precondition_warmup_ge_2ftt": warmup_ok,
        "precondition_window_ge_20pct": window_ok,
        "item2_split_half_le_2pct_and_trend_le_1pct": split_trend_ok,
        "item3_ci95_ftt_le_1pct": ci_ok,
        "reasons": reasons,
    }


def _constant_case(
    name: str,
    *,
    total_steps: int,
    warmup_steps: int,
    flow_through_steps: float,
    expected: bool,
    base: float = 0.003142,
) -> dict[str, Any]:
    return {
        "name": name,
        "values": [base] * total_steps,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "flow_through_steps": flow_through_steps,
        "expected_stationary": expected,
    }


def build_cases() -> list[dict[str, Any]]:
    """Build the predeclared synthetic corpus; no random state is used."""
    base = 0.003142
    cases: list[dict[str, Any]] = []

    # A: int(10.5) creates eight 10-step blocks, but only seven complete
    # 10.5-step flow-through blocks fit in 80 post-warm-up samples.
    cases.append(
        _constant_case(
            "fractional_ftt_false_positive",
            total_steps=101,
            warmup_steps=21,
            flow_through_steps=10.5,
            expected=False,
        )
    )

    # B: 32 alternating block means give normal CI=0.98% but exact t CI>1%.
    amplitude = base * 0.0098 * math.sqrt(31.0) / 1.96
    values = [base] * 20
    pattern = (1.0, -1.0, -1.0, 1.0)
    for block in range(32):
        value = base + amplitude * pattern[block % len(pattern)]
        values.extend([value] * 10)
    cases.append(
        {
            "name": "large_dof_normal_approx_false_positive",
            "values": values,
            "total_steps": 340,
            "warmup_steps": 20,
            "flow_through_steps": 10.0,
            "expected_stationary": False,
        }
    )

    cases.append(
        _constant_case(
            "integer_ftt_positive_control",
            total_steps=220,
            warmup_steps=20,
            flow_through_steps=10.0,
            expected=True,
        )
    )
    cases.append(
        _constant_case(
            "seven_blocks_boundary",
            total_steps=90,
            warmup_steps=20,
            flow_through_steps=10.0,
            expected=False,
        )
    )
    cases.append(
        _constant_case(
            "eight_blocks_boundary",
            total_steps=100,
            warmup_steps=20,
            flow_through_steps=10.0,
            expected=True,
        )
    )
    cases.append(
        _constant_case(
            "warmup_below_2ftt",
            total_steps=120,
            warmup_steps=19,
            flow_through_steps=10.0,
            expected=False,
        )
    )
    cases.append(
        _constant_case(
            "window_below_20pct",
            total_steps=500,
            warmup_steps=401,
            flow_through_steps=10.0,
            expected=False,
        )
    )
    cases.append(
        _constant_case(
            "window_exact_20pct",
            total_steps=500,
            warmup_steps=400,
            flow_through_steps=10.0,
            expected=True,
        )
    )

    values = [base] * 20
    for block in range(28):
        value = base * (0.98 if block < 14 else 1.02)
        values.extend([value] * 10)
    cases.append(
        {
            "name": "half_window_drift",
            "values": values,
            "total_steps": 300,
            "warmup_steps": 20,
            "flow_through_steps": 10.0,
            "expected_stationary": False,
        }
    )

    values = [base] * 20
    for index in range(280):
        values.append(base * (1.0 + 0.0001 * index))
    cases.append(
        {
            "name": "second_half_trend",
            "values": values,
            "total_steps": 300,
            "warmup_steps": 20,
            "flow_through_steps": 10.0,
            "expected_stationary": False,
        }
    )

    values = [base] * 20
    for block in range(20):
        value = base + 0.04 * base if block % 2 == 0 else base - 0.04 * base
        values.extend([value] * 10)
    cases.append(
        {
            "name": "integer_ftt_ci_failure",
            "values": values,
            "total_steps": 220,
            "warmup_steps": 20,
            "flow_through_steps": 10.0,
            "expected_stationary": False,
        }
    )

    cases.append(
        _constant_case(
            "fractional_ftt_positive_control",
            total_steps=300,
            warmup_steps=21,
            flow_through_steps=10.5,
            expected=True,
        )
    )

    values = [base] * 20
    for block in range(32):
        values.extend([base] * 10)
    cases.append(
        {
            "name": "large_dof_positive_control",
            "values": values,
            "total_steps": 340,
            "warmup_steps": 20,
            "flow_through_steps": 10.0,
            "expected_stationary": True,
        }
    )
    return cases


def load_target(path: str | Path | None = None) -> tuple[Any, str, str]:
    """Load X53 from an explicit source file or the installed repository module."""
    if path is not None:
        source_path = Path(path)
        source = source_path.read_bytes()
        spec = importlib.util.spec_from_file_location("x54_x53_target", source_path)
        if spec is None or spec.loader is None:
            raise ImportError("could not load target source")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, hashlib.sha256(source).hexdigest(), source_path.name
    module = importlib.import_module("tools.suboff_accuracy.x53_stationarity_audit")
    source_path = Path(module.__file__)
    source = source_path.read_bytes()
    return module, hashlib.sha256(source).hexdigest(), source_path.name


def _target_result(target: Any, case: dict[str, Any]) -> dict[str, Any]:
    result = target.assess_stationarity(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_steps"],
    )
    fields = (
        "stationary",
        "n_ftt_blocks",
        "ftt_block_size_steps",
        "ci95_pct_ftt_blocks",
        "half_mean_drift_pct",
        "trend_pct",
        "warmup_ftt",
        "window_fraction",
        "reasons",
    )
    return {field: result.get(field) for field in fields}


def _public_case(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": case["name"],
        "total_steps": case["total_steps"],
        "warmup_steps": case["warmup_steps"],
        "flow_through_steps": case["flow_through_steps"],
        "expected_stationary": case["expected_stationary"],
    }


def _finding_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {row["name"]: row for row in rows}
    findings: list[dict[str, Any]] = []
    fractional = by_name["fractional_ftt_false_positive"]
    if fractional["x53"]["stationary"] and not fractional["strict"]["stationary"]:
        findings.append(
            {
                "id": "X54-F1",
                "severity": "high",
                "title": "Fractional flow-through time is truncated and inflates block count",
                "evidence": {
                    "case": fractional["name"],
                    "flow_through_steps": fractional["flow_through_steps"],
                    "post_warmup_samples": fractional["strict"]["n_post_warmup_samples"],
                    "x53_block_size_steps": fractional["x53"]["ftt_block_size_steps"],
                    "x53_n_ftt_blocks": fractional["x53"]["n_ftt_blocks"],
                    "strict_n_complete_ftt_blocks": fractional["strict"]["n_complete_ftt_blocks"],
                    "x53_stationary": fractional["x53"]["stationary"],
                    "strict_stationary": fractional["strict"]["stationary"],
                },
                "affected_scope": "Any caller passing a non-integer lattice-step flow-through time.",
                "remediation": "Use exact flow-through boundaries for the complete-block count, or reject fractional values until a discrete averaging convention is frozen.",
            }
        )
    large_dof = by_name["large_dof_normal_approx_false_positive"]
    if large_dof["x53"]["stationary"] and not large_dof["strict"]["stationary"]:
        findings.append(
            {
                "id": "X54-F2",
                "severity": "high",
                "title": "Normal critical value underestimates the large-block Student-t interval",
                "evidence": {
                    "case": large_dof["name"],
                    "n_ftt_blocks": large_dof["x53"]["n_ftt_blocks"],
                    "x53_ci95_pct": large_dof["x53"]["ci95_pct_ftt_blocks"],
                    "strict_ci95_pct": large_dof["strict"]["ci95_pct_ftt_blocks"],
                    "strict_normal_approx_ci95_pct": large_dof["strict"]["ci95_pct_normal_approx"],
                    "strict_t_critical_975": large_dof["strict"]["t_critical_975"],
                    "x53_stationary": large_dof["x53"]["stationary"],
                    "strict_stationary": large_dof["strict"]["stationary"],
                },
                "affected_scope": "Any series with more than 31 FTT blocks and a true CI near the 1% threshold.",
                "remediation": "Use the Student-t 97.5% quantile for every block count; do not switch to 1.96 above 30 dof.",
            }
        )
    return findings


def build_payload(target: Any, source_sha256: str, source_name: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for case in build_cases():
        strict = assess_strict(
            case["values"],
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_steps=case["flow_through_steps"],
        )
        x53 = _target_result(target, case)
        rows.append(
            {
                **_public_case(case),
                "x53": x53,
                "strict": strict,
                "x53_false_positive": bool(x53["stationary"] and not strict["stationary"]),
                "strict_matches_expected": bool(strict["stationary"] == case["expected_stationary"]),
            }
        )
    findings = _finding_rows(rows)
    summary = {
        "n_cases": len(rows),
        "n_strict_matches_expected": sum(row["strict_matches_expected"] for row in rows),
        "n_x53_false_positives": sum(row["x53_false_positive"] for row in rows),
        "n_high_severity_findings": len(findings),
        "fractional_ftt_x53_blocks": next(
            row["x53"]["n_ftt_blocks"] for row in rows if row["name"] == "fractional_ftt_false_positive"
        ),
        "fractional_ftt_strict_blocks": next(
            row["strict"]["n_complete_ftt_blocks"]
            for row in rows
            if row["name"] == "fractional_ftt_false_positive"
        ),
        "large_dof_x53_ci95_pct": next(
            row["x53"]["ci95_pct_ftt_blocks"]
            for row in rows
            if row["name"] == "large_dof_normal_approx_false_positive"
        ),
        "large_dof_strict_ci95_pct": next(
            row["strict"]["ci95_pct_ftt_blocks"]
            for row in rows
            if row["name"] == "large_dof_normal_approx_false_positive"
        ),
        "large_dof_strict_t_critical": next(
            row["strict"]["t_critical_975"]
            for row in rows
            if row["name"] == "large_dof_normal_approx_false_positive"
        ),
    }
    return {
        "schema": "suboff-stationarity-adversarial/v1",
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "physical_C_T_claim": False,
            "target_source_name": source_name,
            "target_source_sha256": source_sha256,
            "strict_reference": "exact complete-FTT count; half-open ideal-time blocks; Student-t 97.5% quantile",
        },
        "summary": summary,
        "cases": rows,
        "findings": findings,
        "independence_limitations": [
            "The strict reference is independently implemented but interprets the same frozen protocol text as X53.",
            "The target is loaded from the supplied X53 source; no claim is made about other revisions.",
            "No flow field, physical C_T, grid convergence, or experimental accuracy is tested.",
        ],
        "checks_not_run": [
            "flow-solver execution",
            "remote compute",
            "AFF-1 experimental comparison",
            "independent human statistical review",
        ],
        "overstated_claims": [
            "X53's 0/6 synthetic misclassification result is valid for its six cases but does not establish general fail-closed behavior.",
        ],
        "disposition": "request_changes" if findings else "approve_with_notes",
    }


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X54 — adversarial audit of the X53 stationarity gate",
        "",
        "## Scope and method",
        "",
        "This audit replays deterministic synthetic series against X53 and an independent strict reference. The strict reference counts complete flow-through blocks with the exact floating-point duration and uses a Student-t 97.5% quantile computed from a regularized incomplete beta function. No solver step or physical C_T is produced.",
        "",
        f"Target source SHA-256: `{payload['scope']['target_source_sha256']}`.",
        "",
        "## Results",
        "",
        "| case | expected | X53 | strict | X53 blocks | strict complete blocks | X53 CI95 % | strict CI95 % | strict t |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["cases"]:
        lines.append(
            "| {name} | {expected} | {x53} | {strict} | {x53blocks} | {sblocks} | {x53ci} | {sci} | {tcrit} |".format(
                name=row["name"],
                expected=row["expected_stationary"],
                x53=row["x53"]["stationary"],
                strict=row["strict"]["stationary"],
                x53blocks=row["x53"]["n_ftt_blocks"],
                sblocks=row["strict"]["n_complete_ftt_blocks"],
                x53ci="null" if row["x53"]["ci95_pct_ftt_blocks"] is None else f"{row['x53']['ci95_pct_ftt_blocks']:.9g}",
                sci="null" if row["strict"]["ci95_pct_ftt_blocks"] is None else f"{row['strict']['ci95_pct_ftt_blocks']:.9g}",
                tcrit="null" if row["strict"]["t_critical_975"] is None else f"{row['strict']['t_critical_975']:.9g}",
            )
        )
    lines.extend(
        [
            "",
            f"Strict-reference matches: **{summary['n_strict_matches_expected']}/{summary['n_cases']}**; X53 false positives: **{summary['n_x53_false_positives']}**.",
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.append(f"### {finding['id']} — {finding['severity']}: {finding['title']}")
        lines.append("")
        lines.append(json.dumps(finding["evidence"], ensure_ascii=False, sort_keys=True))
        lines.append("")
        lines.append(f"Affected scope: {finding['affected_scope']}")
        lines.append("")
        lines.append(f"Remediation: {finding['remediation']}")
        lines.append("")
    lines.extend(
        [
            "## Checks not run and limitations",
            "",
            "- No flow-solver execution, remote compute, or AFF-1 experimental comparison was performed.",
            "- The strict reference shares the protocol text with X53; this is an implementation audit, not an independent statistical standard.",
            "- The result is bound to the target source hash above and must be rerun for other revisions.",
            "",
            "## Disposition",
            "",
            f"**{payload['disposition']}**. The two reproduced false positives are blocking for reuse of X53 as a general fail-closed protocol gate. Independent review remains pending.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path, md_out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(
    target: Any,
    source_sha256: str,
    source_name: str,
    out: Path,
    md_out: Path,
) -> bool:
    payload = build_payload(target, source_sha256, source_name)
    saved = json.loads(out.read_text(encoding="utf-8"))
    return bool(
        _canonical(saved) == _canonical(payload)
        and md_out.read_text(encoding="utf-8") == render_markdown(payload)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x53-path", type=Path, default=None, help="X53 Python source to audit")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    target, source_sha256, source_name = load_target(args.x53_path)
    if args.check:
        ok = check_evidence(target, source_sha256, source_name, args.out, args.md_out)
        print(f"CHECK {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1

    payload = build_payload(target, source_sha256, source_name)
    if args.selftest:
        ok = (
            payload["summary"]["n_x53_false_positives"] >= 2
            and payload["summary"]["n_strict_matches_expected"] == payload["summary"]["n_cases"]
        )
        print(f"SELFTEST {'PASS' if ok else 'FAIL'}")
    else:
        write_evidence(payload, args.out, args.md_out)
        print(f"wrote {args.out.name}")
        print(f"wrote {args.md_out.name}")
    print(json.dumps(payload["summary"], ensure_ascii=False, sort_keys=True))
    return 0 if payload["summary"]["n_x53_false_positives"] >= 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
