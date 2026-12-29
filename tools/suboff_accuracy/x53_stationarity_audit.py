#!/usr/bin/env python3
"""X53 — adversarial audit and fail-closed SUBOFF stationarity gate.

The shared protocol requires all of the following before a C_T series may be
called stationary:

* warm-up covers at least two flow-through times (FTT);
* the post-warm-up sampling window covers at least 20% of all steps;
* the two half-window means differ by at most 2%, and the second-half linear
  trend is at most 1%;
* at least eight complete FTT blocks exist, and their t-based 95% confidence
  interval for the mean is at most 1% of the mean.

This module independently implements that contract in lattice-step units.  It
also replays deterministic counterexamples against the older X06 gate and
cross-checks the four archived benchmark series against X46.  It performs no
solver steps and writes only derived audit evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
OUT_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X53_stationarity_audit.json"
MD_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X53_stationarity_audit.md"
X06_PATH = REPO_ROOT / "tools" / "suboff_accuracy" / "x06_stationarity.py"
X46_PATH = REPO_ROOT / "tools" / "suboff_accuracy" / "x46_bench_stationarity.py"

# Two-sided Student-t 97.5% quantiles for dof = 1..30.  The archived X46
# convention uses 1.96 above 30 dof; retaining it makes the cross-check exact.
_T975 = (
    math.inf,
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
    2.201,
    2.179,
    2.160,
    2.145,
    2.131,
    2.120,
    2.110,
    2.101,
    2.093,
    2.086,
    2.080,
    2.074,
    2.069,
    2.064,
    2.060,
    2.056,
    2.052,
    2.048,
    2.045,
    2.042,
)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _scale(values: Sequence[float]) -> float:
    mean_abs = abs(_mean(values))
    return mean_abs if mean_abs > 1e-30 else 1e-30


def _t975(dof: int) -> float:
    if dof < 1:
        return math.inf
    if dof < len(_T975):
        return _T975[dof]
    return 1.96


def _half_mean_drift_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    split = len(values) // 2
    early = _mean(values[:split])
    late = _mean(values[split:])
    return abs(late - early) / _scale(values) * 100.0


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
    slope = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(half)) / denom
    return abs(slope) * m / _scale(values) * 100.0


def _ci95_ftt_pct(values: Sequence[float], ftt_steps: float) -> float | None:
    """Return the FTT-block t interval, or None when fewer than 8 blocks exist."""
    if ftt_steps <= 0.0:
        raise ValueError("flow_through_steps must be positive")
    block_size = max(1, int(ftt_steps))
    n_blocks = len(values) // block_size
    if n_blocks < 8:
        return None
    blocks = [
        _mean(values[i * block_size : (i + 1) * block_size])
        for i in range(n_blocks)
    ]
    block_mean = _mean(blocks)
    scale = abs(block_mean) if abs(block_mean) > 1e-30 else 1e-30
    variance = sum((b - block_mean) ** 2 for b in blocks) / (n_blocks - 1)
    standard_error_pct = math.sqrt(variance / n_blocks) / scale * 100.0
    return _t975(n_blocks - 1) * standard_error_pct


def assess_stationarity(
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
    """Assess one complete C_T series using the frozen protocol contract.

    ``flow_through_steps`` is deliberately expressed in lattice steps.  This
    removes the seconds/steps ambiguity in the older X06 API and makes the
    block partition unambiguous when a physical time step is not unity.
    """
    if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")
    if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool):
        raise ValueError("warmup_steps must be an integer")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
    if not math.isfinite(flow_through_steps) or flow_through_steps <= 0.0:
        raise ValueError("flow_through_steps must be finite and positive")
    if min_blocks < 2:
        raise ValueError("min_blocks must be at least 2")
    if not 0.0 < min_window_fraction <= 1.0:
        raise ValueError("min_window_fraction must be in (0, 1]")

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if len(array) != total_steps:
        raise ValueError("len(values) must equal total_steps")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must all be finite")

    post = [float(v) for v in array[warmup_steps:]]
    n_post = len(post)
    window_fraction = n_post / total_steps
    warmup_ftt = warmup_steps / flow_through_steps
    block_size = max(1, int(flow_through_steps))
    n_blocks = n_post // block_size

    drift = _half_mean_drift_pct(post) if post else math.inf
    trend = _trend_pct(post) if post else math.inf
    ci95 = _ci95_ftt_pct(post, flow_through_steps) if post else None

    warmup_ok = warmup_ftt >= 2.0
    window_ok = window_fraction >= min_window_fraction
    split_trend_ok = drift <= half_window_diff_threshold_pct and trend <= trend_threshold_pct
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
    if n_blocks < min_blocks:
        reasons.append("fewer_than_8_ftt_blocks")
    elif not ci_ok:
        reasons.append("ci95_exceeds_1pct")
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
        "ftt_block_size_steps": block_size,
        "n_ftt_blocks": n_blocks,
        "half_mean_drift_pct": drift,
        "trend_pct": trend,
        "ci95_pct_ftt_blocks": ci95,
        "post_warmup_mean": _mean(post) if post else None,
        "precondition_warmup_ge_2ftt": warmup_ok,
        "precondition_window_ge_20pct": window_ok,
        "item2_split_half_le_2pct_and_trend_le_1pct": split_trend_ok,
        "item3_ci95_ftt_le_1pct": ci_ok,
        "reasons": reasons,
    }


def _low_noise(total_steps: int, *, base: float = 0.003142, amplitude: float = 2e-4) -> list[float]:
    """Deterministic low-amplitude multi-period signal with near-zero block drift."""
    return [
        base
        * (
            1.0
            + amplitude * math.sin(2.0 * math.pi * i / 7.0)
            + 0.37 * amplitude * math.cos(2.0 * math.pi * i / 11.0)
        )
        for i in range(total_steps)
    ]


def synthetic_cases() -> list[dict[str, Any]]:
    """Build the preregistered positive/negative controls and X06 counterexamples."""
    cases: list[dict[str, Any]] = []

    # 0 complete FTT blocks: X06 falls back to eight equal blocks and fails open.
    values = _low_noise(280)
    cases.append(
        {
            "name": "zero_ftt_blocks_equal_block_fallback",
            "values": values,
            "total_steps": 280,
            "warmup_steps": 200,
            "flow_through_steps": 100.0,
            "x06_flow_through_time": 100.0,
            "x06_dt": 1.0,
            "expected_stationary": False,
            "defect": "X06 replaces zero FTT blocks with eight equal blocks",
        }
    )

    # Only 15% of the record remains after warm-up.
    values = _low_noise(1000)
    cases.append(
        {
            "name": "sample_window_below_20pct",
            "values": values,
            "total_steps": 1000,
            "warmup_steps": 850,
            "flow_through_steps": 100.0,
            "x06_flow_through_time": 100.0,
            "x06_dt": 1.0,
            "expected_stationary": False,
            "defect": "X06 never checks the 20% sampling-window precondition",
        }
    )

    # dt=2 s/step and FTT=10 s imply 5 steps/FTT.  Adjacent five-step blocks
    # have opposite signs.  X06 averages each ten-step pair to zero and passes;
    # the protocol sees sixteen alternating FTT blocks and a large interval.
    base = 0.003142
    signs = (1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1)
    values = [base] * 10 + [base * (1.0 + 0.05 * sign) for sign in signs for _ in range(5)]
    cases.append(
        {
            "name": "nonunit_dt_ftt_block_aliasing",
            "values": values,
            "total_steps": 90,
            "warmup_steps": 10,
            "flow_through_steps": 5.0,
            "x06_flow_through_time": 10.0,
            "x06_dt": 2.0,
            "expected_stationary": False,
            "defect": "X06 divides step count by seconds instead of steps per FTT",
        }
    )

    # Positive control: 18 complete FTT blocks, each containing whole periods.
    values = _low_noise(2000, amplitude=2e-3)
    cases.append(
        {
            "name": "stationary_positive_control",
            "values": values,
            "total_steps": 2000,
            "warmup_steps": 200,
            "flow_through_steps": 100.0,
            "x06_flow_through_time": 100.0,
            "x06_dt": 1.0,
            "expected_stationary": True,
            "defect": None,
        }
    )

    # Negative control: a monotone ramp must fail both half-window and trend.
    values = [0.001 + 0.005 * i / 1999.0 for i in range(2000)]
    cases.append(
        {
            "name": "nonstationary_ramp",
            "values": values,
            "total_steps": 2000,
            "warmup_steps": 200,
            "flow_through_steps": 100.0,
            "x06_flow_through_time": 100.0,
            "x06_dt": 1.0,
            "expected_stationary": False,
            "defect": None,
        }
    )

    # Negative control: large periodic oscillation must fail the interval.
    values = [base * (1.0 + 0.20 * math.sin(2.0 * math.pi * i / 67.0)) for i in range(2000)]
    cases.append(
        {
            "name": "nonstationary_oscillation",
            "values": values,
            "total_steps": 2000,
            "warmup_steps": 200,
            "flow_through_steps": 100.0,
            "x06_flow_through_time": 100.0,
            "x06_dt": 1.0,
            "expected_stationary": False,
            "defect": None,
        }
    )
    return cases


def _run_x06(case: dict[str, Any]) -> dict[str, Any]:
    from tools.suboff_accuracy.x06_stationarity import check_stationarity

    return check_stationarity(
        np.asarray(case["values"], dtype=np.float64),
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_time=case["x06_flow_through_time"],
        dt=case["x06_dt"],
    )


def _rel_diff(left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return 0.0 if left is None and right is None else None
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0 if left == right else math.inf
    denominator = max(abs(float(left)), abs(float(right)), 1e-300)
    return abs(float(left) - float(right)) / denominator


def _jsonable(value: Any) -> Any:
    """Convert NumPy scalar results from the legacy gate to JSON-native values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def benchmark_crosscheck() -> list[dict[str, Any]]:
    """Independently recompute all four archived benchmark series with X46/X53."""
    from tools.suboff_accuracy.x46_bench_stationarity import assess_run

    rows: list[dict[str, Any]] = []
    for path in sorted(BENCHMARK_DIR.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        meta = raw["benchmark_meta"]
        config = raw["configuration"]
        series = raw["ct_time_series"]
        steps = [int(item["step"]) for item in series]
        if steps != list(range(1, len(series) + 1)):
            raise ValueError(f"non-contiguous benchmark step index: {path.name}")
        values = [float(item["ct_cv"]) for item in series]
        total_steps = int(meta["steps"])
        warmup_steps = int(meta["window_start_steps"])
        nx = float(meta["grid_shape"][0])
        lattice_speed = float(config["lattice_speed"])
        ftt_steps = nx / lattice_speed

        x53 = assess_stationarity(
            values,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=ftt_steps,
        )
        x46 = assess_run(
            series,
            nx=nx,
            lattice_speed=lattice_speed,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
        )
        fields = (
            "stationary",
            "half_mean_drift_pct",
            "trend_pct",
            "ci95_pct_ftt_blocks",
            "post_warmup_mean",
            "window_fraction",
            "warmup_ftt",
            "n_ftt_blocks",
        )
        comparisons = {
            field: {
                "x46": x46[field],
                "x53": x53[field],
                "rel_diff": _rel_diff(x46[field], x53[field]),
            }
            for field in fields
        }
        rows.append(
            {
                "run_id": meta.get("run_id", path.stem),
                "source_path": path.relative_to(REPO_ROOT).as_posix(),
                "source_sha256": _sha256(path),
                "flow_through_steps": ftt_steps,
                "comparisons": comparisons,
                "stationary_agree": bool(x46["stationary"] == x53["stationary"]),
                "max_numeric_rel_diff": max(
                    (
                        item["rel_diff"]
                        for item in comparisons.values()
                        if item["rel_diff"] is not None
                    ),
                    default=0.0,
                ),
            }
        )
    return rows


def build_payload() -> dict[str, Any]:
    cases_out: list[dict[str, Any]] = []
    for case in synthetic_cases():
        x53 = assess_stationarity(
            case["values"],
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_steps=case["flow_through_steps"],
        )
        x06 = _jsonable(_run_x06(case))
        cases_out.append(
            {
                "name": case["name"],
                "defect": case["defect"],
                "expected_stationary": case["expected_stationary"],
                "x06": x06,
                "x53": x53,
                "x06_correct": bool(x06["stationary"] == case["expected_stationary"]),
                "x53_correct": bool(x53["stationary"] == case["expected_stationary"]),
            }
        )

    benchmark = benchmark_crosscheck()
    numeric_diffs = [row["max_numeric_rel_diff"] for row in benchmark]
    payload = {
        "schema": "suboff-accuracy/x53/stationarity-audit/v1",
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "synthetic_cases": len(cases_out),
            "benchmark_series": len(benchmark),
            "x06_source_sha256": _sha256(X06_PATH),
            "x46_source_sha256": _sha256(X46_PATH),
        },
        "protocol": {
            "warmup_min_ftt": 2.0,
            "window_min_fraction": 0.20,
            "half_window_diff_max_pct": 2.0,
            "trend_max_pct": 1.0,
            "ftt_blocks_min": 8,
            "ci95_max_pct": 1.0,
            "ci_method": "Student-t interval of complete flow-through block means",
            "normalization": "absolute post-warm-up window mean, matching X46",
        },
        "synthetic_cases": cases_out,
        "benchmark_crosscheck": benchmark,
        "summary": {
            "n_x06_misclassified": sum(1 for row in cases_out if not row["x06_correct"]),
            "n_x53_misclassified": sum(1 for row in cases_out if not row["x53_correct"]),
            "n_x06_false_positives": sum(
                1
                for row in cases_out
                if row["x06"]["stationary"] and not row["expected_stationary"]
            ),
            "n_benchmark_stationary_agree": sum(
                1 for row in benchmark if row["stationary_agree"]
            ),
            "n_benchmark_runs": len(benchmark),
            "max_benchmark_numeric_rel_diff": max(numeric_diffs, default=0.0),
        },
    }
    return payload


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X53 — fail-closed stationarity gate and X06 adversarial audit",
        "",
        "## Scope and method",
        "",
        "This audit replays six deterministic synthetic series through the older X06 gate and an independent protocol implementation, then cross-checks four archived benchmark series against X46. No solver steps or remote jobs are used.",
        "",
        "The independent gate uses lattice-step flow-through times, requires the 20% sampling-window precondition, and never substitutes equal-duration blocks when fewer than eight complete flow-through blocks exist.",
        "",
        "## Synthetic results",
        "",
        "| case | expected | X06 | X53 | X06 CI95 % | X53 FTT blocks | X53 CI95 % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["synthetic_cases"]:
        x06_ci = row["x06"]["ci95_pct"]
        x53_ci = row["x53"]["ci95_pct_ftt_blocks"]
        lines.append(
            "| {name} | {expected} | {x06} | {x53} | {x06ci} | {blocks} | {x53ci} |".format(
                name=row["name"],
                expected=row["expected_stationary"],
                x06=row["x06"]["stationary"],
                x53=row["x53"]["stationary"],
                x06ci="null" if x06_ci is None else f"{x06_ci:.6g}",
                blocks=row["x53"]["n_ftt_blocks"],
                x53ci="null" if x53_ci is None else f"{x53_ci:.6g}",
            )
        )
    lines.extend(
        [
            "",
            f"X06 misclassifications: **{summary['n_x06_misclassified']}**; X53 misclassifications: **{summary['n_x53_misclassified']}**.",
            "",
            "## Benchmark cross-check",
            "",
            "| run | X46 stationary | X53 stationary | max numeric relative difference |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in payload["benchmark_crosscheck"]:
        lines.append(
            f"| {row['run_id']} | {row['comparisons']['stationary']['x46']} | "
            f"{row['comparisons']['stationary']['x53']} | {row['max_numeric_rel_diff']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"Benchmark agreement: **{summary['n_benchmark_stationary_agree']}/{summary['n_benchmark_runs']}**; maximum numeric relative difference: **{summary['max_benchmark_numeric_rel_diff']:.3e}**.",
            "",
            "## Interpretation and limits",
            "",
            "The three preregistered X06 counterexamples are fail-open: a missing flow-through interval, an undersized sampling window, and a non-unit time step can each produce `stationary=true` without satisfying the frozen protocol. The independent gate rejects all three while retaining the positive control.",
            "",
            "The benchmark cross-check validates implementation agreement on archived series; it does not create new physical-accuracy evidence. All four archived series remain未定常 under the protocol. Independent review is pending.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path = OUT_PATH, md_out: Path = MD_PATH) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(out: Path = OUT_PATH, md_out: Path = MD_PATH) -> bool:
    payload = build_payload()
    saved = json.loads(out.read_text(encoding="utf-8"))
    json_ok = _canonical(saved) == _canonical(payload)
    md_ok = md_out.read_text(encoding="utf-8") == render_markdown(payload)
    return bool(json_ok and md_ok)


def selftest() -> int:
    payload = build_payload()
    summary = payload["summary"]
    ok = (
        summary["n_x06_misclassified"] == 3
        and summary["n_x06_false_positives"] == 3
        and summary["n_x53_misclassified"] == 0
        and summary["n_benchmark_stationary_agree"] == 4
        and summary["max_benchmark_numeric_rel_diff"] <= 1e-12
    )
    print(f"SELFTEST {'PASS' if ok else 'FAIL'}")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true", help="run synthetic and benchmark checks only")
    mode.add_argument("--check", action="store_true", help="recompute and compare saved evidence")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--md-out", type=Path, default=MD_PATH)
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()
    if args.check:
        ok = check_evidence(args.out, args.md_out)
        print(f"CHECK {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1

    payload = build_payload()
    write_evidence(payload, args.out, args.md_out)
    try:
        out_label = args.out.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        out_label = str(args.out)
    try:
        md_label = args.md_out.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        md_label = str(args.md_out)
    print(f"wrote {out_label}")
    print(f"wrote {md_label}")
    print(json.dumps(payload["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
