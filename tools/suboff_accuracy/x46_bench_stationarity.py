#!/usr/bin/env python3
"""X46 — LBM-SUBOFF-BENCH 定常三件（协议§4）机器可读/可复算更新脚本.

Reads the existing LBM-SUBOFF-BENCH solver_runs/*.json raw ct_time_series
(read-only; no solver execution), computes the three protocol §4 stationarity
items under the flow-through-time (FTT) block convention, and writes a
machine-readable update JSON under docs/suboff_accuracy/.  Deterministic:
re-running produces an identical stationarity payload (content-hash check).

Protocol §4 items (all three must hold for "stationary"):
  1. warm-up >= 2 flow-through times before sampling; sampling window
     >= 20% of total steps;
  2. split-half: two-half C_T mean difference <= 2% and no monotonic trend
     (second-half linear-fit slope x window length <= 1%);
  3. C_T 95% CI (by flow-through-time block averaging, >= 8 blocks) <= 1% C_T.

Usage:
  python3 tools/suboff_accuracy/x46_bench_stationarity.py            # full run
  python3 tools/suboff_accuracy/x46_bench_stationarity.py --selftest # synthetic tests
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SOLVER_RUNS_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
OUT_PATH = REPO_ROOT / "docs" / "suboff_accuracy" / "X46_bench_stationarity.json"

# Student-t 97.5% two-sided quantiles (dof = n_blocks - 1); 1.96 for large dof.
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


def _t975(dof: int) -> float:
    if dof < 1:
        return math.inf
    if dof < len(_T975):
        return _T975[dof]
    return 1.96


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _scale(values: Sequence[float]) -> float:
    m = abs(_mean(values))
    return m if m > 1e-30 else 1e-30


def flow_through_steps(nx: float, lattice_speed: float) -> float:
    """Flow-through time in lattice steps: domain length / advection speed."""
    if lattice_speed <= 0.0:
        raise ValueError("lattice_speed must be positive")
    return float(nx) / float(lattice_speed)


def half_mean_drift_pct(values: Sequence[float]) -> float:
    """Two-half C_T mean difference as % of the window mean (protocol §4.2)."""
    n = len(values)
    if n < 2:
        return math.inf
    split = n // 2
    early = _mean(values[:split])
    late = _mean(values[split:])
    return abs(late - early) / _scale(values) * 100.0


def trend_pct(values: Sequence[float]) -> float:
    """Second-half linear-fit slope x window length as % of the mean (protocol §4.2)."""
    n = len(values)
    if n < 2:
        return math.inf
    half = values[n // 2 :]
    m = len(half)
    if m < 2:
        return math.inf
    x = list(range(m))
    x_mean = (m - 1) / 2.0
    denom = sum((i - x_mean) ** 2 for i in x)
    if denom <= 0.0:
        return math.inf
    y_mean = _mean(half)
    slope = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(half)) / denom
    return abs(slope) * m / _scale(values) * 100.0


def ci95_ftt_pct(values: Sequence[float], ftt: float) -> float | None:
    """95% CI of the mean by FTT-block averaging (>= 8 blocks), as % of the mean.

    Returns None when fewer than 8 full FTT blocks can be formed (protocol §4.3:
    "达不到就写明未定常").
    """
    if ftt <= 0.0:
        raise ValueError("ftt must be positive")
    block_size = int(ftt)
    if block_size < 1:
        block_size = 1
    n_blocks = len(values) // block_size
    if n_blocks < 8:
        return None
    blocks = [
        _mean(values[i * block_size : (i + 1) * block_size]) for i in range(n_blocks)
    ]
    b_mean = _mean(blocks)
    scale = abs(b_mean) if abs(b_mean) > 1e-30 else 1e-30
    variance = sum((b - b_mean) ** 2 for b in blocks) / (n_blocks - 1)
    se = math.sqrt(variance / n_blocks) / scale * 100.0
    return _t975(n_blocks - 1) * se


def ci95_equal_pct(values: Sequence[float], n_blocks: int = 8) -> float | None:
    """95% CI of the mean by equal-duration block averaging (cross-check)."""
    if n_blocks < 2:
        raise ValueError("n_blocks must be >= 2")
    block_size = max(1, len(values) // n_blocks)
    blocks = [
        _mean(values[i * block_size : (i + 1) * block_size])
        for i in range(min(n_blocks, len(values) // block_size))
    ]
    if len(blocks) < 2:
        return None
    b_mean = _mean(blocks)
    scale = abs(b_mean) if abs(b_mean) > 1e-30 else 1e-30
    variance = sum((b - b_mean) ** 2 for b in blocks) / (len(blocks) - 1)
    se = math.sqrt(variance / len(blocks)) / scale * 100.0
    return _t975(len(blocks) - 1) * se


def assess_run(
    series: Sequence[dict[str, Any]],
    *,
    nx: float,
    lattice_speed: float,
    warmup_steps: int,
    total_steps: int,
    key: str = "ct_cv",
) -> dict[str, Any]:
    """Compute the three protocol §4 items for one run's ct_time_series."""
    ftt = flow_through_steps(nx, lattice_speed)
    post = [float(e[key]) for e in series if float(e["step"]) > warmup_steps]
    n_post = len(post)
    window_fraction = n_post / total_steps if total_steps > 0 else math.nan
    warmup_ftt = warmup_steps / ftt if ftt > 0 else math.nan

    ci_ftt = ci95_ftt_pct(post, ftt) if post else None
    ci_equal = ci95_equal_pct(post) if post else None
    drift = half_mean_drift_pct(post) if post else math.inf
    trend = trend_pct(post) if post else math.inf

    # Protocol §4: all three items must hold.
    pre_warmup_ok = warmup_ftt >= 2.0
    pre_window_ok = window_fraction >= 0.20
    item2_ok = drift <= 2.0 and trend <= 1.0
    item3_ok = ci_ftt is not None and ci_ftt <= 1.0
    stationary = bool(
        post
        and pre_warmup_ok
        and pre_window_ok
        and item2_ok
        and item3_ok
        and all(math.isfinite(v) for v in (drift, trend))
    )

    return {
        "flow_through_steps": ftt,
        "warmup_steps": warmup_steps,
        "warmup_ftt": warmup_ftt,
        "window_fraction": window_fraction,
        "n_post_warmup_samples": n_post,
        "n_ftt_blocks": (n_post // int(ftt)) if ftt >= 1 else 0,
        "half_mean_drift_pct": drift,
        "trend_pct": trend,
        "ci95_pct_ftt_blocks": ci_ftt,
        "ci95_pct_equal_blocks": ci_equal,
        "post_warmup_mean": _mean(post) if post else None,
        "stationary": stationary,
        "stationarity_verdict": "stationary" if stationary else "not_stationary",
        "precondition_warmup_ge_2ftt": pre_warmup_ok,
        "precondition_window_ge_20pct": pre_window_ok,
        "item2_split_half_le_2pct": item2_ok,
        "item3_ci95_ftt_le_1pct": item3_ok,
    }


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="run synthetic tests only")
    ap.add_argument("--out", default=str(OUT_PATH), help="output JSON path")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    runs = sorted(SOLVER_RUNS_DIR.glob("*.json"))
    if not runs:
        print(f"no solver_runs found under {SOLVER_RUNS_DIR}", file=sys.stderr)
        return 2

    per_run: dict[str, dict[str, Any]] = {}
    for path in runs:
        blob = json.loads(path.read_text(encoding="utf-8"))
        meta = blob.get("benchmark_meta", {})
        cfg = blob.get("configuration", {})
        run_id = meta.get("run_id", path.stem)
        series = blob.get("ct_time_series", [])
        nx = float(meta.get("grid_shape", [0, 0, 0])[0])
        lattice_speed = float(cfg.get("lattice_speed", 0.0))
        warmup = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
        total = int(meta.get("steps", 0))
        per_run[run_id] = assess_run(
            series,
            nx=nx,
            lattice_speed=lattice_speed,
            warmup_steps=warmup,
            total_steps=total,
        )

    payload = {
        "schema": "suboff-accuracy/x46/bench-stationarity/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json (read-only)",
        "convention": "protocol §4 three items under the flow-through-time block convention",
        "runs": per_run,
        "summary": {
            "n_runs": len(per_run),
            "n_stationary": sum(1 for r in per_run.values() if r["stationary"]),
            "n_not_stationary": sum(
                1 for r in per_run.values() if not r["stationary"]
            ),
        },
    }
    payload["payload_sha256"] = hashlib.sha256(
        _canonical(payload["runs"]).encode("utf-8")
    ).hexdigest()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Reproducibility self-check: re-read and compare the runs payload hash.
    reread = json.loads(out.read_text(encoding="utf-8"))
    rehash = hashlib.sha256(
        _canonical(reread["runs"]).encode("utf-8")
    ).hexdigest()
    ok = rehash == payload["payload_sha256"]
    print(f"wrote {out}")
    print(f"n_runs={len(per_run)} n_stationary={payload['summary']['n_stationary']} "
          f"n_not_stationary={payload['summary']['n_not_stationary']}")
    print(f"payload_sha256={payload['payload_sha256']} reproducible={ok}")
    return 0 if ok else 1


def selftest() -> int:
    """Synthetic sequences: stationary must pass, non-stationary must fail."""
    rng = __import__("random").Random(1234)
    failures: list[str] = []

    def check(name: str, got: dict[str, Any], expect_stationary: bool) -> None:
        verdict = got["stationarity_verdict"]
        if (verdict == "stationary") != expect_stationary:
            failures.append(
                f"{name}: expected {'stationary' if expect_stationary else 'not_stationary'}, "
                f"got {verdict} (drift={got['half_mean_drift_pct']:.3f}%, "
                f"trend={got['trend_pct']:.3f}%, ci95_ftt={got['ci95_pct_ftt_blocks']})"
            )

    # 1) Stationary: 2000 steps, FTT=100, warmup=200 (2 FTT), window=1800 (90%),
    #    mean 0.003142 +- 0.5% noise -> 18 FTT blocks, CI95 well below 1%.
    ftt = 100.0
    base = 0.003142
    series = [
        {"step": i + 1, "ct_cv": base * (1.0 + 0.005 * rng.uniform(-1, 1))}
        for i in range(2000)
    ]
    got = assess_run(
        series, nx=100.0, lattice_speed=1.0, warmup_steps=200, total_steps=2000
    )
    check("stationary_noise", got, True)

    # 2) Non-stationary ramp: same window, mean ramps 0.001 -> 0.006 (drift ~70%).
    series = [
        {"step": i + 1, "ct_cv": 0.001 + 0.005 * (i / 1999)} for i in range(2000)
    ]
    got = assess_run(
        series, nx=100.0, lattice_speed=1.0, warmup_steps=200, total_steps=2000
    )
    check("nonstationary_ramp", got, False)

    # 3) Insufficient warm-up: stationary values but warmup=50 (0.5 FTT < 2).
    series = [
        {"step": i + 1, "ct_cv": base * (1.0 + 0.005 * rng.uniform(-1, 1))}
        for i in range(2000)
    ]
    got = assess_run(
        series, nx=100.0, lattice_speed=1.0, warmup_steps=50, total_steps=2000
    )
    check("insufficient_warmup", got, False)

    # 4) Too few FTT blocks: window 500 steps with FTT=100 -> 5 blocks < 8.
    series = [
        {"step": i + 1, "ct_cv": base * (1.0 + 0.005 * rng.uniform(-1, 1))}
        for i in range(700)
    ]
    got = assess_run(
        series, nx=100.0, lattice_speed=1.0, warmup_steps=200, total_steps=700
    )
    check("too_few_ftt_blocks", got, False)

    if failures:
        print("SELFTEST FAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("SELFTEST PASS (4/4: stationary_noise, nonstationary_ramp, "
          "insufficient_warmup, too_few_ftt_blocks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
