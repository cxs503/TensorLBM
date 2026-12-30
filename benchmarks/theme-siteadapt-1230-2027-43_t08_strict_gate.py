"""Fail-closed evidence gate for the per-iteration T08 GEMM witness contract.

The gate requires an exact label set, unique rows, complete per-iteration
witness metadata, and a throughput value that recomputes from the recorded
shape, iteration count, and elapsed time.  It then applies the predeclared
throughput-regression tolerance.  Malformed or incomplete evidence raises
``ValueError`` rather than passing silently.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path

EXPECTED_SCHEMA_VERSION = "tensorlbm.siteadapt.t08.strict_witness.v1"
EXPECTED_KIND = "cpu_gemm_strict_witness_micro"
EXPECTED_WITNESS = "independent_einsum_f64_relative_l2_per_iteration"
EXPECTED_TIMING_SCOPE = "matmul_only_per_iteration"
EXPECTED_INPUT_VARIATION = "per_iteration_seeded_randn"
DEFAULT_TOLERANCE_PCT = 40.0

_REQUIRED_FIELDS = {
    "schema_version",
    "kind",
    "label",
    "M",
    "N",
    "K",
    "dtype",
    "seed",
    "iterations",
    "elapsed_s",
    "throughput_gflops",
    "timing_scope",
    "input_variation",
    "witness",
    "witness_tolerance",
    "probe_witness_ok",
    "witnessed_iterations",
    "all_iterations_witness_ok",
    "witness_ok",
    "max_relative_l2_error",
    "failed_iteration_count",
    "failed_iterations",
}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_baseline(baseline: Mapping[str, object]) -> dict[str, float]:
    if not isinstance(baseline, Mapping) or not baseline:
        raise ValueError("baseline must be a non-empty mapping")
    clean: dict[str, float] = {}
    for label, value in baseline.items():
        if not isinstance(label, str) or not label:
            raise ValueError(f"invalid baseline label: {label!r}")
        if not _is_finite_number(value) or value <= 0.0:
            raise ValueError(f"invalid baseline throughput for {label!r}: {value!r}")
        clean[label] = float(value)
    return clean


def _validate_row(row: object) -> tuple[str, float]:
    if not isinstance(row, Mapping):
        raise ValueError(f"result row must be a mapping, got {type(row).__name__}")
    missing = sorted(_REQUIRED_FIELDS - set(row))
    if missing:
        raise ValueError(f"result row is missing required fields: {missing}")
    if row["schema_version"] != EXPECTED_SCHEMA_VERSION:
        raise ValueError(f"unexpected schema_version: {row['schema_version']!r}")
    if row["kind"] != EXPECTED_KIND:
        raise ValueError(f"unexpected kind: {row['kind']!r}")
    label = row["label"]
    if not isinstance(label, str) or not label:
        raise ValueError(f"invalid result label: {label!r}")
    if row["witness"] != EXPECTED_WITNESS:
        raise ValueError(f"unexpected witness contract: {row['witness']!r}")
    if row["timing_scope"] != EXPECTED_TIMING_SCOPE:
        raise ValueError(f"unexpected timing scope: {row['timing_scope']!r}")
    if row["input_variation"] != EXPECTED_INPUT_VARIATION:
        raise ValueError(f"unexpected input variation: {row['input_variation']!r}")
    if not isinstance(row["dtype"], str) or not row["dtype"]:
        raise ValueError(f"invalid dtype: {row['dtype']!r}")
    if not _is_int(row["seed"]):
        raise ValueError(f"invalid seed: {row['seed']!r}")

    for name in ("M", "N", "K", "iterations", "witnessed_iterations", "failed_iteration_count"):
        if not _is_int(row[name]) or row[name] < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {row[name]!r}")
    for name in ("M", "N", "K", "iterations"):
        if row[name] < 1:
            raise ValueError(f"{name} must be positive, got {row[name]!r}")
    if row["witnessed_iterations"] != row["iterations"]:
        raise ValueError(
            f"witnessed_iterations {row['witnessed_iterations']} != iterations {row['iterations']}"
        )
    if row["failed_iteration_count"] != 0 or row["failed_iterations"] != []:
        raise ValueError("failed iterations are present")
    for name in ("probe_witness_ok", "all_iterations_witness_ok", "witness_ok"):
        if row[name] is not True:
            raise ValueError(f"{name} must be true")

    for name in ("elapsed_s", "throughput_gflops", "witness_tolerance", "max_relative_l2_error"):
        if not _is_finite_number(row[name]):
            raise ValueError(f"{name} must be finite, got {row[name]!r}")
    if row["elapsed_s"] <= 0.0 or row["throughput_gflops"] <= 0.0:
        raise ValueError("elapsed_s and throughput_gflops must be positive")
    if row["witness_tolerance"] < 0.0 or row["max_relative_l2_error"] < 0.0:
        raise ValueError("witness error and tolerance must be non-negative")
    if row["max_relative_l2_error"] > row["witness_tolerance"]:
        raise ValueError("max_relative_l2_error exceeds witness_tolerance")

    try:
        recomputed = 2.0 * row["M"] * row["N"] * row["K"] * row["iterations"]
        recomputed = recomputed / row["elapsed_s"] / 1e9
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("throughput recomputation failed") from exc
    if not math.isfinite(recomputed) or not math.isclose(
        recomputed, row["throughput_gflops"], rel_tol=1e-6, abs_tol=1e-12
    ):
        raise ValueError(
            "throughput_gflops is inconsistent with shape/iterations/elapsed_s: "
            f"reported={row['throughput_gflops']!r}, recomputed={recomputed!r}"
        )
    return label, float(row["throughput_gflops"])


def strict_gate(
    results: list[dict],
    baseline: Mapping[str, object],
    tolerance_pct: float = DEFAULT_TOLERANCE_PCT,
) -> dict:
    """Validate complete witnessed rows and compare them with ``baseline``."""
    clean_baseline = _validate_baseline(baseline)
    if not _is_finite_number(tolerance_pct) or not 0.0 <= tolerance_pct < 100.0:
        raise ValueError(f"tolerance_pct must be finite and in [0, 100), got {tolerance_pct!r}")
    if not isinstance(results, (list, tuple)) or not results:
        raise ValueError("results must be a non-empty list or tuple")

    seen: set[str] = set()
    measured: dict[str, float] = {}
    for row in results:
        label, throughput = _validate_row(row)
        if label in seen:
            raise ValueError(f"duplicate result label: {label!r}")
        seen.add(label)
        measured[label] = throughput

    expected = set(clean_baseline)
    missing = sorted(expected - seen)
    extra = sorted(seen - expected)
    if missing or extra:
        raise ValueError(f"result label set differs from baseline: missing={missing}, extra={extra}")

    regressions: list[dict] = []
    for label in sorted(expected):
        current = measured[label]
        base = clean_baseline[label]
        pct = (current / base - 1.0) * 100.0
        if not math.isfinite(pct):
            raise ValueError(f"non-finite percent change for {label!r}")
        if pct < -tolerance_pct:
            regressions.append(
                {
                    "label": label,
                    "pct_change": round(pct, 6),
                    "current": current,
                    "baseline": base,
                }
            )
    return {
        "ok": not regressions,
        "regressions": regressions,
        "labels_checked": sorted(expected),
        "row_checks": len(results),
    }


def _load_json(path: str) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_results(path: str) -> list[dict]:
    data = _load_json(path)
    if isinstance(data, dict):
        data = data.get("rows")
    if not isinstance(data, list):
        raise ValueError("results JSON must be a list or an object with a rows list")
    return data


def _load_baseline(path: str) -> dict[str, float]:
    data = _load_json(path)
    if isinstance(data, list):
        baseline: dict[str, float] = {}
        for row in data:
            if not isinstance(row, dict):
                raise ValueError("baseline rows must be objects")
            label = row.get("label")
            value = row.get("throughput_gflops")
            if label in baseline:
                raise ValueError(f"duplicate baseline label: {label!r}")
            baseline[label] = value
        data = baseline
    if not isinstance(data, dict):
        raise ValueError("baseline JSON must be an object or a list of label/throughput rows")
    return _validate_baseline(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strict T08 witnessed-GEMM evidence gate")
    parser.add_argument("--results", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--tolerance-pct", type=float, default=DEFAULT_TOLERANCE_PCT)
    parser.add_argument("--out")
    args = parser.parse_args(argv)

    try:
        result = strict_gate(
            _load_results(args.results),
            _load_baseline(args.baseline),
            tolerance_pct=args.tolerance_pct,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        payload = {"ok": False, "error": str(exc), "exit_code": 2}
        if args.out:
            Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"strict gate rejected evidence: {exc}", file=sys.stderr)
        return 2

    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"strict gate: ok={result['ok']}, labels={len(result['labels_checked'])}, "
        f"regressions={len(result['regressions'])}"
    )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
