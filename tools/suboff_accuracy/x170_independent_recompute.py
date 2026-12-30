#!/usr/bin/env python3
"""Independent standard-library recomputation of the X170 evidence bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVIDENCE = ROOT / "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.json"
DEFAULT_OUTPUT = ROOT / "docs/suboff_accuracy/X170_independent_check.json"


def _mean(values: Sequence[float]) -> float:
    return math.fsum(float(value) for value in values) / len(values)


def _fit(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float]:
    x_mean = _mean(xs)
    y_mean = _mean(ys)
    sxx = math.fsum((x - x_mean) ** 2 for x in xs)
    slope = math.fsum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / sxx
    intercept = y_mean - slope * x_mean
    sse = math.fsum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    sst = math.fsum((y - y_mean) ** 2 for y in ys)
    r2 = 1.0 if sst == 0.0 and sse == 0.0 else 1.0 - sse / sst
    return slope, intercept, r2


def _classify(span_pct: float) -> str:
    if span_pct < 1.0:
        return "NOT_DETECTED_MICRO"
    if span_pct > 5.0:
        return "DETECTED_MICRO"
    return "INCONCLUSIVE_MICRO"


def recompute(payload: dict[str, Any]) -> dict[str, Any]:
    max_ct_delta = 0.0
    max_force_delta = 0.0
    hash_mismatches = 0
    for run in payload["runs"]:
        series = [float(value) for value in run["ct_series"]]
        ct_mean = _mean(series)
        denominator = 0.5 * float(run["u_in"]) ** 2 * float(run["reference_area"])
        force = [value * denominator for value in series]
        max_ct_delta = max(max_ct_delta, abs(ct_mean - float(run["C_T"])))
        max_force_delta = max(
            max_force_delta,
            max(abs(a - b) for a, b in zip(force, run["force_series"])),
        )
        encoded_ct = json.dumps(
            series, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        encoded_force = json.dumps(
            force, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        hash_mismatches += int(
            hashlib.sha256(encoded_ct).hexdigest() != run["ct_series_sha256"]
        )
        hash_mismatches += int(
            hashlib.sha256(encoded_force).hexdigest() != run["force_series_sha256"]
        )
    comparisons = []
    max_span_delta = 0.0
    max_slope_delta = 0.0
    for expected in payload["comparisons"]:
        L = expected["L"]
        arms = [
            run
            for run in payload["runs"]
            if run["L"] == L and not run["repeat"]
        ]
        arms.sort(key=lambda run: run["u_in"])
        xs = [float(run["Ma"]) for run in arms]
        ys = [float(run["C_T"]) for run in arms]
        slope, intercept, r2 = _fit(xs, ys)
        span = (max(ys) - min(ys)) / abs(_mean(ys)) * 100.0
        max_span_delta = max(max_span_delta, abs(span - expected["max_rel_span_pct"]))
        max_slope_delta = max(
            max_slope_delta, abs(slope - expected["fit_C_T_vs_Ma"]["slope"])
        )
        comparisons.append(
            {
                "L": L,
                "slope_dCT_dMa": slope,
                "intercept": intercept,
                "r2": r2,
                "max_rel_span_pct": span,
                "classification": _classify(span),
            }
        )
    repeat_mismatches = 0
    for L in (20, 30):
        for u_in in (0.03, 0.06, 0.09):
            base = next(
                run
                for run in payload["runs"]
                if run["L"] == L and run["u_in"] == u_in and not run["repeat"]
            )
            repeat = next(
                run
                for run in payload["runs"]
                if run["L"] == L and run["u_in"] == u_in and run["repeat"]
            )
            repeat_mismatches += int(base["ct_series"] != repeat["ct_series"])
    classes = {row["classification"] for row in comparisons}
    adjudication = (
        "DETECTED_MICRO"
        if "DETECTED_MICRO" in classes
        else "NOT_DETECTED_MICRO"
        if classes == {"NOT_DETECTED_MICRO"}
        else "INCONCLUSIVE_MICRO"
    )
    tolerance = 1.0e-12
    passed = (
        max_ct_delta <= tolerance
        and max_force_delta <= tolerance
        and hash_mismatches == 0
        and max_span_delta <= tolerance
        and max_slope_delta <= tolerance
        and repeat_mismatches == 0
        and adjudication == payload["adjudication"]
    )
    return {
        "schema": "tensorlbm.suboff-accuracy/x170-independent-check/v1",
        "passed": passed,
        "tolerance": tolerance,
        "max_ct_mean_delta": max_ct_delta,
        "max_force_delta": max_force_delta,
        "hash_mismatches": hash_mismatches,
        "max_span_delta_pct": max_span_delta,
        "max_slope_delta": max_slope_delta,
        "repeat_mismatches": repeat_mismatches,
        "recomputed_adjudication": adjudication,
        "comparisons": comparisons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    raw = args.evidence.read_bytes()
    payload = json.loads(raw)
    result = recompute(payload)
    result["evidence_path"] = str(args.evidence.relative_to(ROOT))
    result["evidence_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(
        f"X170 independent check {'PASS' if result['passed'] else 'FAIL'}: "
        f"max_ct_delta={result['max_ct_mean_delta']:.3e}, "
        f"max_force_delta={result['max_force_delta']:.3e}, "
        f"hash_mismatches={result['hash_mismatches']}, "
        f"repeat_mismatches={result['repeat_mismatches']}"
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
