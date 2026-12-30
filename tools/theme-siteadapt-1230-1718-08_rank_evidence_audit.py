"""Strict, reproducible audit for the no-LAPACK rank-boundary evidence gate.

The legacy validator checks selected summary relationships but does not bind the
raw worst-case rows or several family fields.  This auditor regenerates the
canonical report from the benchmark's fixed seeds and compares every field except
the non-deterministic runtime measurement.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "theme_siteadapt_1230_0753_29_rank_boundary.py"
TASK_KEY = "theme-siteadapt-1230-1718-08"
SCHEMA = "tensorlbm.siteadapt.rank-evidence-audit/v1"

SPEC = importlib.util.spec_from_file_location("rank_boundary_benchmark", BENCHMARK)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {text}")
    return value


def _reject_constant(text: str) -> None:
    raise ValueError(f"non-finite JSON constant: {text}")


def strict_json_loads(text: str) -> Any:
    """Load JSON while rejecting duplicate keys and every non-finite number."""

    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_keys,
        parse_float=_finite_float,
        parse_constant=_reject_constant,
    )


def strict_json_load(path: Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def _canonical_bytes(report: dict[str, Any]) -> bytes:
    canonical = copy.deepcopy(report)
    canonical.pop("runtime_seconds", None)
    return json.dumps(
        canonical,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _diff(expected: Any, actual: Any, path: str = "$") -> list[dict[str, Any]]:
    """Return exact, type-sensitive differences between two JSON values."""

    if type(expected) is not type(actual):
        return [
            {
                "path": path,
                "expected_type": type(expected).__name__,
                "actual_type": type(actual).__name__,
                "expected": expected,
                "actual": actual,
            }
        ]
    if isinstance(expected, dict):
        differences: list[dict[str, Any]] = []
        expected_keys = set(expected)
        actual_keys = set(actual)
        for key in sorted(expected_keys - actual_keys):
            differences.append({"path": f"{path}.{key}", "kind": "missing"})
        for key in sorted(actual_keys - expected_keys):
            differences.append({"path": f"{path}.{key}", "kind": "unexpected"})
        for key in sorted(expected_keys & actual_keys):
            differences.extend(_diff(expected[key], actual[key], f"{path}.{key}"))
        return differences
    if isinstance(expected, list):
        differences = []
        if len(expected) != len(actual):
            differences.append(
                {
                    "path": path,
                    "kind": "length",
                    "expected": len(expected),
                    "actual": len(actual),
                }
            )
        for index, (left, right) in enumerate(zip(expected, actual)):
            differences.extend(_diff(left, right, f"{path}[{index}]"))
        return differences
    if isinstance(expected, float):
        if not math.isfinite(expected) or not math.isfinite(actual) or expected != actual:
            return [{"path": path, "expected": expected, "actual": actual}]
        return []
    if expected != actual:
        return [{"path": path, "expected": expected, "actual": actual}]
    return []


def validate_report_strict(
    report: dict[str, Any], *, expected: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Validate legacy invariants, then bind all deterministic report fields."""

    if not isinstance(report, dict):
        raise ValueError("report must be a JSON object")
    benchmark.validate_report(report)
    if expected is None:
        cases_per_family = report["design"]["cases_per_family"]
        expected = benchmark.build_report(cases_per_family)
    # The in-memory benchmark report contains NumPy scalar and string-subclass
    # values.  Normalize through the same strict JSON representation used for
    # archived evidence before applying type-sensitive comparison.
    expected = strict_json_loads(json.dumps(expected, ensure_ascii=False, allow_nan=False))
    expected_comparable = copy.deepcopy(expected)
    report_comparable = copy.deepcopy(report)
    expected_comparable.pop("runtime_seconds", None)
    report_comparable.pop("runtime_seconds", None)
    differences = _diff(expected_comparable, report_comparable)
    return {
        "valid": not differences,
        "mismatch_count": len(differences),
        "mismatches": differences[:50],
        "report_sha256": _sha256_bytes(_canonical_bytes(report)),
        "expected_sha256": _sha256_bytes(_canonical_bytes(expected)),
        "cases_per_family": report["design"]["cases_per_family"],
        "total_cases": report["design"]["total_cases"],
    }


def _sync_summary_maxima(report: dict[str, Any]) -> None:
    families = report["families"].values()
    targeted = report["targeted_boundary"]["rows"]
    report["summary"]["max_absolute_error"] = max(
        [float(row["max_absolute_error"]) for row in families]
        + [
            max(
                float(row["normal_metrics"]["max_absolute_error"]),
                float(row["fallback_metrics"]["max_absolute_error"]),
            )
            for row in targeted
        ]
    )
    report["summary"]["max_relative_error_well_conditioned"] = max(
        [float(row["max_relative_error_well_conditioned"]) for row in families]
        + [
            float(row["fallback_metrics"]["max_relative_error_well_conditioned"])
            for row in targeted
        ]
    )


def _mutation_worst_reference_value(report: dict[str, Any]) -> None:
    report["families"]["random_full"]["worst_absolute_case"][
        "reference_singular_values"
    ][0] *= 2.0


def _mutation_worst_normal_value(report: dict[str, Any]) -> None:
    report["families"]["random_full"]["worst_absolute_case"][
        "normal_singular_values"
    ][0] = 0.0


def _mutation_worst_fallback_rank(report: dict[str, Any]) -> None:
    report["families"]["random_full"]["worst_absolute_case"]["fallback_rank"] += 1


def _mutation_worst_relative_metric(report: dict[str, Any]) -> None:
    report["families"]["random_full"]["worst_relative_case"]["fallback_metrics"][
        "max_relative_error_well_conditioned"
    ] = 1.0


def _mutation_family_absolute_maximum(report: dict[str, Any]) -> None:
    report["families"]["random_full"]["max_absolute_error"] *= 2.0
    _sync_summary_maxima(report)


def _mutation_family_relative_maximum(report: dict[str, Any]) -> None:
    report["families"]["random_full"][
        "max_relative_error_well_conditioned"
    ] = 1.0
    _sync_summary_maxima(report)


def _mutation_family_absolute_flag(report: dict[str, Any]) -> None:
    report["families"]["random_full"]["all_absolute_within_bound"] = False


def _mutation_family_sweep_maximum(report: dict[str, Any]) -> None:
    report["families"]["random_full"]["max_sweeps_used"] = 51


def _mutation_targeted_reference_value(report: dict[str, Any]) -> None:
    report["targeted_boundary"]["rows"][0]["reference_singular_values"][0] *= 2.0


def _mutation_targeted_absolute_metric(report: dict[str, Any]) -> None:
    report["targeted_boundary"]["rows"][0]["normal_metrics"][
        "max_absolute_error"
    ] = 1e300
    _sync_summary_maxima(report)


def _mutation_targeted_relative_metric(report: dict[str, Any]) -> None:
    report["targeted_boundary"]["rows"][0]["fallback_metrics"][
        "max_relative_error_well_conditioned"
    ] = 1.0
    _sync_summary_maxima(report)


def _mutation_fabricated_first_mismatch(report: dict[str, Any]) -> None:
    report["families"]["random_full"]["first_normal_mismatch"] = {
        "index": 0,
        "fabricated": True,
    }


MUTATIONS: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
    ("worst_reference_singular_value", _mutation_worst_reference_value),
    ("worst_normal_singular_value", _mutation_worst_normal_value),
    ("worst_fallback_rank", _mutation_worst_fallback_rank),
    ("worst_relative_metric", _mutation_worst_relative_metric),
    ("family_absolute_maximum", _mutation_family_absolute_maximum),
    ("family_relative_maximum", _mutation_family_relative_maximum),
    ("family_absolute_flag", _mutation_family_absolute_flag),
    ("family_sweep_maximum", _mutation_family_sweep_maximum),
    ("targeted_reference_singular_value", _mutation_targeted_reference_value),
    ("targeted_absolute_metric", _mutation_targeted_absolute_metric),
    ("targeted_relative_metric", _mutation_targeted_relative_metric),
    ("fabricated_first_mismatch", _mutation_fabricated_first_mismatch),
]


def run_mutation_audit(
    canonical: dict[str, Any], expected: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, mutate in MUTATIONS:
        changed = copy.deepcopy(canonical)
        mutate(changed)
        try:
            benchmark.validate_report(changed)
            legacy_accept = True
            legacy_error = None
        except ValueError as error:
            legacy_accept = False
            legacy_error = str(error)
        strict = validate_report_strict(changed, expected=expected)
        rows.append(
            {
                "name": name,
                "legacy_accept": legacy_accept,
                "legacy_error": legacy_error,
                "strict_accept": strict["valid"],
                "strict_mismatch_count": strict["mismatch_count"],
                "first_strict_mismatch": (
                    strict["mismatches"][0] if strict["mismatches"] else None
                ),
            }
        )
    return rows


def build_audit_result(report_path: Path, *, run_mutations: bool) -> dict[str, Any]:
    started = time.perf_counter()
    report = strict_json_load(report_path)
    if not isinstance(report, dict):
        raise ValueError("report must be a JSON object")
    cases_per_family = report["design"]["cases_per_family"]
    expected = benchmark.build_report(cases_per_family)
    canonical = validate_report_strict(report, expected=expected)
    mutations = run_mutation_audit(report, expected) if run_mutations else []
    legacy_false_accepts = sum(row["legacy_accept"] for row in mutations)
    strict_rejections = sum(not row["strict_accept"] for row in mutations)
    passed = canonical["valid"] and (
        not run_mutations
        or (legacy_false_accepts == len(MUTATIONS) and strict_rejections == len(MUTATIONS))
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "passed": passed,
        "canonical": canonical,
        "mutation_count": len(mutations),
        "legacy_false_accepts": legacy_false_accepts,
        "strict_rejections": strict_rejections,
        "mutations": mutations,
        "sources": report["sources"],
        "runtime_seconds": time.perf_counter() - started,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build_audit_result(args.report, run_mutations=args.audit)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        result = {
            "schema": SCHEMA,
            "task_key": TASK_KEY,
            "passed": False,
            "error": str(error),
        }
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "canonical_valid": result.get("canonical", {}).get("valid"),
                "mutation_count": result.get("mutation_count", 0),
                "legacy_false_accepts": result.get("legacy_false_accepts", 0),
                "strict_rejections": result.get("strict_rejections", 0),
                "error": result.get("error"),
            },
            ensure_ascii=False,
        )
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
