#!/usr/bin/env python3
"""Independent fail-closed audit for the T08 CPU GEMM microbenchmark report."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Callable

SCHEMA_VERSION = "tensorlbm.siteadapt.t08.audit.v1"
REPORT_SCHEMA_VERSION = "tensorlbm.siteadapt.t08.micro.v1"
REPORT_KIND = "cpu_gemm_micro"
FP64_SHAPES = ((19, 19, 257), (27, 19, 257), (19, 19, 1024))
BF16_SHAPES = ((19, 518, 257), (27, 29, 257), (64, 64, 64))
FP64_ROUTES = ("torch_mm", "small_k", "sme_f64")
BF16_ROUTES = ("torch_fp32_accum", "torch_bf16", "sme_bf16_fp32_accum")
FP64_TOLERANCE = 1e-12
BF16_TOLERANCE = 1e-2
TOP_KEYS = {
    "schema_version",
    "kind",
    "git_sha",
    "created_utc",
    "config",
    "environment",
    "kernels",
    "summary",
    "rows",
    "control_table",
}
ROW_KEYS = {
    "precision",
    "shape",
    "route",
    "route_order",
    "order_index",
    "available",
}
AVAILABLE_EXTRA = {
    "output_dtype",
    "relative_max_error",
    "tolerance",
    "within_tolerance",
    "median_ns",
    "min_ns",
    "max_ns",
    "samples_ns",
    "gflops",
}
CONTROL_KEYS = {
    "precision",
    "shape",
    "route",
    "available",
    "latency_ratio_vs_control",
    "speedup_vs_control",
}
SUMMARY_KEYS = {
    "row_count",
    "available_count",
    "unavailable_count",
    "duration_s",
    "duration_within_budget",
    "all_numerical_gates_passed",
    "max_relative_error_fp64",
    "max_relative_error_bf16",
}


class AuditError(ValueError):
    """Raised when a report violates the independent contract."""


def _fail(path: str, message: str) -> None:
    raise AuditError(f"{path}: {message}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _exact_keys(value: object, expected: set[str], path: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != expected:
        _fail(path, f"keys must be exactly {sorted(expected)}")
    return value


def _rotate(routes: tuple[str, ...], shift: int) -> list[str]:
    offset = shift % len(routes)
    return list(routes[offset:] + routes[:offset])


def _expected_matrix() -> list[dict[str, object]]:
    expected: list[dict[str, object]] = []
    for index, shape in enumerate(FP64_SHAPES):
        order = _rotate(FP64_ROUTES, index)
        for order_index, route in enumerate(order):
            expected.append(
                {
                    "precision": "fp64",
                    "shape": list(shape),
                    "route": route,
                    "route_order": order,
                    "order_index": order_index,
                }
            )
    for index, shape in enumerate(BF16_SHAPES):
        order = _rotate(BF16_ROUTES, index + 1)
        for order_index, route in enumerate(order):
            expected.append(
                {
                    "precision": "bf16_fp32_accum",
                    "shape": list(shape),
                    "route": route,
                    "route_order": order,
                    "order_index": order_index,
                }
            )
    return expected


def _expected_dtype(precision: str, route: str) -> str:
    if precision == "fp64":
        return "float64"
    if route == "torch_bf16":
        return "bfloat16"
    return "float32"


def _expected_tolerance(precision: str) -> float:
    return FP64_TOLERANCE if precision == "fp64" else BF16_TOLERANCE


def _close(actual: object, expected: float, path: str, errors: list[float]) -> None:
    if not _is_finite_number(actual):
        _fail(path, "must be a finite number")
    actual_f = float(actual)
    if not math.isclose(actual_f, expected, rel_tol=1e-12, abs_tol=0.0):
        _fail(path, f"expected {expected!r}, got {actual_f!r}")
    errors.append(abs(actual_f - expected) / max(abs(expected), 1e-300))


def validate_contract(report: object) -> dict[str, object]:
    """Validate all report relationships without calling the benchmark validator."""
    report = _exact_keys(report, TOP_KEYS, "report")
    if report["schema_version"] != REPORT_SCHEMA_VERSION:
        _fail("schema_version", f"must be {REPORT_SCHEMA_VERSION!r}")
    if report["kind"] != REPORT_KIND:
        _fail("kind", f"must be {REPORT_KIND!r}")
    git_sha = report["git_sha"]
    if git_sha is not None and (
        not isinstance(git_sha, str)
        or len(git_sha) != 40
        or any(char not in "0123456789abcdef" for char in git_sha)
    ):
        _fail("git_sha", "must be null or 40 lowercase hexadecimal characters")
    if not isinstance(report["created_utc"], str) or not report["created_utc"]:
        _fail("created_utc", "must be a non-empty string")

    config = _exact_keys(
        report["config"], {"threads", "repeats", "warmup", "seed", "max_duration_s"}, "config"
    )
    for key in ("threads", "repeats", "warmup", "seed"):
        if not _is_int(config[key]):
            _fail(f"config.{key}", "must be an integer")
    if config["threads"] < 1 or config["repeats"] < 3 or config["warmup"] < 0:
        _fail("config", "invalid thread or repetition counts")
    if not _is_finite_number(config["max_duration_s"]) or config["max_duration_s"] <= 0:
        _fail("config.max_duration_s", "must be finite and positive")

    environment = _exact_keys(
        report["environment"], {"python", "torch", "machine_class"}, "environment"
    )
    if any(not isinstance(environment[key], str) for key in environment):
        _fail("environment", "all values must be strings")
    if environment["machine_class"] not in {"arm64", "x86-64", "other"}:
        _fail("environment.machine_class", "unsupported machine class")

    kernels = _exact_keys(
        report["kernels"], {"small_k", "sme_f64", "sme_bf16"}, "kernels"
    )
    small_k = _exact_keys(
        kernels["small_k"],
        {"available", "sve", "nt_store", "prefetch", "sme", "axpy", "grouped_axpy"},
        "kernels.small_k",
    )
    if any(not isinstance(value, bool) for value in small_k.values()):
        _fail("kernels.small_k", "all values must be boolean")
    for name in ("sme_f64", "sme_bf16"):
        status = _exact_keys(kernels[name], {"enabled", "available"}, f"kernels.{name}")
        if any(not isinstance(value, bool) for value in status.values()):
            _fail(f"kernels.{name}", "all values must be boolean")

    rows = report["rows"]
    if not isinstance(rows, list):
        _fail("rows", "must be an array")
    expected_rows = _expected_matrix()
    if len(rows) != len(expected_rows):
        _fail("rows", f"expected {len(expected_rows)} rows, got {len(rows)}")

    recompute_errors: list[float] = []
    row_medians: dict[tuple[str, tuple[int, ...], str], int] = {}
    for index, (row, expected) in enumerate(zip(rows, expected_rows, strict=True)):
        path = f"rows[{index}]"
        if not isinstance(row, dict) or not ROW_KEYS.issubset(row):
            _fail(path, "missing required row keys")
        if not isinstance(row["available"], bool):
            _fail(f"{path}.available", "must be boolean")
        for key in ("precision", "shape", "route", "route_order", "order_index"):
            if row[key] != expected[key]:
                _fail(f"{path}.{key}", f"expected {expected[key]!r}, got {row[key]!r}")
        if row["available"]:
            _exact_keys(row, ROW_KEYS | AVAILABLE_EXTRA, path)
            precision = str(row["precision"])
            route = str(row["route"])
            if row["output_dtype"] != _expected_dtype(precision, route):
                _fail(f"{path}.output_dtype", f"expected {_expected_dtype(precision, route)!r}")
            error = row["relative_max_error"]
            tolerance = row["tolerance"]
            if not _is_finite_number(error) or error < 0:
                _fail(f"{path}.relative_max_error", "must be finite and non-negative")
            if not _is_finite_number(tolerance) or tolerance != _expected_tolerance(precision):
                _fail(f"{path}.tolerance", f"expected {_expected_tolerance(precision)!r}")
            expected_gate = float(error) <= float(tolerance)
            if not isinstance(row["within_tolerance"], bool) or row["within_tolerance"] is not expected_gate:
                _fail(f"{path}.within_tolerance", "does not match the numerical gate")
            for key in ("median_ns", "min_ns", "max_ns"):
                if not _is_int(row[key]) or row[key] < 1:
                    _fail(f"{path}.{key}", "must be a positive integer")
            samples = row["samples_ns"]
            if (
                not isinstance(samples, list)
                or len(samples) != config["repeats"]
                or any(not _is_int(value) or value < 1 for value in samples)
            ):
                _fail(f"{path}.samples_ns", "must contain config.repeats positive integers")
            expected_min = min(samples)
            expected_max = max(samples)
            expected_median = int(round(statistics.median(samples)))
            if row["min_ns"] != expected_min:
                _fail(f"{path}.min_ns", f"expected {expected_min}")
            if row["max_ns"] != expected_max:
                _fail(f"{path}.max_ns", f"expected {expected_max}")
            if row["median_ns"] != expected_median:
                _fail(f"{path}.median_ns", f"expected {expected_median}")
            m, k, n = (int(value) for value in row["shape"])
            expected_gflops = 2.0 * m * k * n / expected_median
            _close(row["gflops"], expected_gflops, f"{path}.gflops", recompute_errors)
            if route == "small_k" and not small_k["available"]:
                _fail(f"{path}.route", "available small_k row conflicts with kernel status")
            if route == "sme_f64" and not kernels["sme_f64"]["available"]:
                _fail(f"{path}.route", "available sme_f64 row conflicts with kernel status")
            if route == "sme_bf16_fp32_accum" and not kernels["sme_bf16"]["available"]:
                _fail(f"{path}.route", "available sme_bf16 row conflicts with kernel status")
            row_medians[(precision, tuple(row["shape"]), route)] = expected_median
        else:
            _exact_keys(row, ROW_KEYS | {"reason"}, path)
            if not isinstance(row["reason"], str) or not row["reason"]:
                _fail(f"{path}.reason", "unavailable rows require a non-empty reason")
            control_route = "torch_mm" if row["precision"] == "fp64" else "torch_fp32_accum"
            if row["route"] == control_route:
                _fail(f"{path}.route", "control route must be available")

    controls = report["control_table"]
    if not isinstance(controls, list) or len(controls) != len(rows):
        _fail("control_table", "must have one entry per row")
    for index, (control, row) in enumerate(zip(controls, rows, strict=True)):
        path = f"control_table[{index}]"
        control = _exact_keys(control, CONTROL_KEYS, path)
        if any(control[key] != row[key] for key in ("precision", "shape", "route", "available")):
            _fail(path, "identity fields do not match the benchmark row")
        if not row["available"]:
            if control["latency_ratio_vs_control"] is not None or control["speedup_vs_control"] is not None:
                _fail(path, "unavailable rows require null ratios")
            continue
        precision = str(row["precision"])
        shape = tuple(int(value) for value in row["shape"])
        control_route = "torch_mm" if precision == "fp64" else "torch_fp32_accum"
        control_key = (precision, shape, control_route)
        if control_key not in row_medians:
            _fail(path, "control route is unavailable")
        control_ns = row_medians[control_key]
        row_ns = row_medians[(precision, shape, str(row["route"]))]
        _close(
            control["latency_ratio_vs_control"],
            row_ns / control_ns,
            f"{path}.latency_ratio_vs_control",
            recompute_errors,
        )
        _close(
            control["speedup_vs_control"],
            control_ns / row_ns,
            f"{path}.speedup_vs_control",
            recompute_errors,
        )

    summary = _exact_keys(report["summary"], SUMMARY_KEYS, "summary")
    available_rows = [row for row in rows if row["available"]]
    if summary["row_count"] != len(rows):
        _fail("summary.row_count", "mismatch")
    if summary["available_count"] != len(available_rows):
        _fail("summary.available_count", "mismatch")
    if summary["unavailable_count"] != len(rows) - len(available_rows):
        _fail("summary.unavailable_count", "mismatch")
    if not _is_finite_number(summary["duration_s"]) or summary["duration_s"] <= 0:
        _fail("summary.duration_s", "must be finite and positive")
    expected_budget = summary["duration_s"] <= config["max_duration_s"]
    if summary["duration_within_budget"] is not expected_budget:
        _fail("summary.duration_within_budget", "mismatch")
    expected_gates = all(row["within_tolerance"] for row in available_rows)
    if summary["all_numerical_gates_passed"] is not expected_gates:
        _fail("summary.all_numerical_gates_passed", "mismatch")
    for precision, key in (
        ("fp64", "max_relative_error_fp64"),
        ("bf16_fp32_accum", "max_relative_error_bf16"),
    ):
        values = [
            float(row["relative_max_error"])
            for row in available_rows
            if row["precision"] == precision
        ]
        if not values:
            _fail(f"summary.{key}", "requires at least one available row")
        _close(summary[key], max(values), f"summary.{key}", recompute_errors)

    return {
        "row_count": len(rows),
        "available_count": len(available_rows),
        "recomputed_value_count": len(recompute_errors),
        "max_recompute_relative_error": max(recompute_errors, default=0.0),
    }


def _evaluate(report: object) -> dict[str, object]:
    try:
        metrics = validate_contract(report)
    except AuditError as exc:
        return {"status": "INVALID", "error": str(exc), "metrics": None}
    summary = report["summary"]
    passed = bool(summary["all_numerical_gates_passed"] and summary["duration_within_budget"])
    return {
        "status": "PASS" if passed else "FAIL",
        "error": None,
        "metrics": metrics,
        "summary": summary,
    }


def _first_available(report: dict[str, object], precision: str | None = None) -> dict[str, object]:
    for row in report["rows"]:
        if row["available"] and (precision is None or row["precision"] == precision):
            return row
    raise RuntimeError("mutation requires an available row")


def _first_available_control(report: dict[str, object]) -> dict[str, object]:
    for control, row in zip(report["control_table"], report["rows"], strict=True):
        if row["available"]:
            return control
    raise RuntimeError("mutation requires an available control row")


def _mutate_missing_row(report: dict[str, object]) -> None:
    report["rows"].pop(0)
    report["control_table"].pop(0)


def _mutate_duplicate_route(report: dict[str, object]) -> None:
    report["rows"][1]["route"] = report["rows"][0]["route"]


def _mutate_route_order(report: dict[str, object]) -> None:
    report["rows"][0]["route_order"].reverse()


def _mutate_order_index(report: dict[str, object]) -> None:
    report["rows"][0]["order_index"] += 1


def _mutate_shape(report: dict[str, object]) -> None:
    report["rows"][0]["shape"][0] += 1


def _mutate_dtype(report: dict[str, object]) -> None:
    row = _first_available(report)
    row["output_dtype"] = "float32" if row["output_dtype"] != "float32" else "float64"


def _mutate_tolerance(report: dict[str, object]) -> None:
    _first_available(report)["tolerance"] *= 2.0


def _mutate_samples_length(report: dict[str, object]) -> None:
    _first_available(report)["samples_ns"].pop()


def _mutate_min(report: dict[str, object]) -> None:
    _first_available(report)["min_ns"] += 1


def _mutate_median(report: dict[str, object]) -> None:
    row = _first_available(report)
    row["median_ns"] = row["max_ns"] + 1


def _mutate_gflops(report: dict[str, object]) -> None:
    _first_available(report)["gflops"] *= 1.01


def _mutate_control_ratio(report: dict[str, object]) -> None:
    _first_available_control(report)["latency_ratio_vs_control"] *= 1.01


def _mutate_control_speedup(report: dict[str, object]) -> None:
    _first_available_control(report)["speedup_vs_control"] *= 1.01


def _mutate_summary_count(report: dict[str, object]) -> None:
    report["summary"]["row_count"] += 1


def _mutate_summary_max_error(report: dict[str, object]) -> None:
    report["summary"]["max_relative_error_fp64"] += 1.0


def _mutate_extra_key(report: dict[str, object]) -> None:
    report["unexpected"] = True


def _mutate_nonfinite_timing(report: dict[str, object]) -> None:
    _first_available(report)["median_ns"] = float("nan")


def _mutate_within_tolerance(report: dict[str, object]) -> None:
    row = _first_available(report)
    row["within_tolerance"] = not row["within_tolerance"]


def _mutate_control_identity(report: dict[str, object]) -> None:
    report["control_table"][0]["route"] = "bogus"


def _mutate_repeats(report: dict[str, object]) -> None:
    report["config"]["repeats"] += 1


def _mutate_machine_class(report: dict[str, object]) -> None:
    report["environment"]["machine_class"] = "unsupported"


def _mutate_error_over_gate(report: dict[str, object]) -> None:
    row = _first_available(report, "fp64")
    row["relative_max_error"] = row["tolerance"] * 2.0
    row["within_tolerance"] = False
    values = [
        candidate["relative_max_error"]
        for candidate in report["rows"]
        if candidate["available"] and candidate["precision"] == "fp64"
    ]
    report["summary"]["max_relative_error_fp64"] = max(values)
    report["summary"]["all_numerical_gates_passed"] = all(
        candidate["within_tolerance"] for candidate in report["rows"] if candidate["available"]
    )


def _mutate_duration_over_budget(report: dict[str, object]) -> None:
    report["summary"]["duration_s"] = report["config"]["max_duration_s"] * 2.0
    report["summary"]["duration_within_budget"] = False


MUTATIONS: tuple[tuple[str, str, Callable[[dict[str, object]], None], str], ...] = (
    ("missing_row", "delete one benchmark row and its control row", _mutate_missing_row, "INVALID"),
    ("duplicate_route", "replace a route with another route from the same group", _mutate_duplicate_route, "INVALID"),
    ("route_order_drift", "reverse the declared route order", _mutate_route_order, "INVALID"),
    ("order_index_drift", "increment order_index", _mutate_order_index, "INVALID"),
    ("shape_drift", "change one matrix dimension", _mutate_shape, "INVALID"),
    ("dtype_drift", "change an available row output dtype", _mutate_dtype, "INVALID"),
    ("tolerance_drift", "double a row tolerance", _mutate_tolerance, "INVALID"),
    ("samples_length_drift", "remove one timing sample", _mutate_samples_length, "INVALID"),
    ("min_timing_drift", "increment min_ns without changing samples", _mutate_min, "INVALID"),
    ("median_timing_drift", "move median_ns outside the sample range", _mutate_median, "INVALID"),
    ("gflops_drift", "multiply GFLOPs by 1.01", _mutate_gflops, "INVALID"),
    ("control_ratio_drift", "multiply latency ratio by 1.01", _mutate_control_ratio, "INVALID"),
    ("control_speedup_drift", "multiply speedup by 1.01", _mutate_control_speedup, "INVALID"),
    ("summary_count_drift", "increment summary row_count", _mutate_summary_count, "INVALID"),
    ("summary_max_error_drift", "increment summary max FP64 error", _mutate_summary_max_error, "INVALID"),
    ("extra_top_level_key", "add an unexpected top-level key", _mutate_extra_key, "INVALID"),
    ("nonfinite_timing", "replace median_ns with NaN", _mutate_nonfinite_timing, "INVALID"),
    ("within_tolerance_drift", "toggle within_tolerance", _mutate_within_tolerance, "INVALID"),
    ("control_identity_drift", "change a control row route", _mutate_control_identity, "INVALID"),
    ("repeats_drift", "increment config.repeats without adding samples", _mutate_repeats, "INVALID"),
    ("machine_class_drift", "set environment.machine_class to an unsupported value", _mutate_machine_class, "INVALID"),
    ("error_over_gate", "set an FP64 error above tolerance and refresh summary", _mutate_error_over_gate, "FAIL"),
    ("duration_over_budget", "set duration above budget and refresh flag", _mutate_duration_over_budget, "FAIL"),
)


def _report_sha256(report: object) -> str:
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit_report(report: object, *, run_mutations: bool = True) -> dict[str, object]:
    """Return a baseline verdict plus predeclared single-point mutation probes."""
    baseline = _evaluate(report)
    probes: list[dict[str, object]] = []
    if run_mutations and baseline["status"] != "INVALID":
        for name, description, mutator, expected in MUTATIONS:
            broken = copy.deepcopy(report)
            mutator(broken)
            observed = _evaluate(broken)
            probes.append(
                {
                    "name": name,
                    "description": description,
                    "expected_status": expected,
                    "observed_status": observed["status"],
                    "caught": observed["status"] == expected,
                    "error": observed["error"],
                }
            )
    caught = sum(bool(probe["caught"]) for probe in probes)
    overall = (
        "PASS"
        if baseline["status"] == "PASS" and probes and caught == len(probes)
        else "FAIL"
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "t08_micro_independent_audit",
        "report_sha256": _report_sha256(report),
        "baseline": baseline,
        "mutation_probes": probes,
        "mutation_summary": {
            "total": len(probes),
            "caught": caught,
            "survived": len(probes) - caught,
        },
        "overall": overall,
    }


def render_markdown(result: dict[str, object]) -> str:
    baseline = result["baseline"]
    summary = baseline.get("summary") or {}
    lines = [
        "# T08 micro benchmark independent audit",
        "",
        f"- Overall: **{result['overall']}**",
        f"- Report SHA256: `{result['report_sha256']}`",
        f"- Baseline status: **{baseline['status']}**",
        f"- Rows: {summary.get('row_count', 'n/a')}",
        f"- Available routes: {summary.get('available_count', 'n/a')}",
        f"- Duration (s): {summary.get('duration_s', 'n/a')}",
        f"- Max FP64 relative error: {summary.get('max_relative_error_fp64', 'n/a')}",
        f"- Max BF16 relative error: {summary.get('max_relative_error_bf16', 'n/a')}",
        "",
        "## Mutation probes",
        "",
        "| Mutation | Expected | Observed | Caught |",
        "|---|---:|---:|---:|",
    ]
    for probe in result["mutation_probes"]:
        lines.append(
            f"| {probe['name']} | {probe['expected_status']} | {probe['observed_status']} | {probe['caught']} |"
        )
    mutation_summary = result["mutation_summary"]
    lines.extend(
        [
            "",
            f"Caught {mutation_summary['caught']}/{mutation_summary['total']} predeclared mutations; "
            f"survived {mutation_summary['survived']}.",
            "",
            "The audit reconstructs the expected 18-row route matrix and independently recomputes "
            "timing summaries, GFLOPs, control ratios, and report summary fields.",
            "",
            "## Reproduce",
            "",
            "```bash",
            "python tools/theme_siteadapt_1229_1733_34_t08_audit.py \\",
            "  --report docs/theme-siteadapt-1229-1733-34_t08_baseline.json \\",
            "  --out docs/theme-siteadapt-1229-1733-34_t08_audit.json \\",
            "  --markdown docs/theme-siteadapt-1229-1733-34_t08_audit.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, help="T08 microbenchmark JSON report")
    parser.add_argument("--out", required=True, help="audit JSON output path")
    parser.add_argument("--markdown", help="optional Markdown output path")
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    result = audit_report(report)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown:
        markdown = Path(args.markdown)
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(render_markdown(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "overall": result["overall"],
                "baseline": result["baseline"]["status"],
                "mutations_caught": result["mutation_summary"]["caught"],
                "mutations_total": result["mutation_summary"]["total"],
                "out": str(out),
            },
            allow_nan=False,
        )
    )
    return 0 if result["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
