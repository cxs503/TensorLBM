#!/usr/bin/env python3
"""Probe the SME GEMM benchmark timing-availability contract.

The probes use scripted call results only to exercise benchmark control flow.
They are not performance measurements and do not stand in for solver evidence.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "theme-siteadapt-1230-0126-67-sme-timing-contract/v1"
BENCHMARKS = {
    "fp64": ROOT / "benchmarks" / "sme_f64_gemm_benchmark.py",
    "bf16": ROOT / "benchmarks" / "sme_bf16_gemm_benchmark.py",
}
FAILURE_CASES = (
    ("warmup", "first"),
    ("warmup", "later"),
    ("timing", "first"),
    ("timing", "later"),
)


def load_benchmark(name: str) -> Any:
    path = BENCHMARKS[name]
    spec = importlib.util.spec_from_file_location(f"_timing_contract_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load benchmark {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_failure_probe(module: Any, phase: str, position: str) -> dict[str, Any]:
    if phase not in {"warmup", "timing"} or position not in {"first", "later"}:
        raise ValueError("unknown failure probe")
    warmup = 2 if phase == "warmup" else 1
    fail_at = {"first": 1, "later": 2}[position] if phase == "warmup" else {
        "first": 2,
        "later": 3,
    }[position]
    calls = 0

    def route() -> bool:
        nonlocal calls
        calls += 1
        return calls != fail_at

    row: dict[str, Any] = {
        "phase": phase,
        "position": position,
        "fail_at_call": fail_at,
        "warmup": warmup,
        "repeats": 2,
    }
    try:
        result = module._measure(route, repeats=2, warmup=warmup)
    except AssertionError as exc:
        row.update(
            {
                "raised": True,
                "error": str(exc),
                "calls": calls,
                "rejected": True,
            }
        )
    else:
        row.update(
            {
                "raised": False,
                "calls": calls,
                "rejected": False,
                "returned_median_s": result["median_s"],
                "returned_samples_s": result["samples_s"],
            }
        )
    return row


def run_legal_probe(module: Any, return_value: bool | None) -> dict[str, Any]:
    calls = 0

    def route() -> bool | None:
        nonlocal calls
        calls += 1
        return return_value

    result = module._measure(route, repeats=3, warmup=2)
    samples = result["samples_s"]
    finite_positive = all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(float(value)) and value > 0.0
        for value in samples
    )
    return {
        "return_value": return_value,
        "calls": calls,
        "sample_count": len(samples),
        "finite_positive": finite_positive,
        "median_matches": result["median_s"] == statistics.median(samples),
        "min_matches": result["min_s"] == min(samples),
        "max_matches": result["max_s"] == max(samples),
        "passed": calls == 5
        and len(samples) == 3
        and finite_positive
        and result["median_s"] == statistics.median(samples)
        and result["min_s"] == min(samples)
        and result["max_s"] == max(samples),
    }


def run_probes() -> dict[str, Any]:
    modules = {name: load_benchmark(name) for name in BENCHMARKS}
    failures: list[dict[str, Any]] = []
    legal: list[dict[str, Any]] = []
    for name, module in modules.items():
        for phase, position in FAILURE_CASES:
            row = {"benchmark": name, **run_failure_probe(module, phase, position)}
            if row["raised"]:
                expected = "during warmup" if phase == "warmup" else "during timing"
                row["expected_message"] = expected in row["error"]
            else:
                row["expected_message"] = False
            failures.append(row)
        for return_value in (None, True):
            legal.append(
                {
                    "benchmark": name,
                    **run_legal_probe(module, return_value),
                }
            )
    summary = {
        "failure_cases": len(failures),
        "failure_rejected": sum(row["rejected"] for row in failures),
        "failure_false_accepts": sum(not row["rejected"] for row in failures),
        "expected_messages": sum(row["expected_message"] for row in failures),
        "legal_controls": len(legal),
        "legal_passed": sum(row["passed"] for row in legal),
        "status": "PASS"
        if all(row["rejected"] and row["expected_message"] for row in failures)
        and all(row["passed"] for row in legal)
        else "FAIL",
    }
    return {
        "schema": SCHEMA,
        "kind": "benchmark_contract_probe",
        "is_performance_measurement": False,
        "summary": summary,
        "failures": failures,
        "legal_controls": legal,
    }


def validate_report(report: dict[str, Any]) -> None:
    if set(report) != {
        "schema",
        "kind",
        "is_performance_measurement",
        "summary",
        "failures",
        "legal_controls",
    }:
        raise ValueError("unexpected top-level fields")
    if report["schema"] != SCHEMA or report["kind"] != "benchmark_contract_probe":
        raise ValueError("wrong report identity")
    if report["is_performance_measurement"] is not False:
        raise ValueError("contract probes must not be labelled performance measurements")
    failures = report["failures"]
    legal = report["legal_controls"]
    if not isinstance(failures, list) or len(failures) != 8:
        raise ValueError("expected eight failure cases")
    if not isinstance(legal, list) or len(legal) != 4:
        raise ValueError("expected four legal controls")
    seen: set[tuple[str, str, str]] = set()
    for row in failures:
        key = (row["benchmark"], row["phase"], row["position"])
        if key in seen:
            raise ValueError("duplicate failure case")
        seen.add(key)
        if row["rejected"] is not True or row["raised"] is not True:
            raise ValueError("failure case was not rejected")
        if row["expected_message"] is not True:
            raise ValueError("failure message does not identify the phase")
    if len(seen) != 8:
        raise ValueError("failure coverage is incomplete")
    if any(row["passed"] is not True for row in legal):
        raise ValueError("legal control failed")
    expected_summary = {
        "failure_cases": 8,
        "failure_rejected": 8,
        "failure_false_accepts": 0,
        "expected_messages": 8,
        "legal_controls": 4,
        "legal_passed": 4,
        "status": "PASS",
    }
    if report["summary"] != expected_summary:
        raise ValueError("summary is inconsistent")


def render_markdown(report: dict[str, Any]) -> str:
    validate_report(report)
    lines = [
        "# SME GEMM timing-availability contract evidence",
        "",
        "These are scripted control-flow probes, not performance measurements.",
        "",
        "| Benchmark | Phase | Position | Rejected | Calls | Message |",
        "|---|---|---|---:|---:|---|",
    ]
    for row in report["failures"]:
        lines.append(
            f"| {row['benchmark']} | {row['phase']} | {row['position']} | "
            f"{row['rejected']} | {row['calls']} | {row['error']} |"
        )
    lines.extend(
        [
            "",
            "| Benchmark | Route return | Passed | Samples |",
            "|---|---|---:|---:|",
        ]
    )
    for row in report["legal_controls"]:
        lines.append(
            f"| {row['benchmark']} | {row['return_value']!r} | {row['passed']} | "
            f"{row['sample_count']} |"
        )
    lines.extend(
        [
            "",
            f"Summary: {report['summary']['failure_rejected']}/"
            f"{report['summary']['failure_cases']} failure cases rejected; "
            f"{report['summary']['legal_passed']}/{report['summary']['legal_controls']} "
            "legal controls passed.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        archived = json.loads(args.check.read_text(encoding="utf-8"))
        validate_report(archived)
        current = run_probes()
        validate_report(current)
        stable_archived = {
            "summary": archived["summary"],
            "failures": [
                {key: row[key] for key in ("benchmark", "phase", "position", "rejected", "calls", "expected_message")}
                for row in archived["failures"]
            ],
            "legal_controls": [
                {key: row[key] for key in ("benchmark", "return_value", "passed", "sample_count")}
                for row in archived["legal_controls"]
            ],
        }
        stable_current = {
            "summary": current["summary"],
            "failures": [
                {key: row[key] for key in ("benchmark", "phase", "position", "rejected", "calls", "expected_message")}
                for row in current["failures"]
            ],
            "legal_controls": [
                {key: row[key] for key in ("benchmark", "return_value", "passed", "sample_count")}
                for row in current["legal_controls"]
            ],
        }
        if stable_archived != stable_current:
            raise AssertionError("archived contract evidence does not reproduce")
        print(json.dumps({"ok": True, **current["summary"]}, sort_keys=True))
        return 0
    if args.output is None:
        parser.error("--output is required unless --check is used")
    report = run_probes()
    validate_report(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
