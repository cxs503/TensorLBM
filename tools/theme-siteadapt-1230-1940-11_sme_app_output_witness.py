#!/usr/bin/env python3
"""Reproduce and gate no-write/non-finite faults in the SME FP64 app benchmark."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = ROOT / "benchmarks" / "sme_f64_gemm_benchmark.py"
WORKER_PATH = ROOT / "tools" / "theme_siteadapt_1230_1940_11_app_probe_workers.py"
SCHEMA = "theme-siteadapt-1230-1940-11/v1"
STEPS = 40
WARMUP = 1
EXPECTED_CALLS = 2 * (STEPS + WARMUP)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


WORKERS = importlib.import_module("tools.theme_siteadapt_1230_1940_11_app_probe_workers")
BENCH = _load_module("theme_siteadapt_1230_1940_11_sme_f64_benchmark", BENCHMARK_PATH)


def case_specs() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for mode in ("no_write", "nonfinite"):
        for target in ("first", "second"):
            stops = (1, 2, 3, 4) if mode == "no_write" else (1, 2)
            for stop_after in stops:
                cases.append(
                    {
                        "id": f"{mode}-{target}-after-{stop_after}",
                        "mode": mode,
                        "target": target,
                        "stop_after": stop_after,
                    }
                )
    return cases


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_case(spec: dict[str, Any]) -> dict[str, Any]:
    result = BENCH.run_app_once(
        L=4.0,
        P=1,
        threads=1,
        steps=STEPS,
        warmup=WARMUP,
        enabled=False,
        tag=json.dumps(spec, sort_keys=True),
        max_wall_s=30.0,
        _worker_target=WORKERS.fault_worker,
    )
    success = "error" not in result
    error = result.get("error")
    if isinstance(error, dict):
        error = error.get("error")
    workers = result.get("workers", [])
    return {
        "id": spec["id"],
        "mode": spec["mode"],
        "target": spec["target"],
        "stop_after": spec["stop_after"],
        "success": success,
        "error": error,
        "finite": result.get("finite"),
        "reported": result.get("reported"),
        "native_calls": result.get("native_calls"),
        "fallback_calls": result.get("fallback_calls"),
        "worker_count": len(workers),
        "sample_count": len(workers[0].get("samples_s", [])) if workers else 0,
    }


def _run_legal() -> dict[str, Any]:
    result = BENCH.run_app_once(
        L=4.0,
        P=1,
        threads=1,
        steps=STEPS,
        warmup=WARMUP,
        enabled=False,
        tag="legal",
        max_wall_s=30.0,
        _worker_target=WORKERS.legal_worker,
    )
    workers = result.get("workers", [])
    return {
        "success": "error" not in result,
        "error": result.get("error"),
        "finite": result.get("finite"),
        "reported": result.get("reported"),
        "native_calls": result.get("native_calls"),
        "fallback_calls": result.get("fallback_calls"),
        "worker_count": len(workers),
        "sample_count": len(workers[0].get("samples_s", [])) if workers else 0,
        "grid": result.get("grid"),
        "steps": result.get("steps"),
        "warmup": result.get("warmup"),
    }


def run_probes() -> dict[str, Any]:
    cases = [_run_case(spec) for spec in case_specs()]
    legal = _run_legal()
    successes = [case for case in cases if case["success"]]
    finite_successes = [case for case in successes if case["finite"] is True]
    nonfinite_successes = [case for case in successes if case["finite"] is False]
    legal_passed = (
        legal["success"]
        and legal["finite"] is True
        and legal["native_calls"] == 0
        and legal["fallback_calls"] == EXPECTED_CALLS
        and legal["worker_count"] == 1
        and legal["sample_count"] == STEPS
        and legal["grid"] == [8, 8, 24]
        and legal["steps"] == STEPS
        and legal["warmup"] == WARMUP
    )
    if not successes and legal_passed:
        status = "PASS"
    elif len(successes) == len(cases):
        status = "LEGACY_FALSE_ACCEPTS"
    else:
        status = "FAIL"
    return {
        "schema": SCHEMA,
        "source_sha256": {
            "benchmarks/sme_f64_gemm_benchmark.py": _sha256(BENCHMARK_PATH),
            "tools/theme_siteadapt_1230_1940_11_app_probe_workers.py": _sha256(WORKER_PATH),
        },
        "cases": cases,
        "legal": legal,
        "summary": {
            "fault_cases": len(cases),
            "fault_successes": len(successes),
            "fault_errors": len(cases) - len(successes),
            "finite_successes": len(finite_successes),
            "nonfinite_successes": len(nonfinite_successes),
            "legal_passed": legal_passed,
            "status": status,
        },
    }


def validate_report(report: Any) -> None:
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise ValueError("unsupported report schema")
    summary = report.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("summary must be an object")
    expected = {
        "fault_cases": 12,
        "fault_successes": 0,
        "fault_errors": 12,
        "finite_successes": 0,
        "nonfinite_successes": 0,
        "legal_passed": True,
        "status": "PASS",
    }
    if summary != expected:
        raise ValueError(f"fixed report summary mismatch: {summary!r}")
    cases = report.get("cases")
    if not isinstance(cases, list) or len(cases) != 12:
        raise ValueError("fixed report must contain 12 fault cases")
    if len({case.get("id") for case in cases}) != 12:
        raise ValueError("fault case ids must be unique")
    for case in cases:
        if case.get("success") is not False or not case.get("error"):
            raise ValueError(f"fault was not rejected: {case!r}")
        if "non-finite application output" not in case["error"]:
            raise ValueError(f"unexpected fault error: {case['error']!r}")
        if case.get("reported") != 1 or case.get("worker_count") != 1:
            raise ValueError(f"fault report identity mismatch: {case!r}")
    legal = report.get("legal")
    if not isinstance(legal, dict) or legal.get("success") is not True:
        raise ValueError("legal control failed")
    if legal.get("finite") is not True or legal.get("fallback_calls") != EXPECTED_CALLS:
        raise ValueError("legal numerical/call contract changed")
    if legal.get("native_calls") != 0 or legal.get("sample_count") != STEPS:
        raise ValueError("legal route/sample contract changed")
    sources = report.get("source_sha256")
    if not isinstance(sources, dict) or set(sources) != {
        "benchmarks/sme_f64_gemm_benchmark.py",
        "tools/theme_siteadapt_1230_1940_11_app_probe_workers.py",
    }:
        raise ValueError("source hash set mismatch")
    expected_sources = {
        "benchmarks/sme_f64_gemm_benchmark.py": _sha256(BENCHMARK_PATH),
        "tools/theme_siteadapt_1230_1940_11_app_probe_workers.py": _sha256(WORKER_PATH),
    }
    if sources != expected_sources:
        raise ValueError("source hashes do not match the current probe inputs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    report = run_probes()
    if args.check:
        validate_report(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if not args.check or report["summary"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
