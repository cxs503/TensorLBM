#!/usr/bin/env python3
"""Fault-injection probe for per-call output writes in the T08 GEMM microbenchmark.

The probe is not a performance measurement.  It replaces one route at a time
with a deterministic writer that either stops writing after a predeclared call
or keeps writing correctly, then checks whether the benchmark rejects the
broken route before producing a timing row.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import torch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks/t08_cpu_gemm_micro_history/theme_siteadapt_t08_micro.py"
TASK_KEY = "theme-siteadapt-1230-1346-04"
SCHEMA = "tensorlbm.siteadapt.t08.write-witness-probe.v1"
NO_WRITE_CASES = 18
LEGAL_CONTROLS = 6
FAIL_POSITIONS = (2, 3, 4)
FAIL_LABELS = {2: "warmup", 3: "timed_1", 4: "timed_2"}
ROUTES = (
    ("fp64", "torch_mm"),
    ("fp64", "small_k"),
    ("fp64", "sme_f64"),
    ("bf16_fp32_accum", "torch_fp32_accum"),
    ("bf16_fp32_accum", "torch_bf16"),
    ("bf16_fp32_accum", "sme_bf16_fp32_accum"),
)


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("_t08_write_witness_benchmark", BENCHMARK)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load T08 benchmark")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _CallState:
    def __init__(self) -> None:
        self.calls = 0


@contextmanager
def _route_writer(
    benchmark,
    precision: str,
    route: str,
    fail_at_call: int | None,
) -> Iterator[_CallState]:
    """Install one deterministic route writer and restore it on exit."""
    state = _CallState()

    if precision == "fp64" and route == "torch_mm":
        original = benchmark._torch_mm_out

        def wrapped(A, X, out):
            if A.dtype == torch.float64 and X.dtype == torch.float64 and out.dtype == torch.float64:
                state.calls += 1
                if fail_at_call is not None and state.calls >= fail_at_call:
                    return True
            return original(A, X, out)

        benchmark._torch_mm_out = wrapped
        try:
            yield state
        finally:
            benchmark._torch_mm_out = original
        return

    if precision == "fp64" and route == "small_k":
        owner = benchmark.small_k_gemm
        name = "small_k_mm_out"
        original = getattr(owner, name)

        def wrapped(A, X, out):
            state.calls += 1
            if fail_at_call is not None and state.calls >= fail_at_call:
                return True
            torch.mm(A, X, out=out)
            return True

        setattr(owner, name, wrapped)
        try:
            yield state
        finally:
            setattr(owner, name, original)
        return

    if precision == "fp64" and route == "sme_f64":
        owner = benchmark.sme_f64_gemm
        name = "try_sme_f64_mm_out"
        original = getattr(owner, name)

        def wrapped(A, X, out, *, threads=None):
            state.calls += 1
            if fail_at_call is not None and state.calls >= fail_at_call:
                return True
            torch.mm(A, X, out=out)
            return True

        setattr(owner, name, wrapped)
        try:
            yield state
        finally:
            setattr(owner, name, original)
        return

    if precision == "bf16_fp32_accum" and route in {"torch_fp32_accum", "torch_bf16"}:
        original = benchmark._torch_mm_out
        target_dtype = torch.float32 if route == "torch_fp32_accum" else torch.bfloat16

        def wrapped(A, X, out):
            if A.dtype == target_dtype and X.dtype == target_dtype and out.dtype == target_dtype:
                state.calls += 1
                if fail_at_call is not None and state.calls >= fail_at_call:
                    return True
            return original(A, X, out)

        benchmark._torch_mm_out = wrapped
        try:
            yield state
        finally:
            benchmark._torch_mm_out = original
        return

    if precision == "bf16_fp32_accum" and route == "sme_bf16_fp32_accum":
        owner = benchmark.sme_bf16_gemm
        name = "try_sme_bf16_mm_out"
        original = getattr(owner, name)

        def wrapped(A, X, out, *, threads=None):
            state.calls += 1
            if fail_at_call is not None and state.calls >= fail_at_call:
                return True
            torch.mm(A.float(), X.float(), out=out)
            return True

        setattr(owner, name, wrapped)
        try:
            yield state
        finally:
            setattr(owner, name, original)
        return

    raise ValueError(f"unsupported route: {precision}/{route}")


def _run_shape(benchmark, precision: str):
    if precision == "fp64":
        return benchmark._run_fp64_shape(
            (8, 19, 16), threads=1, repeats=3, warmup=1, seed=20261230, shift=0
        )
    return benchmark._run_bf16_shape(
        (8, 38, 16), threads=1, repeats=3, warmup=1, seed=20261230, shift=1
    )


def run_case(
    benchmark,
    precision: str,
    route: str,
    *,
    fail_at_call: int | None,
) -> dict[str, object]:
    """Run one fault-injection or legal-control case."""
    record: dict[str, object] = {
        "precision": precision,
        "route": route,
        "fail_at_call": fail_at_call,
        "failure_position": FAIL_LABELS.get(fail_at_call, "none"),
    }
    with _route_writer(benchmark, precision, route, fail_at_call) as state:
        try:
            rows = _run_shape(benchmark, precision)
        except AssertionError as exc:
            record.update(
                {
                    "accepted": False,
                    "rejected": True,
                    "error": str(exc),
                    "route_calls": state.calls,
                }
            )
            return record
        row = next(item for item in rows if item["route"] == route)
        record.update(
            {
                "accepted": bool(row["available"]),
                "rejected": not bool(row["available"]),
                "route_calls": state.calls,
                "within_tolerance": bool(row.get("within_tolerance", False)),
                "relative_max_error": row.get("relative_max_error"),
                "median_ns": row.get("median_ns"),
            }
        )
        return record


def run_probes(benchmark=None) -> dict[str, object]:
    benchmark = benchmark or _load_benchmark()
    failures = [
        run_case(benchmark, precision, route, fail_at_call=position)
        for precision, route in ROUTES
        for position in FAIL_POSITIONS
    ]
    controls = [
        run_case(benchmark, precision, route, fail_at_call=None)
        for precision, route in ROUTES
    ]
    rejected = sum(bool(case["rejected"]) for case in failures)
    legal_passed = sum(
        bool(case["accepted"]) and bool(case["within_tolerance"]) for case in controls
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": {
            "path": str(BENCHMARK.relative_to(ROOT)),
            "sha256": _sha256(BENCHMARK),
        },
        "probe": {
            "path": str(Path(__file__).resolve().relative_to(ROOT)),
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "config": {
            "threads": 1,
            "repeats": 3,
            "warmup": 1,
            "seed": 20261230,
            "fail_positions": list(FAIL_POSITIONS),
        },
        "no_write_cases": failures,
        "legal_controls": controls,
        "summary": {
            "no_write_count": len(failures),
            "no_write_rejected": rejected,
            "no_write_false_accepts": len(failures) - rejected,
            "legal_control_count": len(controls),
            "legal_control_passed": legal_passed,
            "status": "PASS" if rejected == NO_WRITE_CASES and legal_passed == LEGAL_CONTROLS else "FAIL",
        },
    }


def validate_report(report: object) -> None:
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise ValueError("invalid probe schema")
    if report.get("task_key") != TASK_KEY:
        raise ValueError("invalid task key")
    summary = report.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("missing summary")
    expected = {
        "no_write_count": NO_WRITE_CASES,
        "no_write_rejected": NO_WRITE_CASES,
        "no_write_false_accepts": 0,
        "legal_control_count": LEGAL_CONTROLS,
        "legal_control_passed": LEGAL_CONTROLS,
        "status": "PASS",
    }
    if summary != expected:
        raise ValueError("probe summary does not match the fixed-runner contract")
    failures = report.get("no_write_cases")
    controls = report.get("legal_controls")
    if not isinstance(failures, list) or len(failures) != NO_WRITE_CASES:
        raise ValueError("invalid no-write case list")
    if not isinstance(controls, list) or len(controls) != LEGAL_CONTROLS:
        raise ValueError("invalid legal-control list")
    if not all(case.get("rejected") is True and case.get("accepted") is False for case in failures):
        raise ValueError("a no-write case was not rejected")
    if not all(case.get("accepted") is True and case.get("within_tolerance") is True for case in controls):
        raise ValueError("a legal control was not accepted")
    benchmark = report.get("benchmark")
    if not isinstance(benchmark, dict) or benchmark.get("sha256") != _sha256(BENCHMARK):
        raise ValueError("benchmark source hash does not match the current worktree")
    probe = report.get("probe")
    if not isinstance(probe, dict) or probe.get("sha256") != _sha256(Path(__file__).resolve()):
        raise ValueError("probe source hash does not match the current worktree")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        report = json.loads(args.check.read_text(encoding="utf-8"))
        validate_report(report)
        print(json.dumps({"ok": True, "summary": report["summary"]}, ensure_ascii=False))
        return 0
    if args.output is None:
        parser.error("--output is required unless --check is used")
    report = run_probes()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0 if report["summary"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
