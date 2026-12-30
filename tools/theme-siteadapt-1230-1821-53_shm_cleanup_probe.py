#!/usr/bin/env python3
"""Reproduce and guard shared-memory setup cleanup in the SME FP64 app benchmark."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import multiprocessing.shared_memory as shared_memory
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "src", ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from benchmarks import sme_f64_gemm_benchmark as benchmark


class InjectedAllocationFailure(RuntimeError):
    """Raised at a predeclared shared-memory allocation call."""


def _attachable_names(names: list[str]) -> list[str]:
    """Return names still present, unlinking them so a failed probe stays clean."""
    remaining: list[str] = []
    for name in names:
        try:
            segment = shared_memory.SharedMemory(name=name)
        except FileNotFoundError:
            continue
        remaining.append(name)
        segment.close()
        segment.unlink()
    return remaining


def run_allocation_failure(fail_at: int, processes: int = 2) -> dict[str, object]:
    """Inject one allocation failure and report every segment left behind."""
    if isinstance(fail_at, bool) or not isinstance(fail_at, int) or fail_at < 1:
        raise ValueError("fail_at must be a positive integer")
    real_shared_memory = shared_memory.SharedMemory
    created: list[str] = []
    calls = 0
    failure = InjectedAllocationFailure(f"injected allocation failure at call {fail_at}")

    def factory(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise failure
        segment = real_shared_memory(*args, **kwargs)
        created.append(segment.name)
        return segment

    children_before = {proc.pid for proc in multiprocessing.active_children()}
    shared_memory.SharedMemory = factory
    try:
        try:
            benchmark.run_app_once(
                L=4.0,
                P=processes,
                threads=1,
                steps=40,
                warmup=0,
                enabled=False,
                tag="off",
            )
        except InjectedAllocationFailure as exc:
            exception_identity = exc is failure
            error_type = type(exc).__name__
        else:
            exception_identity = False
            error_type = None
    finally:
        shared_memory.SharedMemory = real_shared_memory

    leaks = _attachable_names(created)
    children_after = {proc.pid for proc in multiprocessing.active_children()}
    expected_created = fail_at - 1
    return {
        "fail_at": fail_at,
        "processes": processes,
        "created_count": len(created),
        "expected_created_count": expected_created,
        "leaked_names": leaks,
        "exception_identity": exception_identity,
        "error_type": error_type,
        "workers_started": sorted(children_after - children_before),
        "passed": (
            len(created) == expected_created
            and leaks == []
            and exception_identity
            and error_type == "InjectedAllocationFailure"
            and children_after == children_before
        ),
    }


def run_legal() -> dict[str, object]:
    """Run the small legal arm and retain only deterministic numerical fields."""
    record = benchmark.run_app_once(
        L=4.0,
        P=1,
        threads=1,
        steps=40,
        warmup=0,
        enabled=False,
        tag="off",
    )
    keys = (
        "kind",
        "tag",
        "L",
        "P",
        "grid",
        "cells",
        "steps",
        "warmup",
        "threads_per_worker",
        "dtype",
        "enabled",
        "finite",
        "native_calls",
        "fallback_calls",
    )
    result = {key: record[key] for key in keys}
    worker_keys = ("rank", "threads", "nzl", "z0", "finite", "native_calls", "fallback_calls")
    result["workers"] = [{key: worker[key] for key in worker_keys} for worker in record["workers"]]
    return result


def expected_legal() -> dict[str, object]:
    return {
        "kind": "app",
        "tag": "off",
        "L": 4.0,
        "P": 1,
        "grid": [8, 8, 24],
        "cells": 1536,
        "steps": 40,
        "warmup": 0,
        "threads_per_worker": 1,
        "dtype": "float64",
        "enabled": False,
        "finite": True,
        "native_calls": 0,
        "fallback_calls": 80,
        "workers": [
            {
                "rank": 0,
                "threads": 1,
                "nzl": 8,
                "z0": 0,
                "finite": True,
                "native_calls": 0,
                "fallback_calls": 80,
            }
        ],
    }


def run_probe() -> dict[str, object]:
    cases = [run_allocation_failure(fail_at) for fail_at in (1, 2, 3, 4)]
    legal = run_legal()
    return {
        "cases": cases,
        "legal": legal,
        "all_pass": all(bool(case["passed"]) for case in cases) and legal == expected_legal(),
    }


def validate_report(report: object) -> None:
    if not isinstance(report, dict) or set(report) != {"cases", "legal", "all_pass"}:
        raise ValueError("report must contain exactly cases, legal, and all_pass")
    cases = report["cases"]
    if not isinstance(cases, list) or [case.get("fail_at") for case in cases if isinstance(case, dict)] != [1, 2, 3, 4]:
        raise ValueError("cases must cover fail_at 1 through 4 in order")
    for case in cases:
        if not isinstance(case, dict) or case.get("passed") is not True:
            raise ValueError("every allocation-failure case must pass")
        if case.get("leaked_names") != []:
            raise ValueError("leaked shared-memory segment")
        if case.get("exception_identity") is not True:
            raise ValueError("injected exception identity was not preserved")
        if case.get("workers_started") != []:
            raise ValueError("allocation failure started a worker")
        if case.get("created_count") != case.get("expected_created_count"):
            raise ValueError("created segment count drifted")
    if report["legal"] != expected_legal():
        raise ValueError("legal numerical contract drifted")
    if report["all_pass"] is not True:
        raise ValueError("all_pass must be true")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run_probe()
    validate_report(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "all_pass": report["all_pass"],
                "allocation_failure_cases": len(report["cases"]),
                "leaked_segments": sum(len(case["leaked_names"]) for case in report["cases"]),
                "legal_finite": report["legal"]["finite"],
                "out": str(args.out),
            },
            sort_keys=True,
        )
    )
    return 0 if report["all_pass"] or not args.check else 1


if __name__ == "__main__":
    raise SystemExit(main())
