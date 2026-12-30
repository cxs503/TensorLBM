#!/usr/bin/env python3
"""Reproduce and check the T12 thread-scaling wall-clock budget contract."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "theme_siteadapt_t12_thread_scale.py"
DEFAULT_OUT = (
    ROOT
    / "docs"
    / "evidence"
    / "theme-siteadapt-1230-0217-94_t12_budget"
    / "budget_probe.json"
)
BUDGETS_S = (0.0, 0.01, 0.1)
WALL_LIMIT_S = 0.2


def _load_benchmark() -> Any:
    spec = importlib.util.spec_from_file_location("t12_thread_scale", BENCHMARK)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load benchmark module: {BENCHMARK.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_budget_case(module: Any, budget_s: float) -> dict[str, Any]:
    original_run = module.subprocess.run
    spawned = 0

    def counted_run(*args: Any, **kwargs: Any) -> Any:
        nonlocal spawned
        spawned += 1
        return original_run(*args, **kwargs)

    module.subprocess.run = counted_run
    started = time.perf_counter()
    error_type = None
    error_message = None
    try:
        module.run_benchmark(
            threads=[1],
            repeats=1,
            warmup=0,
            seed=module.DEFAULT_SEED,
            git_sha="a" * 40,
            max_duration_s=budget_s,
        )
    except Exception as exc:  # evidence records the observed failure verbatim
        error_type = type(exc).__name__
        error_message = str(exc)
    finally:
        wall_s = time.perf_counter() - started
        module.subprocess.run = original_run
    return {
        "budget_s": budget_s,
        "wall_s": wall_s,
        "spawned_workers": spawned,
        "error_type": error_type,
        "error_message": error_message,
        "contract_ok": (
            error_type == "RuntimeError"
            and spawned == 0
            and wall_s < WALL_LIMIT_S
            and "budget" in (error_message or "").lower()
        ),
    }


def _run_legal_case(module: Any) -> dict[str, Any]:
    started = time.perf_counter()
    report = module.run_benchmark(
        threads=[1],
        repeats=1,
        warmup=0,
        seed=module.DEFAULT_SEED,
        git_sha="a" * 40,
        max_duration_s=30.0,
    )
    wall_s = time.perf_counter() - started
    module._validate_report(report)
    workloads = list(report["gemm"]) + list(report["step"])
    sample_counts = [len(row["samples_ms"]) for workload in workloads for row in workload["rows"]]
    expected_samples = [report["repeats"]] * len(sample_counts)
    return {
        "wall_s": wall_s,
        "schema": report["schema"],
        "threads": report["threads"],
        "repeats": report["repeats"],
        "warmup": report["warmup"],
        "sample_counts": sample_counts,
        "expected_sample_counts": expected_samples,
        "workload_count": len(workloads),
        "contract_ok": (
            report["schema"] == module.SCHEMA_VERSION
            and report["threads"] == [1]
            and sample_counts == expected_samples
            and len(workloads) == len(module.GEMM_SHAPES) + len(module.GRID_SIZES)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="exit 1 when the contract is violated")
    args = parser.parse_args()

    module = _load_benchmark()
    budget_cases = [_run_budget_case(module, budget) for budget in BUDGETS_S]
    legal_case = _run_legal_case(module)
    payload = {
        "schema": "tensorlbm.siteadapt.t12.budget_probe.v1",
        "benchmark_schema": module.SCHEMA_VERSION,
        "benchmark_sha256": hashlib.sha256(BENCHMARK.read_bytes()).hexdigest(),
        "budgets_s": list(BUDGETS_S),
        "wall_limit_s": WALL_LIMIT_S,
        "budget_cases": budget_cases,
        "legal_case": legal_case,
        "all_contracts_ok": all(case["contract_ok"] for case in budget_cases)
        and legal_case["contract_ok"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    if args.check and not payload["all_contracts_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
