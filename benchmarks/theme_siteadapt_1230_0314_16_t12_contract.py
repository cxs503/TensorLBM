#!/usr/bin/env python3
"""Reproduce and gate the thread-scaling benchmark input/evidence contract.

The probe never runs a numerical worker.  It replaces the subprocess boundary
with a sentinel, so ``worker_reached`` means the parent accepted the configured
input and attempted to start a worker.  A separate duplicate-artifact probe
writes deterministic worker JSON files to show whether two requested thread
counts can alias the same temporary output path.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "benchmarks" / "theme_siteadapt_t12_thread_scale.py"
SCHEMA = "tensorlbm.siteadapt.t12.contract_probe.v1"
MIN_SEED = -(1 << 63)
MAX_SEED = (1 << 64) - 1


class WorkerReached(RuntimeError):
    pass


def _load_target() -> Any:
    spec = importlib.util.spec_from_file_location("t12_contract_target", TARGET)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _invalid_cases() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("threads_empty", {"threads": []}),
        ("threads_zero", {"threads": [0]}),
        ("threads_negative", {"threads": [-1]}),
        ("threads_bool", {"threads": [True]}),
        ("threads_float", {"threads": [1.0]}),
        ("threads_string", {"threads": ["1"]}),
        ("threads_none_element", {"threads": [None]}),
        ("threads_duplicate", {"threads": [1, 1]}),
        ("threads_duplicate_above_cap", {"threads": [8, 8]}),
        ("threads_tuple", {"threads": (1, 2)}),
        ("threads_all_above_cap", {"threads": [8]}),
        ("threads_mixed_valid_invalid", {"threads": [1, 0]}),
        ("repeats_zero", {"repeats": 0}),
        ("repeats_negative", {"repeats": -1}),
        ("repeats_bool", {"repeats": True}),
        ("repeats_float", {"repeats": 1.0}),
        ("repeats_string", {"repeats": "1"}),
        ("warmup_negative", {"warmup": -1}),
        ("warmup_bool", {"warmup": False}),
        ("warmup_float", {"warmup": 1.0}),
        ("warmup_string", {"warmup": "1"}),
        ("seed_bool", {"seed": True}),
        ("seed_float", {"seed": 1.0}),
        ("seed_string", {"seed": "1"}),
        ("seed_below_range", {"seed": MIN_SEED - 1}),
        ("seed_above_range", {"seed": MAX_SEED + 1}),
        ("git_sha_empty", {"git_sha": ""}),
        ("git_sha_short", {"git_sha": "a" * 39}),
        ("git_sha_long", {"git_sha": "a" * 41}),
        ("git_sha_uppercase", {"git_sha": "A" * 40}),
        ("git_sha_nonhex", {"git_sha": "g" * 40}),
        ("git_sha_int", {"git_sha": 123}),
        ("git_sha_bool", {"git_sha": True}),
        ("max_duration_bool", {"max_duration_s": True}),
        ("max_duration_nan", {"max_duration_s": float("nan")}),
        ("max_duration_inf", {"max_duration_s": float("inf")}),
    ]


def _valid_cases() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("minimal", {"threads": [1], "repeats": 1, "warmup": 0, "seed": 0}),
        ("unsorted_threads", {"threads": [2, 1], "repeats": 1, "warmup": 0}),
        ("capped_threads", {"threads": [1, 8], "repeats": 1, "warmup": 0}),
        ("seed_min", {"threads": [1], "repeats": 1, "warmup": 0, "seed": MIN_SEED}),
        ("seed_max", {"threads": [1], "repeats": 1, "warmup": 0, "seed": MAX_SEED}),
        ("git_sha_lower", {"threads": [1], "repeats": 1, "warmup": 0, "git_sha": "a" * 40}),
        ("duration", {"threads": [1], "repeats": 1, "warmup": 0, "max_duration_s": 1.0}),
        ("warmup_repeats", {"threads": [1], "repeats": 3, "warmup": 2}),
        ("affinity_cap", {"threads": [4], "repeats": 1, "warmup": 0}),
        ("default_seed", {"threads": [1], "repeats": 1, "warmup": 0, "seed": 20261229}),
    ]


def _probe_configuration(module: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    temp_calls = 0
    worker_calls = 0
    real_temp = module.tempfile.TemporaryDirectory

    def counted_temp(*args: Any, **temp_kwargs: Any) -> Any:
        nonlocal temp_calls
        temp_calls += 1
        return real_temp(*args, **temp_kwargs)

    def stop_worker(*args: Any, **worker_kwargs: Any) -> Any:
        nonlocal worker_calls
        worker_calls += 1
        raise WorkerReached("worker boundary reached")

    old_allowed = module._allowed_cores
    old_subprocess_run = subprocess.run
    module._allowed_cores = lambda: 4
    module.tempfile.TemporaryDirectory = counted_temp
    module.subprocess.run = stop_worker
    try:
        try:
            module.run_benchmark(**kwargs)
        except WorkerReached:
            status = "worker_reached"
            error = None
        except ValueError as exc:
            status = "early_value_error"
            error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # pragma: no cover - diagnostic path
            status = "early_other"
            error = f"{type(exc).__name__}: {exc}"
        else:  # pragma: no cover - the sentinel must interrupt the parent
            status = "returned"
            error = None
    finally:
        module.subprocess.run = old_subprocess_run
        module.tempfile.TemporaryDirectory = real_temp
        module._allowed_cores = old_allowed
    return {
        "status": status,
        "error": error,
        "tempdir_calls": temp_calls,
        "worker_calls": worker_calls,
    }


def _row(threads: int, samples: list[float], **extra: Any) -> dict[str, Any]:
    return {
        "threads": threads,
        "median_ms": float(statistics.median(samples)),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
        **extra,
    }


def _recommend(rows: list[dict[str, Any]]) -> dict[str, Any]:
    best = min(rows, key=lambda row: float(row["median_ms"]))
    full = max(rows, key=lambda row: int(row["threads"]))
    return {
        "recommended_threads": int(best["threads"]),
        "best_median_ms": float(best["median_ms"]),
        "full_core_threads": int(full["threads"]),
        "full_core_median_ms": float(full["median_ms"]),
        "full_core_penalty_ratio": float(full["median_ms"]) / float(best["median_ms"]),
    }


def _valid_report() -> dict[str, Any]:
    gemm_rows = [
        _row(1, [0.9, 1.0, 1.1], shape=[19, 19, 4096]),
        _row(2, [0.4, 0.5, 0.6], shape=[19, 19, 4096]),
    ]
    step_rows = [
        _row(1, [2.9, 3.0, 3.1], grid=8, cells=512),
        _row(2, [1.4, 1.5, 1.6], grid=8, cells=512),
    ]
    return {
        "schema": "tensorlbm.siteadapt.t12.thread_scale.v1",
        "machine_class": "other",
        "git_sha": "a" * 40,
        "generated_at": "2026-12-30T00:00:00+00:00",
        "threads": [1, 2],
        "repeats": 3,
        "warmup": 1,
        "seed": 20261229,
        "duration_s": 1.0,
        "gemm": [
            {"shape": [19, 19, 4096], "rows": gemm_rows, "recommended": _recommend(gemm_rows)}
        ],
        "step": [
            {"grid": 8, "cells": 512, "rows": step_rows, "recommended": _recommend(step_rows)}
        ],
    }


def _set(data: dict[str, Any], path: list[Any], value: Any) -> None:
    cursor = data
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value


def _evidence_mutations() -> list[tuple[str, Callable[[dict[str, Any]], None]]]:
    def duplicate_threads(report: dict[str, Any]) -> None:
        report["threads"] = [1, 1]
        for section in ("gemm", "step"):
            report[section][0]["rows"][1]["threads"] = 1
            report[section][0]["recommended"]["recommended_threads"] = 1

    return [
        ("duplicate_threads", duplicate_threads),
        ("duplicate_row_threads", lambda r: _set(r, ["gemm", 0, "rows", 1, "threads"], 1)),
        ("row_thread_not_tested", lambda r: _set(r, ["gemm", 0, "rows", 1, "threads"], 3)),
        ("samples_short", lambda r: r["gemm"][0]["rows"][0]["samples_ms"].pop()),
        ("samples_nonfinite", lambda r: _set(r, ["gemm", 0, "rows", 0, "samples_ms", 0], float("nan"))),
        ("median_mismatch", lambda r: _set(r, ["gemm", 0, "rows", 0, "median_ms"], 9.0)),
        ("min_mismatch", lambda r: _set(r, ["gemm", 0, "rows", 0, "min_ms"], 0.0)),
        ("max_mismatch", lambda r: _set(r, ["gemm", 0, "rows", 0, "max_ms"], 9.0)),
        ("recommended_not_argmin", lambda r: _set(r, ["gemm", 0, "recommended", "recommended_threads"], 1)),
        ("best_median_mismatch", lambda r: _set(r, ["gemm", 0, "recommended", "best_median_ms"], 9.0)),
        ("full_core_threads_mismatch", lambda r: _set(r, ["gemm", 0, "recommended", "full_core_threads"], 1)),
        ("full_core_median_mismatch", lambda r: _set(r, ["gemm", 0, "recommended", "full_core_median_ms"], 9.0)),
        ("penalty_ratio_mismatch", lambda r: _set(r, ["gemm", 0, "recommended", "full_core_penalty_ratio"], 9.0)),
        ("workload_shape_mismatch", lambda r: _set(r, ["gemm", 0, "shape"], [19, 19, 4097])),
        ("row_shape_mismatch", lambda r: _set(r, ["gemm", 0, "rows", 0, "shape"], [19, 19, 4097])),
        ("workload_grid_mismatch", lambda r: _set(r, ["step", 0, "grid"], 9)),
        ("workload_cells_mismatch", lambda r: _set(r, ["step", 0, "cells"], 513)),
        ("git_sha_invalid", lambda r: _set(r, ["git_sha"], "bad")),
        ("seed_invalid", lambda r: _set(r, ["seed"], True)),
        ("duration_invalid", lambda r: _set(r, ["duration_s"], float("inf"))),
    ]


def _probe_evidence(module: Any) -> list[dict[str, Any]]:
    rows = []
    for name, mutate in _evidence_mutations():
        report = _valid_report()
        mutate(report)
        try:
            module._validate_report(report)
        except ValueError as exc:
            status = "rejected"
            error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # pragma: no cover - diagnostic path
            status = "crashed"
            error = f"{type(exc).__name__}: {exc}"
        else:
            status = "accepted"
            error = None
        rows.append({"name": name, "status": status, "error": error})
    return rows


def _fake_worker_json(module: Any) -> dict[str, Any]:
    return {
        "gemm": [
            {
                "shape": list(shape),
                "rows": [_row(1, [1.0], shape=list(shape))],
            }
            for shape in module.GEMM_SHAPES
        ],
        "step": [
            {
                "grid": grid,
                "cells": grid**3,
                "rows": [_row(1, [1.0], grid=grid, cells=grid**3)],
            }
            for grid in module.GRID_SIZES
        ],
    }


def _probe_duplicate_artifact(module: Any) -> dict[str, Any]:
    calls: list[str] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_index = command.index("--out") + 1
        out_path = Path(command[out_index])
        calls.append(out_path.name)
        out_path.write_text(json.dumps(_fake_worker_json(module)), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    old_allowed = module._allowed_cores
    old_subprocess_run = subprocess.run
    module._allowed_cores = lambda: 4
    module.subprocess.run = fake_run
    try:
        try:
            report = module.run_benchmark(
                threads=[1, 1], repeats=1, warmup=0, git_sha="a" * 40
            )
        except ValueError as exc:
            status = "early_value_error"
            error = f"{type(exc).__name__}: {exc}"
            report = None
        else:
            status = "returned"
            error = None
    finally:
        module.subprocess.run = old_subprocess_run
        module._allowed_cores = old_allowed

    duplicate_rows = False
    identical_samples = False
    if report is not None:
        for section in ("gemm", "step"):
            rows = report[section][0]["rows"]
            duplicate_rows = duplicate_rows or len(rows) != len({row["threads"] for row in rows})
            identical_samples = identical_samples or rows[0]["samples_ms"] == rows[1]["samples_ms"]
    return {
        "status": status,
        "error": error,
        "worker_output_basenames": calls,
        "same_output_basename": bool(calls) and len(set(calls)) == 1,
        "duplicate_rows": duplicate_rows,
        "identical_samples": identical_samples,
    }


def run_probe(mode: str) -> dict[str, Any]:
    if mode not in {"before", "after"}:
        raise ValueError("mode must be 'before' or 'after'")
    module = _load_target()
    invalid = []
    for name, kwargs in _invalid_cases():
        invalid.append({"name": name, "kwargs": _json_safe(kwargs), **_probe_configuration(module, kwargs)})
    valid = []
    for name, kwargs in _valid_cases():
        valid.append({"name": name, "kwargs": _json_safe(kwargs), **_probe_configuration(module, kwargs)})
    evidence = _probe_evidence(module)
    duplicate = _probe_duplicate_artifact(module)
    summary = {
        "invalid_total": len(invalid),
        "invalid_early_value_error": sum(row["status"] == "early_value_error" for row in invalid),
        "invalid_worker_reached": sum(row["status"] == "worker_reached" for row in invalid),
        "invalid_early_other": sum(row["status"] == "early_other" for row in invalid),
        "valid_total": len(valid),
        "valid_worker_reached": sum(row["status"] == "worker_reached" for row in valid),
        "evidence_total": len(evidence),
        "evidence_rejected": sum(row["status"] == "rejected" for row in evidence),
        "evidence_accepted": sum(row["status"] == "accepted" for row in evidence),
        "evidence_crashed": sum(row["status"] == "crashed" for row in evidence),
        "duplicate_artifact_status": duplicate["status"],
    }
    return {
        "schema": SCHEMA,
        "mode": mode,
        "sources": {"target_sha256": _sha256(TARGET), "probe_sha256": _sha256(Path(__file__))},
        "design": {
            "invalid_cases": len(invalid),
            "valid_cases": len(valid),
            "evidence_mutations": len(evidence),
            "affinity_cap_for_probe": 4,
            "worker_boundary": "sentinel only; no numerical worker is executed",
        },
        "invalid": invalid,
        "valid": valid,
        "evidence_mutations": evidence,
        "duplicate_artifact": duplicate,
        "summary": summary,
    }


def check_report(report: dict[str, Any]) -> None:
    if report.get("schema") != SCHEMA or report.get("mode") != "after":
        raise ValueError("check requires an after-mode probe report")
    current = run_probe("after")
    if report["sources"] != current["sources"]:
        raise ValueError("source hashes do not match the current files")
    if report["design"] != current["design"]:
        raise ValueError("probe design does not match the current design")
    if report["summary"] != current["summary"]:
        raise ValueError("probe summary is not exactly reproducible")
    if report["invalid"] != current["invalid"] or report["valid"] != current["valid"]:
        raise ValueError("configuration outcomes are not exactly reproducible")
    if report["evidence_mutations"] != current["evidence_mutations"]:
        raise ValueError("evidence mutation outcomes are not exactly reproducible")
    if report["duplicate_artifact"] != current["duplicate_artifact"]:
        raise ValueError("duplicate-artifact outcome is not exactly reproducible")
    summary = current["summary"]
    if summary["invalid_early_value_error"] != 36 or summary["invalid_worker_reached"] != 0:
        raise ValueError("invalid configurations are not all rejected before workers")
    if summary["valid_worker_reached"] != 10:
        raise ValueError("valid configurations do not all reach the worker boundary")
    if summary["evidence_rejected"] != summary["evidence_total"]:
        raise ValueError("evidence mutations were not all rejected")
    if summary["evidence_accepted"] or summary["evidence_crashed"]:
        raise ValueError("evidence verifier accepted or crashed on a mutation")
    if summary["duplicate_artifact_status"] != "early_value_error":
        raise ValueError("duplicate thread artifact was not rejected")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("before", "after"), default="after")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check is not None:
        report = json.loads(args.check.read_text(encoding="utf-8"))
        check_report(report)
        print(json.dumps({"check": "PASS", "summary": report["summary"]}, sort_keys=True))
        return 0
    report = run_probe(args.mode)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
        print(json.dumps({"mode": args.mode, "summary": report["summary"]}, sort_keys=True))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
