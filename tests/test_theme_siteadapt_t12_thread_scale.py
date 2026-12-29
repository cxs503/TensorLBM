from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_siteadapt_t12_thread_scale.py"

SPEC = importlib.util.spec_from_file_location("theme_siteadapt_t12_thread_scale", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _row(threads: int, median_ms: float) -> dict[str, object]:
    return {
        "threads": threads,
        "median_ms": median_ms,
        "min_ms": median_ms * 0.9,
        "max_ms": median_ms * 1.1,
    }


def _valid_report() -> dict[str, object]:
    """A structurally valid report with two thread counts and two workloads."""
    rows = [_row(1, 1.0), _row(2, 0.5)]
    return {
        "schema": MODULE.SCHEMA_VERSION,
        "threads": [1, 2],
        "repeats": 3,
        "warmup": 1,
        "gemm": [
            {
                "shape": [19, 19, 4096],
                "rows": rows,
                "recommended": {
                    "recommended_threads": 2,
                    "best_median_ms": 0.5,
                    "full_core_threads": 2,
                    "full_core_median_ms": 0.5,
                    "full_core_penalty_ratio": 1.0,
                },
            }
        ],
        "step": [
            {
                "grid": 8,
                "cells": 512,
                "rows": rows,
                "recommended": {
                    "recommended_threads": 2,
                    "best_median_ms": 0.5,
                    "full_core_threads": 2,
                    "full_core_median_ms": 0.5,
                    "full_core_penalty_ratio": 1.0,
                },
            }
        ],
    }


def test_thread_list_caps_at_allowed_cores(monkeypatch) -> None:
    """Requested counts above the affinity cap are dropped, 1..cap kept."""
    monkeypatch.setattr(MODULE, "_allowed_cores", lambda: 4)
    result = MODULE._thread_list([1, 2, 4, 8, 16, 128])
    assert result == [1, 2, 4]
    assert MODULE._thread_list([0, -1]) == []
    assert MODULE._thread_list([]) == []


def test_recommend_picks_lowest_median() -> None:
    rows = [_row(1, 3.0), _row(2, 1.0), _row(4, 2.0)]
    rec = MODULE._recommend(rows)
    assert rec["recommended_threads"] == 2
    assert rec["best_median_ms"] == 1.0
    assert rec["full_core_threads"] == 4
    assert rec["full_core_median_ms"] == 2.0
    assert rec["full_core_penalty_ratio"] == pytest.approx(2.0)


def test_validate_report_accepts_valid() -> None:
    MODULE._validate_report(_valid_report())  # must not raise


@pytest.mark.parametrize(
    "mutate,expect",
    [
        (lambda r: r.update(schema="wrong"), "schema"),
        (lambda r: r.update(threads=[]), "threads must not be empty"),
        (lambda r: r.update(threads=[1, "x"]), "positive integers"),
        (lambda r: r.update(repeats=0), "repeats"),
        (lambda r: r.update(warmup=-1), "warmup"),
        (lambda r: r["gemm"].pop(), "gemm must be a non-empty list"),
        (lambda r: r["gemm"][0].update(rows=[]), "rows must be a non-empty list"),
        (lambda r: r["gemm"][0].update(rows=[_row(1, 1.0)]), "rows but"),
        (lambda r: r["gemm"][0]["rows"][0].update(threads=0), "positive integer"),
        (lambda r: r["gemm"][0]["rows"][0].update(median_ms=-1.0), "non-negative"),
        (lambda r: r["gemm"][0]["rows"][0].update(median_ms=float("nan")), "finite"),
        (
            lambda r: r["gemm"][0]["rows"][0].update(
                min_ms=2.0, median_ms=1.0, max_ms=1.5
            ),
            "min/median/max ordering",
        ),
        (
            lambda r: r["gemm"][0]["recommended"].update(recommended_threads=3),
            "one of the tested",
        ),
        (
            lambda r: r["gemm"][0]["recommended"].update(full_core_penalty_ratio=0.5),
            ">= 1",
        ),
    ],
)
def test_validate_report_rejects_mutations(mutate, expect) -> None:
    report = _valid_report()
    mutate(report)
    with pytest.raises(ValueError, match=expect):
        MODULE._validate_report(report)


def test_worker_main_writes_valid_json(tmp_path) -> None:
    """The worker mode writes a JSON file that the parent can consume."""
    out = tmp_path / "t2.json"
    rc = MODULE._worker_main(2, repeats=3, warmup=1, seed=MODULE.DEFAULT_SEED, out_path=out)
    assert rc == 0
    worker = json.loads(out.read_text(encoding="utf-8"))
    assert worker["schema"] == MODULE.SCHEMA_VERSION
    assert worker["threads"] == 2
    assert len(worker["gemm"]) == len(MODULE.GEMM_SHAPES)
    assert len(worker["step"]) == len(MODULE.GRID_SIZES)
    for w in worker["gemm"]:
        assert len(w["rows"]) == 1
        assert w["rows"][0]["threads"] == 2
        assert w["rows"][0]["median_ms"] > 0
    for w in worker["step"]:
        assert w["rows"][0]["median_ms"] > 0


def test_run_benchmark_small_produces_valid_report() -> None:
    """A real 2-thread run yields a validated report with both workloads."""
    report = MODULE.run_benchmark(
        threads=[1, 2],
        repeats=3,
        warmup=1,
        seed=MODULE.DEFAULT_SEED,
        git_sha="a" * 40,
    )
    assert report["schema"] == MODULE.SCHEMA_VERSION
    assert report["threads"] == [1, 2]
    assert report["git_sha"] == "a" * 40
    assert len(report["gemm"]) == len(MODULE.GEMM_SHAPES)
    assert len(report["step"]) == len(MODULE.GRID_SIZES)
    for workload in report["gemm"] + report["step"]:
        assert len(workload["rows"]) == 2
        assert workload["recommended"]["recommended_threads"] in (1, 2)
        assert workload["recommended"]["full_core_penalty_ratio"] >= 1.0
        for row in workload["rows"]:
            assert row["median_ms"] > 0
            assert row["min_ms"] <= row["median_ms"] <= row["max_ms"]
    MODULE._validate_report(report)


def test_cli_worker_subprocess_roundtrip(tmp_path) -> None:
    """The CLI --worker path (what the parent actually spawns) works end to end."""
    out = tmp_path / "cli.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--worker",
            "1",
            "--repeats",
            "2",
            "--warmup",
            "1",
            "--seed",
            str(MODULE.DEFAULT_SEED),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-400:]
    worker = json.loads(out.read_text(encoding="utf-8"))
    assert worker["threads"] == 1
    assert all(math.isfinite(w["rows"][0]["median_ms"]) for w in worker["gemm"])
