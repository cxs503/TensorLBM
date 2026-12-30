"""Regression tests for the T12 thread-scaling wall-clock budget."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmarks" / "theme_siteadapt_t12_thread_scale.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("t12_budget_module", BENCHMARK)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load T12 benchmark module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = _load_module()


def _forbid_spawn(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("subprocess must not be started")


def _worker_payload(module: Any, threads: int) -> dict[str, Any]:
    row = {
        "threads": threads,
        "median_ms": 1.0,
        "min_ms": 1.0,
        "max_ms": 1.0,
        "samples_ms": [1.0],
    }
    return {
        "schema": module.SCHEMA_VERSION,
        "threads": threads,
        "repeats": 1,
        "warmup": 0,
        "seed": module.DEFAULT_SEED,
        "gemm": [
            {"shape": list(shape), "rows": [dict(row, shape=list(shape))]}
            for shape in module.GEMM_SHAPES
        ],
        "step": [
            {
                "grid": grid,
                "cells": grid**3,
                "rows": [dict(row, grid=grid, cells=grid**3)],
            }
            for grid in module.GRID_SIZES
        ],
    }


def _write_worker_from_command(command: list[str]) -> None:
    out = Path(command[command.index("--out") + 1])
    threads = int(command[command.index("--worker") + 1])
    out.write_text(json.dumps(_worker_payload(MODULE, threads)), encoding="utf-8")


@pytest.mark.parametrize("budget_s", [0.0, 0.01, 0.1])
def test_small_budget_fails_before_spawn(monkeypatch: pytest.MonkeyPatch, budget_s: float) -> None:
    monkeypatch.setattr(MODULE.subprocess, "run", _forbid_spawn)
    started = time.perf_counter()
    with pytest.raises(RuntimeError, match="budget"):
        MODULE.run_benchmark(
            threads=[1],
            repeats=1,
            warmup=0,
            git_sha="a" * 40,
            max_duration_s=budget_s,
        )
    assert time.perf_counter() - started < 0.2


@pytest.mark.parametrize("budget_s", [-1.0, True, "1", float("nan"), float("inf")])
def test_invalid_budget_fails_before_spawn(
    monkeypatch: pytest.MonkeyPatch, budget_s: Any
) -> None:
    monkeypatch.setattr(MODULE.subprocess, "run", _forbid_spawn)
    with pytest.raises(ValueError, match="max_duration_s"):
        MODULE.run_benchmark(
            threads=[1],
            repeats=1,
            warmup=0,
            git_sha="a" * 40,
            max_duration_s=budget_s,
        )


def test_first_worker_timeout_becomes_budget_error(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []

    def timeout_run(*args: Any, **kwargs: Any) -> Any:
        timeouts.append(float(kwargs["timeout"]))
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(MODULE.subprocess, "run", timeout_run)
    with pytest.raises(RuntimeError, match="budget timeout") as excinfo:
        MODULE.run_benchmark(
            threads=[1],
            repeats=1,
            warmup=0,
            git_sha="a" * 40,
            max_duration_s=1.0,
        )
    assert "threads=1" in str(excinfo.value)
    assert len(timeouts) == 1
    assert 0.0 < timeouts[0] <= 1.0


def test_second_worker_timeout_uses_remaining_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MODULE, "_allowed_cores", lambda: 4)
    timeouts: list[float] = []
    calls = 0

    def first_ok_then_timeout(command: list[str], **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        timeouts.append(float(kwargs["timeout"]))
        if calls == 1:
            _write_worker_from_command(command)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(MODULE.subprocess, "run", first_ok_then_timeout)
    with pytest.raises(RuntimeError, match="budget timeout") as excinfo:
        MODULE.run_benchmark(
            threads=[1, 2],
            repeats=1,
            warmup=0,
            git_sha="a" * 40,
            max_duration_s=1.0,
        )
    assert "threads=2" in str(excinfo.value)
    assert len(timeouts) == 2
    assert 0.0 < timeouts[1] < timeouts[0] <= 1.0


def test_unbudgeted_worker_timeout_keeps_legacy_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeouts: list[float] = []

    def timeout_run(*args: Any, **kwargs: Any) -> Any:
        timeouts.append(float(kwargs["timeout"]))
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(MODULE.subprocess, "run", timeout_run)
    with pytest.raises(subprocess.TimeoutExpired):
        MODULE.run_benchmark(
            threads=[1],
            repeats=1,
            warmup=0,
            git_sha="a" * 40,
            max_duration_s=None,
        )
    assert timeouts == [MODULE.WORKER_TIMEOUT_S]


def test_post_worker_deadline_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MODULE, "_allowed_cores", lambda: 4)
    clock = iter([10.0, 10.0, 12.0])
    monkeypatch.setattr(MODULE.time, "monotonic", lambda: next(clock))

    def ok_run(command: list[str], **kwargs: Any) -> Any:
        _write_worker_from_command(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(MODULE.subprocess, "run", ok_run)
    with pytest.raises(RuntimeError, match="exhausted after worker"):
        MODULE.run_benchmark(
            threads=[1],
            repeats=1,
            warmup=0,
            git_sha="a" * 40,
            max_duration_s=1.0,
        )


def test_minimum_budget_boundary_attempts_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []

    def timeout_run(*args: Any, **kwargs: Any) -> Any:
        timeouts.append(float(kwargs["timeout"]))
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(MODULE.subprocess, "run", timeout_run)
    with pytest.raises(RuntimeError, match="budget timeout"):
        MODULE.run_benchmark(
            threads=[1],
            repeats=1,
            warmup=0,
            git_sha="a" * 40,
            max_duration_s=MODULE.MIN_WORKER_BUDGET_S,
        )
    assert len(timeouts) == 1
    assert 0.0 < timeouts[0] <= MODULE.MIN_WORKER_BUDGET_S


def test_legal_budget_arm_preserves_report_contract() -> None:
    report = MODULE.run_benchmark(
        threads=[1],
        repeats=1,
        warmup=0,
        seed=MODULE.DEFAULT_SEED,
        git_sha="a" * 40,
        max_duration_s=30.0,
    )
    MODULE._validate_report(report)
    assert report["schema"] == MODULE.SCHEMA_VERSION
    assert report["threads"] == [1]
    assert report["repeats"] == 1
    assert report["warmup"] == 0
    workloads = list(report["gemm"]) + list(report["step"])
    assert len(workloads) == len(MODULE.GEMM_SHAPES) + len(MODULE.GRID_SIZES)
    for workload in workloads:
        assert len(workload["rows"]) == 1
        row = workload["rows"][0]
        assert row["samples_ms"] == [row["median_ms"]]
        assert row["min_ms"] == row["median_ms"] == row["max_ms"]


def test_git_metadata_timeout_becomes_budget_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def ok_run(command: list[str], **kwargs: Any) -> Any:
        _write_worker_from_command(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def timeout_git_sha(timeout: float | None = None) -> str | None:
        raise subprocess.TimeoutExpired(["git", "rev-parse", "HEAD"], timeout)

    monkeypatch.setattr(MODULE.subprocess, "run", ok_run)
    monkeypatch.setattr(MODULE, "_git_sha", timeout_git_sha)
    with pytest.raises(RuntimeError, match="metadata"):
        MODULE.run_benchmark(
            threads=[1],
            repeats=1,
            warmup=0,
            git_sha=None,
            max_duration_s=1.0,
        )


def test_git_metadata_uses_remaining_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float | None] = []

    def ok_run(command: list[str], **kwargs: Any) -> Any:
        _write_worker_from_command(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def fake_git_sha(timeout: float | None = None) -> str:
        timeouts.append(timeout)
        return "a" * 40

    monkeypatch.setattr(MODULE.subprocess, "run", ok_run)
    monkeypatch.setattr(MODULE, "_git_sha", fake_git_sha)
    report = MODULE.run_benchmark(
        threads=[1],
        repeats=1,
        warmup=0,
        git_sha=None,
        max_duration_s=1.0,
    )
    assert report["git_sha"] == "a" * 40
    assert len(timeouts) == 1
    assert timeouts[0] is not None and 0.0 < timeouts[0] <= 1.0
