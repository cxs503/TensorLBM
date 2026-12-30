#!/usr/bin/env python3
"""Thread-scaling micro benchmark for the D3Q19 collision GEMM and step.

Measures the per-thread median wall time of (a) small GEMMs in the D3Q19
collision shape (19 x 19 x N) and (b) one D3Q19 BGK collision + periodic
streaming step on small/medium grids, at a fixed list of thread counts.
Reports the per-thread median, a "recommended" thread count (the count with
the lowest median for each workload) and the full-core penalty ratio
(full-core median / best-median), which quantifies thread-contention
oversubscription.

Each thread count is measured in its own subprocess (``--worker`` mode): the
worker sets ``torch.set_num_threads`` exactly once at startup and never
changes it again, because changing the thread count downward inside one
process can leave the torch thread pool in a state where the next large
operation stalls.  The parent (default mode) spawns one worker per thread
count, collects the JSON results and computes the recommendation.

Generic and site-free: the machine is described only by its instruction-set
family (arm64 / x86-64 / other); no node name, account, queue or path is
recorded.  The thread list is capped at the number of cores the current
process is allowed to use (``os.sched_getaffinity``), so the same script is
safe on small and large machines.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

SCHEMA_VERSION = "tensorlbm.siteadapt.t12.thread_scale.v1"
DEFAULT_SEED = 20261229
DEFAULT_THREADS = [1, 2, 4, 8, 16, 24, 32, 64, 128]
GEMM_SHAPES = ((19, 19, 4096), (19, 19, 65536))
GRID_SIZES = (8, 32)  # 8^3 = 512 cells, 32^3 = 32768 cells
DEFAULT_REPEATS = 7
DEFAULT_WARMUP = 3
WORKER_TIMEOUT_S = 120.0
MIN_WORKER_BUDGET_S = 0.25
TAU = 0.8  # BGK relaxation time for the collision step
_MIN_SEED = -(1 << 63)
_MAX_SEED = (1 << 64) - 1

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_max_duration(value: object) -> None:
    if value is None:
        return
    if not _is_finite_number(value) or value < 0:
        raise ValueError("max_duration_s must be None or a finite non-negative number")


def _validate_git_sha(value: object) -> None:
    if value is None:
        return
    if (
        not isinstance(value, str)
        or len(value) != 40
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("git_sha must be null or a 40-character lowercase hexadecimal SHA")


def _validate_seed(value: object) -> None:
    if not _is_int(value) or not _MIN_SEED <= value <= _MAX_SEED:
        raise ValueError(f"seed must be an integer in [{_MIN_SEED}, {_MAX_SEED}]")


def _git_sha(timeout: float | None = None) -> str | None:
    kwargs = {} if timeout is None else {"timeout": timeout}
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        **kwargs,
    )
    value = proc.stdout.strip()
    if proc.returncode == 0 and len(value) == 40 and all(c in "0123456789abcdef" for c in value):
        return value
    return None


def _machine_class() -> str:
    machine = platform.machine().lower()
    if machine in {"aarch64", "arm64"}:
        return "arm64"
    if machine in {"x86_64", "amd64"}:
        return "x86-64"
    return "other"


def _allowed_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (OSError, AttributeError):
        return os.cpu_count() or 1


def _thread_list(requested: list[int]) -> list[int] | None:
    """Requested thread counts, capped at the allowed core count."""
    cap = _allowed_cores()
    return [t for t in requested if 1 <= t <= cap]


def _validate_run_config(
    *,
    threads: object,
    repeats: object,
    warmup: object,
    seed: object,
    git_sha: object,
    max_duration_s: object,
) -> list[int]:
    """Validate the complete parent configuration before any worker starts."""
    _validate_max_duration(max_duration_s)
    if not isinstance(threads, list):
        raise ValueError("threads must be a list of positive integers")
    if not threads:
        raise ValueError("threads must not be empty")
    if any(not _is_int(value) or value < 1 for value in threads):
        raise ValueError("threads must be a list of positive integers")
    if len(set(threads)) != len(threads):
        raise ValueError("threads must not contain duplicate counts")
    if not _is_int(repeats) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not _is_int(warmup) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    _validate_seed(seed)
    _validate_git_sha(git_sha)
    resolved = _thread_list(threads)
    if not resolved:
        raise ValueError("no usable thread counts remain after the affinity cap")
    return resolved


def _median_ms(samples: list[float]) -> float:
    return float(statistics.median(samples))


def _measure(fn: Callable[[], None], repeats: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    return samples


def _gemm_fn(a: torch.Tensor, x: torch.Tensor) -> Callable[[], torch.Tensor]:
    def run() -> torch.Tensor:
        return torch.mm(a, x)

    return run


def _step_fn(f: torch.Tensor) -> Callable[[], torch.Tensor]:
    from tensorlbm import solver3d

    def run() -> torch.Tensor:
        g = solver3d.collide_bgk3d(f, TAU)
        return solver3d.stream3d(g)

    return run


def _reference_collision(f: torch.Tensor) -> torch.Tensor:
    """Independent BGK reference used only outside the timed region."""
    from tensorlbm import solver3d

    rho, ux, uy, uz = solver3d.macroscopic3d(f)
    feq = solver3d.equilibrium3d(rho, ux, uy, uz)
    return f - (f - feq) / TAU


def _reference_step(f: torch.Tensor) -> torch.Tensor:
    """Independent collision plus roll-stream reference for witness values."""
    from tensorlbm import solver3d

    return solver3d.stream3d_roll(_reference_collision(f))


def _assert_scalar_witness(
    got: object, expected: torch.Tensor, index: int, label: str
) -> None:
    """Require every timed call to return the precomputed witness value."""
    if not isinstance(got, torch.Tensor):
        raise AssertionError(f"{label} witness: kernel returned no tensor")
    if got.numel() <= index:
        raise AssertionError(f"{label} witness: kernel returned an undersized tensor")
    actual = got.reshape(-1)[index]
    if not bool(torch.isfinite(actual)):
        raise AssertionError(f"{label} witness: kernel returned a non-finite value")
    if not bool(torch.isclose(actual, expected, rtol=1e-12, atol=1e-15)):
        raise AssertionError(
            f"{label} witness mismatch: expected {float(expected)!r}, "
            f"got {float(actual)!r}"
        )


def _measure_witnessed(
    fn: Callable[[], torch.Tensor],
    repeats: int,
    warmup: int,
    *,
    witness_index: int,
    expected: list[torch.Tensor],
    activate: Callable[[int], None],
    restore: Callable[[], None],
) -> list[float]:
    """Time calls only after arming a distinct input/output witness per call.

    Input activation and witness checks stay outside the timed region.  A
    route that stops writing, returns a wrong value, or replays an earlier
    cached result therefore cannot contribute a timing sample.
    """
    if len(expected) != warmup + repeats:
        raise ValueError("witness references must cover every warmup and timed call")
    call_index = 0
    samples: list[float] = []
    try:
        for _ in range(warmup):
            activate(call_index)
            call_index += 1
            got = fn()
            _assert_scalar_witness(got, expected[call_index - 1], witness_index, "warmup")
        for _ in range(repeats):
            activate(call_index)
            call_index += 1
            start = time.perf_counter()
            got = fn()
            samples.append((time.perf_counter() - start) * 1e3)
            _assert_scalar_witness(got, expected[call_index - 1], witness_index, "timed")
    finally:
        restore()
    return samples


def _run_gemm_shape(
    shape: tuple[int, int, int],
    threads: int,
    repeats: int,
    warmup: int,
    seed: int,
) -> dict[str, object]:
    m, k, n = shape
    torch.manual_seed(seed + 1000 * m + 31 * k + n)
    a = torch.randn(m, k, dtype=torch.float64)
    x = torch.randn(k, n, dtype=torch.float64)
    row = int(a.abs().amax(dim=1).argmin())
    column = int(x.abs().amax(dim=0).argmax())
    reduction = int(x[:, column].abs().argmax())
    original = float(a[row, reduction].item())
    baseline = torch.dot(a[row], x[:, column])
    deltas = [float(index + 1) for index in range(warmup + repeats)]
    expected = [baseline + delta * x[reduction, column] for delta in deltas]

    def activate(call_index: int) -> None:
        a[row, reduction] = original + deltas[call_index]

    def restore() -> None:
        a[row, reduction] = original

    samples = _measure_witnessed(
        _gemm_fn(a, x),
        repeats,
        warmup,
        witness_index=row * n + column,
        expected=expected,
        activate=activate,
        restore=restore,
    )
    return {
        "shape": list(shape),
        "threads": threads,
        "median_ms": _median_ms(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
        "witness": {
            "kind": "scalar_output",
            "input_index": [row, reduction],
            "output_index": [row, column],
            "calls": warmup + repeats,
            "rtol": 1e-12,
            "atol": 1e-15,
        },
    }


def _run_step_grid(
    grid: int,
    threads: int,
    repeats: int,
    warmup: int,
    seed: int,
) -> dict[str, object]:
    torch.manual_seed(seed + 1000 * grid)
    f = torch.randn(19, grid, grid, grid, dtype=torch.float64) * 0.01 + 0.1
    run = _step_fn(f)
    baseline = _reference_step(f)
    collision_only = _reference_collision(f)
    stream_sensitive = (baseline - collision_only).abs().reshape(-1) > 1e-12
    input_index = int(f.abs().argmax())
    original = float(f.reshape(-1)[input_index].item())
    delta = 1.0
    witness_index = -1
    separation = 0.0
    try:
        for _ in range(8):
            f.reshape(-1)[input_index] = original + delta
            perturbed = _reference_step(f)
            difference = (perturbed - baseline).abs().reshape(-1)
            if bool(stream_sensitive.any()):
                difference = torch.where(stream_sensitive, difference, torch.zeros_like(difference))
            witness_index = int(difference.argmax())
            separation = float(difference[witness_index].item())
            if separation > 1e-12:
                break
            delta *= 2.0
        else:  # pragma: no cover - deterministic random workloads never take this path
            raise AssertionError("step input witness is not distinguishable")

        deltas = [float(index + 1) for index in range(warmup + repeats)]
        expected: list[torch.Tensor] = []
        for call_delta in deltas:
            f.reshape(-1)[input_index] = original + call_delta
            expected.append(_reference_step(f).reshape(-1)[witness_index].detach().clone())
    finally:
        f.reshape(-1)[input_index] = original

    def activate(call_index: int) -> None:
        f.reshape(-1)[input_index] = original + deltas[call_index]

    def restore() -> None:
        f.reshape(-1)[input_index] = original

    samples = _measure_witnessed(
        run,
        repeats,
        warmup,
        witness_index=witness_index,
        expected=expected,
        activate=activate,
        restore=restore,
    )
    return {
        "grid": grid,
        "cells": grid**3,
        "threads": threads,
        "median_ms": _median_ms(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
        "witness": {
            "kind": "scalar_output",
            "input_index": input_index,
            "output_index": witness_index,
            "separation": separation,
            "calls": warmup + repeats,
            "rtol": 1e-12,
            "atol": 1e-15,
        },
    }


def _recommend(rows: list[dict[str, object]]) -> dict[str, object]:
    """Pick the thread count with the lowest median and compute the penalty ratio.

    ``full_core_penalty_ratio`` = median at the largest tested thread count /
    median at the recommended count (>= 1; a value near 1 means the workload
    does not suffer from thread oversubscription).
    """
    best = min(rows, key=lambda row: float(row["median_ms"]))
    full = max(rows, key=lambda row: int(row["threads"]))
    best_median = float(best["median_ms"])
    full_median = float(full["median_ms"])
    return {
        "recommended_threads": int(best["threads"]),
        "best_median_ms": best_median,
        "full_core_threads": int(full["threads"]),
        "full_core_median_ms": full_median,
        "full_core_penalty_ratio": full_median / best_median if best_median > 0 else float("nan"),
    }


def _validate_report(report: dict[str, object]) -> None:
    """Raise ``ValueError`` on structural, identity, or numerical inconsistency."""
    if report.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"unexpected schema: {report.get('schema')!r}")
    threads = report.get("threads")
    if not isinstance(threads, list) or not all(_is_int(value) and value >= 1 for value in threads):
        raise ValueError("threads must be a list of positive integers")
    if not threads:
        raise ValueError("threads must not be empty")
    if len(set(threads)) != len(threads):
        raise ValueError("threads must not contain duplicate counts")
    if not _is_int(report.get("repeats")) or report["repeats"] < 1:
        raise ValueError("repeats must be a positive integer")
    if not _is_int(report.get("warmup")) or report["warmup"] < 0:
        raise ValueError("warmup must be a non-negative integer")

    for section in ("gemm", "step"):
        workloads = report.get(section)
        if not isinstance(workloads, list) or not workloads:
            raise ValueError(f"{section} must be a non-empty list")
        for workload in workloads:
            if not isinstance(workload, dict):
                raise ValueError(f"{section} workloads must be dictionaries")
            rows = workload.get("rows")
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"{section} workload rows must be a non-empty list")
            if len(rows) != len(threads):
                raise ValueError(
                    f"{section} workload has {len(rows)} rows but {len(threads)} threads"
                )
            if section == "gemm":
                workload_shape = workload.get("shape")
                if workload_shape is not None and (
                    not isinstance(workload_shape, list)
                    or len(workload_shape) != 3
                    or any(not _is_int(size) or size < 1 for size in workload_shape)
                ):
                    raise ValueError("gemm workload shape must contain three positive integers")
            else:
                workload_grid = workload.get("grid")
                workload_cells = workload.get("cells")
                if workload_grid is not None and (
                    not _is_int(workload_grid) or workload_grid < 1
                ):
                    raise ValueError("step workload grid must be a positive integer")
                if workload_cells is not None and (
                    not _is_int(workload_cells) or workload_cells < 1
                ):
                    raise ValueError("step workload cells must be a positive integer")
                if (
                    workload_grid is not None
                    and workload_cells is not None
                    and workload_cells != workload_grid**3
                ):
                    raise ValueError("step workload cells must equal grid cubed")

            seen_threads: set[int] = set()
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError(f"{section} workload rows must be dictionaries")
                row_threads = row.get("threads")
                if not _is_int(row_threads) or row_threads < 1:
                    raise ValueError("row threads must be a positive integer")
                if row_threads not in threads:
                    raise ValueError("row threads must be one of report.threads")
                if row_threads in seen_threads:
                    raise ValueError("row threads must be unique within each workload")
                seen_threads.add(row_threads)

                median = row.get("median_ms")
                minimum = row.get("min_ms")
                maximum = row.get("max_ms")
                timing_fields = (
                    ("median_ms", median),
                    ("min_ms", minimum),
                    ("max_ms", maximum),
                )
                for name, value in timing_fields:
                    if not _is_finite_number(value) or value < 0:
                        raise ValueError(f"row {name} must be a non-negative finite number")
                if minimum > median or median > maximum:
                    raise ValueError("row min/median/max ordering is inconsistent")

                samples = row.get("samples_ms")
                if samples is not None:
                    if not isinstance(samples, list) or len(samples) != report["repeats"]:
                        raise ValueError("row samples_ms must contain exactly repeats values")
                    if any(
                        not _is_finite_number(value) or value < 0 for value in samples
                    ):
                        raise ValueError("row samples_ms must contain non-negative finite numbers")
                    if median != float(statistics.median(samples)):
                        raise ValueError("row median_ms is inconsistent with samples_ms")
                    if minimum != min(samples) or maximum != max(samples):
                        raise ValueError("row min/max_ms is inconsistent with samples_ms")

                if section == "gemm":
                    row_shape = row.get("shape")
                    if row_shape is not None:
                        if (
                            not isinstance(row_shape, list)
                            or len(row_shape) != 3
                            or any(not _is_int(size) or size < 1 for size in row_shape)
                        ):
                            raise ValueError("gemm row shape must contain three positive integers")
                        if workload_shape is not None and row_shape != workload_shape:
                            raise ValueError("gemm row shape does not match its workload")
                else:
                    row_grid = row.get("grid")
                    row_cells = row.get("cells")
                    if row_grid is not None and (
                        not _is_int(row_grid) or row_grid < 1
                    ):
                        raise ValueError("step row grid must be a positive integer")
                    if row_cells is not None and (
                        not _is_int(row_cells) or row_cells < 1
                    ):
                        raise ValueError("step row cells must be a positive integer")
                    if row_grid is not None and row_cells is not None and row_cells != row_grid**3:
                        raise ValueError("step row cells must equal grid cubed")
                    if (
                        workload_grid is not None
                        and row_grid is not None
                        and row_grid != workload_grid
                    ):
                        raise ValueError("step row grid does not match its workload")
                    if (
                        workload_cells is not None
                        and row_cells is not None
                        and row_cells != workload_cells
                    ):
                        raise ValueError("step row cells does not match its workload")

            recommended = workload.get("recommended")
            if not isinstance(recommended, dict):
                raise ValueError("workload recommended must be a dict")
            recommended_threads = recommended.get("recommended_threads")
            if not _is_int(recommended_threads) or recommended_threads < 1:
                raise ValueError("recommended_threads must be a positive integer")
            if recommended_threads not in threads:
                raise ValueError("recommended_threads must be one of the tested thread counts")
            penalty = recommended.get("full_core_penalty_ratio")
            if not _is_finite_number(penalty) or penalty < 1.0:
                raise ValueError("full_core_penalty_ratio must be a finite number >= 1")

            best = min(rows, key=lambda row: float(row["median_ms"]))
            full = max(rows, key=lambda row: int(row["threads"]))
            if recommended_threads != best["threads"]:
                raise ValueError("recommended_threads is not the lowest-median row")
            if recommended.get("best_median_ms") != best["median_ms"]:
                raise ValueError("recommended best_median_ms is inconsistent with rows")
            if recommended.get("full_core_threads") != full["threads"]:
                raise ValueError("recommended full_core_threads is inconsistent with rows")
            if recommended.get("full_core_median_ms") != full["median_ms"]:
                raise ValueError("recommended full_core_median_ms is inconsistent with rows")
            if best["median_ms"] <= 0:
                raise ValueError("recommended best median must be positive")
            expected_penalty = float(full["median_ms"]) / float(best["median_ms"])
            if penalty != expected_penalty:
                raise ValueError("recommended full_core_penalty_ratio is inconsistent with rows")

    if "git_sha" in report:
        _validate_git_sha(report["git_sha"])
    if "seed" in report:
        _validate_seed(report["seed"])
    if "duration_s" in report and (
        not _is_finite_number(report["duration_s"]) or report["duration_s"] < 0
    ):
        raise ValueError("duration_s must be a non-negative finite number")
    if "machine_class" in report and report["machine_class"] not in {"arm64", "x86-64", "other"}:
        raise ValueError("machine_class must be arm64, x86-64, or other")


def _worker_main(threads: int, repeats: int, warmup: int, seed: int, out_path: Path) -> int:
    """Run in a subprocess: set the thread count once, measure, write JSON."""
    sys.path.insert(0, str(SRC))
    torch.set_num_threads(threads)
    gemm: list[dict[str, object]] = []
    for shape in GEMM_SHAPES:
        rows = [_run_gemm_shape(shape, threads, repeats, warmup, seed)]
        gemm.append({"shape": list(shape), "rows": rows})
    step: list[dict[str, object]] = []
    for grid in GRID_SIZES:
        rows = [_run_step_grid(grid, threads, repeats, warmup, seed)]
        step.append({"grid": grid, "cells": grid**3, "rows": rows})
    result: dict[str, object] = {
        "schema": SCHEMA_VERSION,
        "machine_class": _machine_class(),
        "threads": threads,
        "repeats": repeats,
        "warmup": warmup,
        "seed": seed,
        "gemm": gemm,
        "step": step,
    }
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def run_benchmark(
    *,
    threads: list[int] | None = None,
    repeats: int = DEFAULT_REPEATS,
    warmup: int = DEFAULT_WARMUP,
    seed: int = DEFAULT_SEED,
    git_sha: str | None = None,
    max_duration_s: float | None = None,
) -> dict[str, object]:
    """Run the thread-scaling micro benchmark and return the report dict.

    Spawns one worker subprocess per thread count (each worker sets the thread
    count once).  ``max_duration_s`` (optional) is a monotonic wall-clock
    deadline: budgets below the worker startup reserve fail before spawning,
    and each worker plus git metadata is bounded by the remaining budget.
    """
    thread_list = _validate_run_config(
        threads=list(DEFAULT_THREADS) if threads is None else threads,
        repeats=repeats,
        warmup=warmup,
        seed=seed,
        git_sha=git_sha,
        max_duration_s=max_duration_s,
    )
    start = time.perf_counter()
    deadline = None if max_duration_s is None else time.monotonic() + max_duration_s
    if max_duration_s is not None and max_duration_s < MIN_WORKER_BUDGET_S:
        raise RuntimeError(
            f"benchmark wall-clock budget {max_duration_s:.3f}s is below "
            f"minimum worker budget {MIN_WORKER_BUDGET_S:.3f}s"
        )

    gemm: list[dict[str, object]] = []
    step: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="t12_") as tmp:
        tmp_dir = Path(tmp)
        for t in thread_list:
            if deadline is None:
                worker_timeout = WORKER_TIMEOUT_S
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        f"benchmark wall-clock budget exhausted before worker threads={t} "
                        f"(budget={max_duration_s:.3f}s)"
                    )
                worker_timeout = min(WORKER_TIMEOUT_S, remaining)
            out_path = tmp_dir / f"t{t}.json"
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(t),
                        "--repeats",
                        str(repeats),
                        "--warmup",
                        str(warmup),
                        "--seed",
                        str(seed),
                        "--out",
                        str(out_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=worker_timeout,
                )
            except subprocess.TimeoutExpired as exc:
                if deadline is None:
                    raise
                elapsed = time.perf_counter() - start
                raise RuntimeError(
                    f"benchmark wall-clock budget timeout after {elapsed:.3f}s "
                    f"(budget={max_duration_s:.3f}s, threads={t}, "
                    f"worker_timeout={worker_timeout:.3f}s)"
                ) from exc
            if deadline is not None and time.monotonic() > deadline:
                elapsed = time.perf_counter() - start
                raise RuntimeError(
                    f"benchmark wall-clock budget exhausted after worker threads={t} "
                    f"({elapsed:.3f}s > {max_duration_s:.3f}s)"
                )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"worker for threads={t} failed (rc={proc.returncode}): "
                    f"{proc.stderr.strip()[-400:]}"
                )
            with open(out_path, encoding="utf-8") as f:
                worker = json.load(f)
            for w in worker["gemm"]:
                w["rows"][0]["threads"] = t
                gemm.append({"shape": w["shape"], "rows": w["rows"]})
            for w in worker["step"]:
                w["rows"][0]["threads"] = t
                step.append({"grid": w["grid"], "cells": w["cells"], "rows": w["rows"]})

    # Rebuild per-workload rows (each worker wrote one row per workload).
    gemm_by_shape: dict[str, list[dict[str, object]]] = {}
    for w in gemm:
        key = json.dumps(w["shape"])
        gemm_by_shape.setdefault(key, []).extend(w["rows"])
    step_by_grid: dict[int, list[dict[str, object]]] = {}
    for w in step:
        step_by_grid.setdefault(int(w["grid"]), []).extend(w["rows"])

    gemm_out: list[dict[str, object]] = []
    for shape in GEMM_SHAPES:
        key = json.dumps(list(shape))
        rows = sorted(gemm_by_shape[key], key=lambda r: int(r["threads"]))
        gemm_out.append({"shape": list(shape), "rows": rows, "recommended": _recommend(rows)})
    step_out: list[dict[str, object]] = []
    for grid in GRID_SIZES:
        rows = sorted(step_by_grid[grid], key=lambda r: int(r["threads"]))
        step_out.append(
            {"grid": grid, "cells": grid**3, "rows": rows, "recommended": _recommend(rows)}
        )

    if deadline is None:
        resolved_git_sha = git_sha if git_sha is not None else _git_sha()
    else:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"benchmark wall-clock budget exhausted before git metadata "
                f"(budget={max_duration_s:.3f}s)"
            )
        try:
            resolved_git_sha = (
                git_sha if git_sha is not None else _git_sha(timeout=remaining)
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"benchmark wall-clock budget timeout while resolving git metadata "
                f"(budget={max_duration_s:.3f}s)"
            ) from exc

    duration_s = time.perf_counter() - start
    if deadline is not None and time.monotonic() > deadline:
        raise RuntimeError(
            f"benchmark wall-clock budget exhausted after {duration_s:.3f}s "
            f"(budget={max_duration_s:.3f}s)"
        )

    report: dict[str, object] = {
        "schema": SCHEMA_VERSION,
        "machine_class": _machine_class(),
        "git_sha": resolved_git_sha,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "threads": thread_list,
        "repeats": repeats,
        "warmup": warmup,
        "seed": seed,
        "gemm": gemm_out,
        "step": step_out,
        "duration_s": duration_s,
    }
    _validate_report(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=None,
        help="thread counts to test (default: 1..128 capped at allowed cores)",
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=None, help="output JSON path")
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=None,
        help="abort if the run exceeds this many seconds",
    )
    parser.add_argument(
        "--worker",
        type=int,
        default=None,
        help="internal: run as a worker for this single thread count",
    )
    args = parser.parse_args()
    if args.worker is not None:
        if args.out is None:
            raise SystemExit("--worker requires --out")
        return _worker_main(args.worker, args.repeats, args.warmup, args.seed, args.out)
    report = run_benchmark(
        threads=args.threads,
        repeats=args.repeats,
        warmup=args.warmup,
        seed=args.seed,
        max_duration_s=args.max_duration_s,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
