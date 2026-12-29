#!/usr/bin/env python3
"""Run a small, deterministic compatibility smoke suite for a torch wheel.

The suite is intentionally self-contained: it never installs or downloads a
package.  Run it with the candidate interpreter and ``PYTHONPATH`` pointing at
the TensorLBM source tree (or with TensorLBM installed in that environment).
It emits one JSON report and exits nonzero unless all four checks pass.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm.torch_wheel_smoke"
CHECK_NAMES = ("import", "linalg", "gemm", "single_step")
NUMERICAL_TOLERANCE = 1e-12
SMOKE_THREADS = 1

# Standard D2Q9 lattice, repeated here so the single-step reference does not
# depend on the production lattice tables that it is meant to check.
_D2Q9_C = (
    (0, 0),
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, -1),
    (1, 1),
    (-1, 1),
    (-1, -1),
    (1, -1),
)
_D2Q9_W = (4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
           1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0)

CheckFunction = Callable[[], dict[str, Any]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_finite(value: Any, location: str = "metrics") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{location} must be finite")
    elif isinstance(value, dict):
        for key, item in value.items():
            _ensure_finite(item, f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _ensure_finite(item, f"{location}[{index}]")


def _safe_error(exc: BaseException) -> dict[str, str]:
    """Return a one-line, path-redacted error suitable for a public artifact."""

    text = str(exc).strip().splitlines()[0] if str(exc).strip() else "no message"
    for path in (str(Path.cwd()), str(Path.home())):
        text = text.replace(path, "<redacted>")
    text = re.sub(r"/(?:home|root|tmp|workspace|work)/[^\s:'\"]+", "<redacted>", text)
    text = re.sub(r"(?<![A-Za-z0-9])/(?:[^\s:'\"]+/)+[^\s:'\"]*", "<redacted>", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 300:
        text = text[:297] + "..."
    return {"type": type(exc).__name__, "message": text or "no message"}


def _configure_thread_environment() -> None:
    # Set these before the first torch import in a fresh CLI process.  The
    # import check also calls set_num_threads for callers that already imported
    # torch before invoking run_suite().
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(SMOKE_THREADS)


def check_import() -> dict[str, Any]:
    import numpy as np
    import torch
    import tensorlbm

    torch.set_num_threads(SMOKE_THREADS)
    required = (
        "equilibrium",
        "macroscopic",
        "collide_bgk",
        "stream",
    )
    missing = [name for name in required if not callable(getattr(tensorlbm, name, None))]
    if missing:
        raise RuntimeError("missing public API symbols: " + ", ".join(missing))
    return {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "tensorlbm_version": str(getattr(tensorlbm, "__version__", "unknown")),
        "torch_num_threads": int(torch.get_num_threads()),
        "public_api_ok": True,
        "public_api_symbols": list(required),
    }


def _probe_linalg_backends() -> tuple[bool, bool]:
    import numpy as np
    import torch

    eye = np.eye(3, dtype=np.float64)
    try:
        torch.linalg.inv(torch.eye(3, dtype=torch.float64))
        torch_available = True
    except Exception:
        torch_available = False
    try:
        np.linalg.inv(eye)
        numpy_available = True
    except Exception:
        numpy_available = False
    return torch_available, numpy_available


def check_linalg() -> dict[str, Any]:
    import numpy as np
    from tensorlbm.linalg_safe import inverse_f64, rank_f64

    size = 8
    matrix = np.empty((size, size), dtype=np.float64)
    for row in range(size):
        for column in range(size):
            diagonal = float(row + 2) if row == column else 0.0
            matrix[row, column] = diagonal + 0.01 * (row + 1) * (column + 1)

    inverse = inverse_f64(matrix, tol=NUMERICAL_TOLERANCE)
    residual = float(np.max(np.abs(matrix @ inverse - np.eye(size))))
    rank = int(rank_f64(matrix))
    torch_available, numpy_available = _probe_linalg_backends()
    if rank != size:
        raise AssertionError(f"rank mismatch: got {rank}, expected {size}")
    if residual > NUMERICAL_TOLERANCE:
        raise AssertionError(
            f"inverse residual {residual:.3e} exceeds {NUMERICAL_TOLERANCE:.1e}"
        )
    return {
        "matrix_size": size,
        "rank": rank,
        "inverse_residual_max": residual,
        "torch_linalg_inv_available": torch_available,
        "numpy_linalg_inv_available": numpy_available,
        "tolerance": NUMERICAL_TOLERANCE,
    }


def _python_gemm_reference(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Independent scalar-loop reference using accurate summation."""

    rows = len(left)
    inner = len(right)
    columns = len(right[0]) if inner else 0
    if any(len(row) != inner for row in left):
        raise ValueError("incompatible matrix shapes")
    return [
        [math.fsum(float(left[row][k]) * float(right[k][column])
                   for k in range(inner)) for column in range(columns)]
        for row in range(rows)
    ]


def _deterministic_matrix(rows: int, columns: int, phase: float) -> list[list[float]]:
    return [
        [
            math.sin(0.17 * (row + 1) * (column + 1) + phase)
            + 0.01 * (row - column)
            for column in range(columns)
        ]
        for row in range(rows)
    ]


def check_gemm() -> dict[str, Any]:
    import torch

    left = _deterministic_matrix(16, 19, 0.3)
    right = _deterministic_matrix(19, 13, 1.1)
    reference = _python_gemm_reference(left, right)
    got = torch.mm(
        torch.tensor(left, dtype=torch.float64),
        torch.tensor(right, dtype=torch.float64),
    )
    if not bool(torch.isfinite(got).all().item()):
        raise AssertionError("GEMM produced non-finite values")
    values = got.tolist()
    absolute_error = max(
        abs(values[row][column] - reference[row][column])
        for row in range(len(reference))
        for column in range(len(reference[row]))
    )
    scale = max(abs(value) for row in reference for value in row)
    relative_error = absolute_error / max(scale, 1e-300)
    if relative_error > NUMERICAL_TOLERANCE:
        raise AssertionError(
            f"GEMM relative error {relative_error:.3e} exceeds "
            f"{NUMERICAL_TOLERANCE:.1e}"
        )
    return {
        "shape": [16, 19, 13],
        "dtype": "float64",
        "absolute_max_error": float(absolute_error),
        "relative_max_error": float(relative_error),
        "tolerance": NUMERICAL_TOLERANCE,
        "finite": True,
    }


def _equilibrium_numpy(rho: Any, ux: Any, uy: Any) -> Any:
    import numpy as np

    result = np.empty((9,) + rho.shape, dtype=np.float64)
    speed_squared = ux * ux + uy * uy
    for direction, (cx, cy) in enumerate(_D2Q9_C):
        cu = cx * ux + cy * uy
        result[direction] = (
            _D2Q9_W[direction]
            * rho
            * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * speed_squared)
        )
    return result


def _d2q9_reference_step(populations: Any, tau: float) -> Any:
    """Independent NumPy BGK collision plus periodic streaming."""

    import numpy as np

    rho = populations.sum(axis=0)
    ux = sum(_D2Q9_C[q][0] * populations[q] for q in range(9)) / rho
    uy = sum(_D2Q9_C[q][1] * populations[q] for q in range(9)) / rho
    equilibrium = _equilibrium_numpy(rho, ux, uy)
    post_collision = populations - (populations - equilibrium) / tau
    streamed = np.empty_like(post_collision)
    for direction, (cx, cy) in enumerate(_D2Q9_C):
        streamed[direction] = np.roll(
            post_collision[direction], shift=(cy, cx), axis=(0, 1)
        )
    return streamed


def check_single_step() -> dict[str, Any]:
    import numpy as np
    import torch
    import tensorlbm

    ny = nx = 16
    y, x = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    rho = 1.0 + 0.01 * np.sin(0.31 * x + 0.17 * y) + 0.005 * np.cos(0.23 * y)
    ux = 0.03 * np.sin(0.27 * x - 0.11 * y)
    uy = 0.02 * np.cos(0.19 * y + 0.13 * x)
    initial = _equilibrium_numpy(rho, ux, uy)

    populations = torch.tensor(initial, dtype=torch.float64)
    tau = 0.8
    got = tensorlbm.stream(tensorlbm.collide_bgk(populations, tau)).numpy()
    reference = _d2q9_reference_step(initial, tau)
    if not bool(np.isfinite(got).all()):
        raise AssertionError("single step produced non-finite values")

    mass_before = float(initial.sum())
    mass_after = float(got.sum())
    mass_relative_drift = abs(mass_after - mass_before) / abs(mass_before)
    reference_error = float(np.max(np.abs(got - reference)))
    if mass_relative_drift > NUMERICAL_TOLERANCE:
        raise AssertionError(
            f"mass drift {mass_relative_drift:.3e} exceeds "
            f"{NUMERICAL_TOLERANCE:.1e}"
        )
    if reference_error > NUMERICAL_TOLERANCE:
        raise AssertionError(
            f"single-step reference error {reference_error:.3e} exceeds "
            f"{NUMERICAL_TOLERANCE:.1e}"
        )
    return {
        "grid": [ny, nx],
        "tau": tau,
        "mass_before": mass_before,
        "mass_after": mass_after,
        "mass_relative_drift": mass_relative_drift,
        "reference_max_abs_error": reference_error,
        "min_population": float(got.min()),
        "finite": True,
        "tolerance": NUMERICAL_TOLERANCE,
    }


DEFAULT_CHECKS: tuple[tuple[str, CheckFunction], ...] = (
    ("import", check_import),
    ("linalg", check_linalg),
    ("gemm", check_gemm),
    ("single_step", check_single_step),
)


def run_check(name: str, function: CheckFunction) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        metrics = function()
        if not isinstance(metrics, dict):
            raise TypeError("check must return a metrics dictionary")
        _ensure_finite(metrics)
        return {
            "name": name,
            "status": "PASS",
            "duration_s": time.perf_counter() - started,
            "metrics": metrics,
        }
    except Exception as exc:
        return {
            "name": name,
            "status": "FAIL",
            "duration_s": time.perf_counter() - started,
            "error": _safe_error(exc),
        }


def summarize(checks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(row["status"] == "PASS" for row in checks)
    failed = sum(row["status"] == "FAIL" for row in checks)
    skipped = sum(row["status"] == "SKIP" for row in checks)
    return {
        "total": len(checks),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "overall": "PASS" if checks and passed == len(checks) else "FAIL",
    }


def run_suite(
    checks: Sequence[tuple[str, CheckFunction]] | None = None,
) -> dict[str, Any]:
    _configure_thread_environment()
    selected = tuple(DEFAULT_CHECKS if checks is None else checks)
    started_at = _utc_now()
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    import_failed = False
    for name, function in selected:
        if import_failed:
            results.append(
                {
                    "name": name,
                    "status": "SKIP",
                    "duration_s": 0.0,
                    "reason": "import check failed",
                }
            )
            continue
        result = run_check(name, function)
        results.append(result)
        if name == "import" and result["status"] == "FAIL":
            import_failed = True

    environment: dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": None,
        "numpy_version": None,
        "tensorlbm_version": None,
        "torch_num_threads": None,
    }
    if results and results[0]["name"] == "import" and results[0]["status"] == "PASS":
        for key in environment:
            if key in results[0]["metrics"]:
                environment[key] = results[0]["metrics"][key]

    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "duration_s": time.perf_counter() - started,
        "environment": environment,
        "checks": results,
        "summary": summarize(results),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_pass_metrics(name: str, metrics: dict[str, Any]) -> None:
    if name == "import":
        _require(metrics.get("public_api_ok") is True, "import.public_api_ok")
        _require(
            metrics.get("public_api_symbols") == list(("equilibrium", "macroscopic", "collide_bgk", "stream")),
            "import.public_api_symbols",
        )
    elif name == "linalg":
        _require(metrics.get("rank") == metrics.get("matrix_size"), "linalg.rank")
        _require(
            float(metrics.get("inverse_residual_max", math.inf)) <= NUMERICAL_TOLERANCE,
            "linalg.inverse_residual_max",
        )
    elif name == "gemm":
        _require(metrics.get("finite") is True, "gemm.finite")
        _require(
            float(metrics.get("relative_max_error", math.inf)) <= NUMERICAL_TOLERANCE,
            "gemm.relative_max_error",
        )
    elif name == "single_step":
        _require(metrics.get("finite") is True, "single_step.finite")
        _require(
            float(metrics.get("mass_relative_drift", math.inf)) <= NUMERICAL_TOLERANCE,
            "single_step.mass_relative_drift",
        )
        _require(
            float(metrics.get("reference_max_abs_error", math.inf)) <= NUMERICAL_TOLERANCE,
            "single_step.reference_max_abs_error",
        )


def validate_report(report: dict[str, Any]) -> None:
    """Validate the report contract and all numerical PASS gates."""

    _require(isinstance(report, dict), "report must be an object")
    required_top = {
        "schema_version", "suite", "started_at", "finished_at", "duration_s",
        "environment", "checks", "summary",
    }
    _require(set(report) == required_top, "top-level fields")
    _require(report["schema_version"] == SCHEMA_VERSION, "schema_version")
    _require(report["suite"] == SUITE_NAME, "suite")
    _require(isinstance(report["started_at"], str) and report["started_at"], "started_at")
    _require(isinstance(report["finished_at"], str) and report["finished_at"], "finished_at")
    _require(
        isinstance(report["duration_s"], (int, float))
        and math.isfinite(report["duration_s"])
        and report["duration_s"] >= 0.0,
        "duration_s",
    )
    _require(isinstance(report["environment"], dict), "environment")
    environment_keys = {
        "python_version", "torch_version", "numpy_version",
        "tensorlbm_version", "torch_num_threads",
    }
    _require(set(report["environment"]) == environment_keys, "environment fields")
    for key in ("python_version", "torch_version", "numpy_version", "tensorlbm_version"):
        value = report["environment"][key]
        _require(value is None or isinstance(value, str), f"environment.{key}")
    threads = report["environment"]["torch_num_threads"]
    _require(threads is None or (isinstance(threads, int) and threads >= 1), "environment.torch_num_threads")
    _ensure_finite(report["environment"], "environment")

    checks = report["checks"]
    _require(isinstance(checks, list) and len(checks) == len(CHECK_NAMES), "checks length")
    import_failed = False
    for expected_name, row in zip(CHECK_NAMES, checks, strict=True):
        _require(isinstance(row, dict), f"{expected_name} row")
        _require(row.get("name") == expected_name, f"{expected_name} name")
        _require(row.get("status") in {"PASS", "FAIL", "SKIP"}, f"{expected_name} status")
        if expected_name == "import":
            _require(row["status"] in {"PASS", "FAIL"}, "import status")
            import_failed = row["status"] == "FAIL"
        elif import_failed:
            _require(row["status"] == "SKIP", f"{expected_name} must skip after import failure")
        else:
            _require(row["status"] != "SKIP", f"{expected_name} cannot skip after successful import")
        _require(
            isinstance(row.get("duration_s"), (int, float))
            and math.isfinite(row["duration_s"])
            and row["duration_s"] >= 0.0,
            f"{expected_name}.duration_s",
        )
        if row["status"] == "PASS":
            _require(set(row) == {"name", "status", "duration_s", "metrics"}, f"{expected_name} PASS fields")
            _require(isinstance(row["metrics"], dict), f"{expected_name}.metrics")
            _ensure_finite(row["metrics"], f"{expected_name}.metrics")
            _validate_pass_metrics(expected_name, row["metrics"])
        elif row["status"] == "FAIL":
            _require(set(row) == {"name", "status", "duration_s", "error"}, f"{expected_name} FAIL fields")
            _require(isinstance(row["error"], dict), f"{expected_name}.error")
            _require(set(row["error"]) == {"type", "message"}, f"{expected_name}.error fields")
        else:
            _require(set(row) == {"name", "status", "duration_s", "reason"}, f"{expected_name} SKIP fields")
            _require(isinstance(row["reason"], str) and row["reason"], f"{expected_name}.reason")

    expected_summary = summarize(checks)
    _require(report["summary"] == expected_summary, "summary")


def main(argv: Sequence[str] | None = None) -> int:
    global SMOKE_THREADS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="also write the JSON report to this path",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=SMOKE_THREADS,
        help="positive thread count recorded by the import check (default: 1)",
    )
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    SMOKE_THREADS = args.threads

    report = run_suite()
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(args.output)
    sys.stdout.write(payload)
    return 0 if report["summary"]["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
