#!/usr/bin/env python3
"""Fault-inject missing LAPACK entry points and smoke core TensorLBM paths.

The parent process runs fresh control and no-LAPACK workers.  The no-LAPACK
worker patches the public torch and NumPy LAPACK entry points before importing
TensorLBM, proves every patch is active, and then exercises verified small-matrix
linear algebra, D3Q19 MRT construction, FP64 GEMM, and one D2Q9 BGK step.

This is a fault-injection compatibility check, not a substitute for installing
and testing a real wheel built without LAPACK.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm.no_lapack_fault_injection_smoke"
WORKER_SUITE_NAME = "tensorlbm.no_lapack_fault_injection_smoke.worker"
CHECK_NAMES = ("import", "linalg", "d3q19_mrt", "gemm", "d2q9_step")
NUMERICAL_TOLERANCE = 1e-12
COMPARISON_TOLERANCE = 1e-12
WORKER_TIMEOUT_S = 60
ROOT = Path(__file__).resolve().parents[1]

LAPACK_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("torch", "inverse", "torch.inverse"),
    ("torch.linalg", "inv", "torch.linalg.inv"),
    ("torch.linalg", "matrix_rank", "torch.linalg.matrix_rank"),
    ("torch.linalg", "svd", "torch.linalg.svd"),
    ("torch.linalg", "svdvals", "torch.linalg.svdvals"),
    ("torch.linalg", "solve", "torch.linalg.solve"),
    ("torch.linalg", "lstsq", "torch.linalg.lstsq"),
    ("torch.linalg", "pinv", "torch.linalg.pinv"),
    ("torch.linalg", "cholesky", "torch.linalg.cholesky"),
    ("torch.linalg", "qr", "torch.linalg.qr"),
    ("torch.linalg", "det", "torch.linalg.det"),
    ("torch.linalg", "slogdet", "torch.linalg.slogdet"),
    ("torch.linalg", "eig", "torch.linalg.eig"),
    ("torch.linalg", "eigh", "torch.linalg.eigh"),
    ("torch.linalg", "eigvals", "torch.linalg.eigvals"),
    ("torch.linalg", "eigvalsh", "torch.linalg.eigvalsh"),
    ("numpy.linalg", "inv", "numpy.linalg.inv"),
    ("numpy.linalg", "matrix_rank", "numpy.linalg.matrix_rank"),
    ("numpy.linalg", "svd", "numpy.linalg.svd"),
    ("numpy.linalg", "solve", "numpy.linalg.solve"),
    ("numpy.linalg", "lstsq", "numpy.linalg.lstsq"),
    ("numpy.linalg", "pinv", "numpy.linalg.pinv"),
    ("numpy.linalg", "cholesky", "numpy.linalg.cholesky"),
    ("numpy.linalg", "qr", "numpy.linalg.qr"),
    ("numpy.linalg", "det", "numpy.linalg.det"),
    ("numpy.linalg", "slogdet", "numpy.linalg.slogdet"),
    ("numpy.linalg", "eig", "numpy.linalg.eig"),
    ("numpy.linalg", "eigh", "numpy.linalg.eigh"),
    ("numpy.linalg", "eigvals", "numpy.linalg.eigvals"),
    ("numpy.linalg", "eigvalsh", "numpy.linalg.eigvalsh"),
)
LAPACK_LABELS = tuple(item[2] for item in LAPACK_TARGETS)


class LapackDisabled(RuntimeError):
    """Raised by an injected LAPACK entry point."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"LAPACK entry point disabled: {name}")


@dataclass
class LapackBlocker:
    """Temporarily replace public LAPACK entry points with counted failures."""

    patches: list[tuple[Any, str, Any, str]]
    calls: dict[str, int]
    probe_calls: dict[str, int]

    @classmethod
    def install(cls) -> "LapackBlocker":
        patches: list[tuple[Any, str, Any, str]] = []
        calls: dict[str, int] = {}
        for module_name, attribute, label in LAPACK_TARGETS:
            module = importlib.import_module(module_name)
            original = getattr(module, attribute)
            blocker = cls(patches=patches, calls=calls, probe_calls={})

            def make_blocked(blocker: LapackBlocker, name: str):
                def blocked(*args: Any, **kwargs: Any) -> Any:
                    blocker.calls[name] = blocker.calls.get(name, 0) + 1
                    raise LapackDisabled(name)

                return blocked

            setattr(module, attribute, make_blocked(blocker, label))
            patches.append((module, attribute, original, label))
        return cls(patches=patches, calls=calls, probe_calls={})

    def probe(self) -> dict[str, int]:
        """Call every patched entry point and require the injected exception."""

        for module, attribute, _original, label in self.patches:
            before = self.calls.get(label, 0)
            try:
                getattr(module, attribute)(None)
            except LapackDisabled as exc:
                if exc.name != label:
                    raise AssertionError(
                        f"wrong injected failure for {label}: {exc.name}"
                    ) from exc
            else:
                raise AssertionError(f"LAPACK entry point was not blocked: {label}")
            self.probe_calls[label] = self.calls.get(label, 0) - before
        return dict(self.probe_calls)

    def reset_runtime_calls(self) -> None:
        self.calls.clear()

    def snapshot(self) -> dict[str, int]:
        return {label: self.calls.get(label, 0) for label in LAPACK_LABELS}

    def restore(self) -> None:
        for module, attribute, original, _label in reversed(self.patches):
            setattr(module, attribute, original)
        self.patches.clear()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _ensure_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _require(isinstance(key, str), f"{path}: non-string key")
            _ensure_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _ensure_finite(item, f"{path}[{index}]")
    elif isinstance(value, float):
        _require(math.isfinite(value), f"{path}: non-finite number")
    elif value is None or isinstance(value, (str, int, bool)):
        return
    else:
        raise ValueError(f"{path}: unsupported JSON value type")


def _sha256_array(array: Any) -> str:
    import numpy as np

    contiguous = np.ascontiguousarray(array, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _matrix_relative_difference(left: Any, right: Any) -> float:
    import numpy as np

    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    _require(a.shape == b.shape, "comparison matrix shape mismatch")
    numerator = math.sqrt(float(np.sum((a - b) ** 2)))
    denominator = max(
        math.sqrt(float(np.sum(a**2))),
        math.sqrt(float(np.sum(b**2))),
        1e-300,
    )
    return numerator / denominator


def _redact_error(exc: BaseException) -> dict[str, str]:
    text = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    for marker in (str(ROOT), str(Path.home())):
        text = text.replace(marker, ".")
    return {"type": type(exc).__name__, "message": text[:500]}


def _summarize_checks(checks: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(row["status"] == "PASS" for row in checks)
    failed = sum(row["status"] == "FAIL" for row in checks)
    skipped = sum(row["status"] == "SKIP" for row in checks)
    return {
        "overall": "PASS" if failed == 0 and skipped == 0 else "FAIL",
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
    }


def _deterministic_matrix(rows: int, columns: int, phase: float) -> list[list[float]]:
    return [
        [
            math.sin(0.17 * (row + 1) * (column + 1) + phase)
            + 0.01 * (row - column)
            for column in range(columns)
        ]
        for row in range(rows)
    ]


def _python_gemm_reference(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> list[list[float]]:
    rows = len(left)
    inner = len(right)
    columns = len(right[0]) if inner else 0
    if any(len(row) != inner for row in left):
        raise ValueError("incompatible matrix shapes")
    return [
        [
            math.fsum(
                float(left[row][index]) * float(right[index][column])
                for index in range(inner)
            )
            for column in range(columns)
        ]
        for row in range(rows)
    ]


def check_import(threads: int) -> dict[str, Any]:
    import torch
    import tensorlbm

    symbols = ["equilibrium", "macroscopic", "collide_bgk", "stream"]
    for symbol in symbols:
        getattr(tensorlbm, symbol)
    actual_threads = int(torch.get_num_threads())
    if actual_threads != threads:
        raise AssertionError(
            f"torch thread count {actual_threads} does not match {threads}"
        )
    return {
        "public_api_ok": True,
        "public_api_symbols": symbols,
        "torch_num_threads": actual_threads,
    }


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
    rank = int(rank_f64(matrix))
    identity = np.eye(size)
    residual = max(
        float(np.max(np.abs(matrix @ inverse - identity))),
        float(np.max(np.abs(inverse @ matrix - identity))),
    )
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
        "inverse_values": inverse.tolist(),
        "tolerance": NUMERICAL_TOLERANCE,
    }


def check_d3q19_mrt() -> dict[str, Any]:
    import numpy as np
    from tensorlbm.linalg_safe import rank_f64
    from tensorlbm.solver3d import _build_d3q19_mrt_matrices

    matrix_data, inverse_data = _build_d3q19_mrt_matrices()
    matrix = np.asarray(matrix_data, dtype=np.float64)
    inverse = np.asarray(inverse_data, dtype=np.float64)
    identity = np.eye(19)
    residual = max(
        float(np.max(np.abs(matrix @ inverse - identity))),
        float(np.max(np.abs(inverse @ matrix - identity))),
    )
    rank = int(rank_f64(matrix))
    if rank != 19:
        raise AssertionError(f"D3Q19 MRT rank mismatch: got {rank}, expected 19")
    if residual > NUMERICAL_TOLERANCE:
        raise AssertionError(
            f"D3Q19 MRT residual {residual:.3e} exceeds "
            f"{NUMERICAL_TOLERANCE:.1e}"
        )
    return {
        "shape": [19, 19],
        "rank": rank,
        "two_sided_residual_max": residual,
        "inverse_values": inverse.tolist(),
        "tolerance": NUMERICAL_TOLERANCE,
    }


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
        "output_sha256": _sha256_array(values),
        "finite": True,
        "tolerance": NUMERICAL_TOLERANCE,
    }


def _equilibrium_numpy(rho: Any, ux: Any, uy: Any) -> Any:
    import numpy as np

    velocities = (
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
    weights = (4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36)
    result = np.empty((9,) + rho.shape, dtype=np.float64)
    speed_squared = ux * ux + uy * uy
    for direction, (cx, cy) in enumerate(velocities):
        cu = cx * ux + cy * uy
        result[direction] = (
            weights[direction]
            * rho
            * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * speed_squared)
        )
    return result


def _d2q9_reference_step(populations: Any, tau: float) -> Any:
    import numpy as np

    velocities = (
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
    rho = populations.sum(axis=0)
    ux = sum(velocities[q][0] * populations[q] for q in range(9)) / rho
    uy = sum(velocities[q][1] * populations[q] for q in range(9)) / rho
    equilibrium = _equilibrium_numpy(rho, ux, uy)
    post_collision = populations - (populations - equilibrium) / tau
    streamed = np.empty_like(post_collision)
    for direction, (cx, cy) in enumerate(velocities):
        streamed[direction] = np.roll(
            post_collision[direction], shift=(cy, cx), axis=(0, 1)
        )
    return streamed


def check_d2q9_step() -> dict[str, Any]:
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
        "output_sha256": _sha256_array(got),
        "finite": True,
        "tolerance": NUMERICAL_TOLERANCE,
    }


CHECK_FUNCTIONS = {
    "linalg": check_linalg,
    "d3q19_mrt": check_d3q19_mrt,
    "gemm": check_gemm,
    "d2q9_step": check_d2q9_step,
}


def run_worker(mode: str, threads: int) -> dict[str, Any]:
    if mode not in {"control", "no_lapack"}:
        raise ValueError("mode must be 'control' or 'no_lapack'")
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")

    import numpy as np
    import torch

    torch.set_num_threads(threads)
    started = time.perf_counter()
    started_at = _utc_now()
    environment = {
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "tensorlbm_version": None,
        "torch_num_threads": int(torch.get_num_threads()),
    }
    injection: dict[str, Any] = {
        "enabled": mode == "no_lapack",
        "patched_functions": [],
        "probe_calls": {},
        "runtime_calls": {},
        "probe_passed": None,
    }
    blocker: LapackBlocker | None = None
    if mode == "no_lapack":
        try:
            blocker = LapackBlocker.install()
            injection["patched_functions"] = list(LAPACK_LABELS)
            injection["probe_calls"] = blocker.probe()
            injection["probe_passed"] = True
            blocker.reset_runtime_calls()
        except Exception as exc:
            injection["probe_passed"] = False
            injection["error"] = _redact_error(exc)

    checks: list[dict[str, Any]] = []
    import_failed = False
    try:
        for name in CHECK_NAMES:
            check_started = time.perf_counter()
            if name != "import" and import_failed:
                row = {
                    "name": name,
                    "status": "SKIP",
                    "duration_s": time.perf_counter() - check_started,
                    "reason": "import check failed",
                }
            else:
                try:
                    if name == "import":
                        if mode == "no_lapack" and injection["probe_passed"] is not True:
                            raise RuntimeError("LAPACK fault injection did not initialize")
                        metrics = check_import(threads)
                        import tensorlbm

                        environment["tensorlbm_version"] = str(tensorlbm.__version__)
                    else:
                        metrics = CHECK_FUNCTIONS[name]()
                    row = {
                        "name": name,
                        "status": "PASS",
                        "duration_s": time.perf_counter() - check_started,
                        "metrics": metrics,
                    }
                except Exception as exc:
                    row = {
                        "name": name,
                        "status": "FAIL",
                        "duration_s": time.perf_counter() - check_started,
                        "error": _redact_error(exc),
                    }
                    if name == "import":
                        import_failed = True
            checks.append(row)
    finally:
        if blocker is not None:
            injection["runtime_calls"] = blocker.snapshot()
            blocker.restore()

    report = {
        "schema_version": SCHEMA_VERSION,
        "suite": WORKER_SUITE_NAME,
        "mode": mode,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "duration_s": time.perf_counter() - started,
        "environment": environment,
        "injection": injection,
        "checks": checks,
        "summary": _summarize_checks(checks),
    }
    return report


def _validate_matrix_values(value: Any, size: int, path: str) -> None:
    _require(isinstance(value, list) and len(value) == size, f"{path}: row count")
    for row in value:
        _require(isinstance(row, list) and len(row) == size, f"{path}: column count")
        for item in row:
            _require(type(item) in {int, float}, f"{path}: numeric value")
            _require(math.isfinite(float(item)), f"{path}: finite value")


def _validate_hash(value: Any, path: str) -> None:
    _require(isinstance(value, str) and len(value) == 64, f"{path}: hash length")
    _require(all(char in "0123456789abcdef" for char in value), f"{path}: hash chars")


def _validate_pass_metrics(name: str, metrics: dict[str, Any]) -> None:
    if name == "import":
        _require(metrics.get("public_api_ok") is True, "import.public_api_ok")
        _require(
            metrics.get("public_api_symbols")
            == ["equilibrium", "macroscopic", "collide_bgk", "stream"],
            "import.public_api_symbols",
        )
        _require(
            type(metrics.get("torch_num_threads")) is int
            and metrics["torch_num_threads"] >= 1,
            "import.torch_num_threads",
        )
    elif name == "linalg":
        _require(metrics.get("matrix_size") == 8, "linalg.matrix_size")
        _require(metrics.get("rank") == 8, "linalg.rank")
        _require(
            float(metrics.get("inverse_residual_max", math.inf))
            <= NUMERICAL_TOLERANCE,
            "linalg.inverse_residual_max",
        )
        _require(metrics.get("tolerance") == NUMERICAL_TOLERANCE, "linalg.tolerance")
        _validate_matrix_values(metrics.get("inverse_values"), 8, "linalg.inverse_values")
    elif name == "d3q19_mrt":
        _require(metrics.get("shape") == [19, 19], "d3q19_mrt.shape")
        _require(metrics.get("rank") == 19, "d3q19_mrt.rank")
        _require(
            float(metrics.get("two_sided_residual_max", math.inf))
            <= NUMERICAL_TOLERANCE,
            "d3q19_mrt.two_sided_residual_max",
        )
        _require(
            metrics.get("tolerance") == NUMERICAL_TOLERANCE,
            "d3q19_mrt.tolerance",
        )
        _validate_matrix_values(
            metrics.get("inverse_values"), 19, "d3q19_mrt.inverse_values"
        )
    elif name == "gemm":
        _require(metrics.get("shape") == [16, 19, 13], "gemm.shape")
        _require(metrics.get("dtype") == "float64", "gemm.dtype")
        _require(metrics.get("finite") is True, "gemm.finite")
        _require(
            float(metrics.get("absolute_max_error", math.inf))
            <= NUMERICAL_TOLERANCE,
            "gemm.absolute_max_error",
        )
        _require(
            float(metrics.get("relative_max_error", math.inf))
            <= NUMERICAL_TOLERANCE,
            "gemm.relative_max_error",
        )
        _require(metrics.get("tolerance") == NUMERICAL_TOLERANCE, "gemm.tolerance")
        _validate_hash(metrics.get("output_sha256"), "gemm.output_sha256")
    elif name == "d2q9_step":
        _require(metrics.get("grid") == [16, 16], "d2q9_step.grid")
        _require(metrics.get("tau") == 0.8, "d2q9_step.tau")
        _require(metrics.get("finite") is True, "d2q9_step.finite")
        _require(
            float(metrics.get("mass_relative_drift", math.inf))
            <= NUMERICAL_TOLERANCE,
            "d2q9_step.mass_relative_drift",
        )
        _require(
            float(metrics.get("reference_max_abs_error", math.inf))
            <= NUMERICAL_TOLERANCE,
            "d2q9_step.reference_max_abs_error",
        )
        _require(
            metrics.get("tolerance") == NUMERICAL_TOLERANCE,
            "d2q9_step.tolerance",
        )
        _validate_hash(metrics.get("output_sha256"), "d2q9_step.output_sha256")


def validate_worker_report(report: dict[str, Any], expected_mode: str) -> None:
    _require(isinstance(report, dict), "worker report must be an object")
    required = {
        "schema_version",
        "suite",
        "mode",
        "started_at",
        "finished_at",
        "duration_s",
        "environment",
        "injection",
        "checks",
        "summary",
    }
    _require(set(report) == required, "worker top-level fields")
    _require(report["schema_version"] == SCHEMA_VERSION, "worker schema_version")
    _require(report["suite"] == WORKER_SUITE_NAME, "worker suite")
    _require(report["mode"] == expected_mode, "worker mode")
    _require(isinstance(report["started_at"], str) and report["started_at"], "started_at")
    _require(isinstance(report["finished_at"], str) and report["finished_at"], "finished_at")
    _require(
        isinstance(report["duration_s"], (int, float))
        and math.isfinite(report["duration_s"])
        and report["duration_s"] >= 0.0,
        "worker duration_s",
    )
    _ensure_finite(report, "worker")
    environment = report["environment"]
    _require(
        set(environment)
        == {
            "python_version",
            "torch_version",
            "numpy_version",
            "tensorlbm_version",
            "torch_num_threads",
        },
        "worker environment fields",
    )
    for key in ("python_version", "torch_version", "numpy_version", "tensorlbm_version"):
        _require(
            environment[key] is None or isinstance(environment[key], str),
            f"worker environment.{key}",
        )
    _require(
        type(environment["torch_num_threads"]) is int
        and environment["torch_num_threads"] >= 1,
        "worker environment.torch_num_threads",
    )

    injection = report["injection"]
    _require(
        set(injection)
        == {
            "enabled",
            "patched_functions",
            "probe_calls",
            "runtime_calls",
            "probe_passed",
        },
        "worker injection fields",
    )
    _require(injection["enabled"] is (expected_mode == "no_lapack"), "injection.enabled")
    if expected_mode == "control":
        _require(injection["patched_functions"] == [], "control patched_functions")
        _require(injection["probe_calls"] == {}, "control probe_calls")
        _require(injection["runtime_calls"] == {}, "control runtime_calls")
        _require(injection["probe_passed"] is None, "control probe_passed")
    else:
        _require(
            injection["patched_functions"] == list(LAPACK_LABELS),
            "no_lapack patched_functions",
        )
        _require(
            injection["probe_calls"] == {label: 1 for label in LAPACK_LABELS},
            "no_lapack probe_calls",
        )
        _require(injection["probe_passed"] is True, "no_lapack probe_passed")
        _require(isinstance(injection["runtime_calls"], dict), "runtime_calls object")
        _require(
            set(injection["runtime_calls"]) == set(LAPACK_LABELS),
            "runtime_calls labels",
        )
        for label, count in injection["runtime_calls"].items():
            _require(type(count) is int and count >= 0, f"runtime_calls.{label}")
        if report["summary"]["overall"] == "PASS":
            for label in (
                "torch.linalg.inv",
                "torch.linalg.matrix_rank",
                "numpy.linalg.inv",
            ):
                _require(
                    injection["runtime_calls"][label] >= 2,
                    f"runtime_calls.{label}: fallback path not exercised",
                )

    checks = report["checks"]
    _require(isinstance(checks, list) and len(checks) == len(CHECK_NAMES), "worker checks")
    import_failed = False
    for expected_name, row in zip(CHECK_NAMES, checks, strict=True):
        _require(isinstance(row, dict), f"{expected_name} row")
        _require(row.get("name") == expected_name, f"{expected_name} name")
        _require(row.get("status") in {"PASS", "FAIL", "SKIP"}, f"{expected_name} status")
        if expected_name == "import":
            _require(row["status"] in {"PASS", "FAIL"}, "import status")
            import_failed = row["status"] == "FAIL"
        elif import_failed:
            _require(row["status"] == "SKIP", f"{expected_name} must skip")
        else:
            _require(row["status"] != "SKIP", f"{expected_name} cannot skip")
        _require(
            isinstance(row.get("duration_s"), (int, float))
            and math.isfinite(row["duration_s"])
            and row["duration_s"] >= 0.0,
            f"{expected_name}.duration_s",
        )
        if row["status"] == "PASS":
            _require(
                set(row) == {"name", "status", "duration_s", "metrics"},
                f"{expected_name} PASS fields",
            )
            _require(isinstance(row["metrics"], dict), f"{expected_name}.metrics")
            _validate_pass_metrics(expected_name, row["metrics"])
        elif row["status"] == "FAIL":
            _require(
                set(row) == {"name", "status", "duration_s", "error"},
                f"{expected_name} FAIL fields",
            )
            _require(
                isinstance(row["error"], dict)
                and set(row["error"]) == {"type", "message"},
                f"{expected_name} error fields",
            )
        else:
            _require(
                set(row) == {"name", "status", "duration_s", "reason"},
                f"{expected_name} SKIP fields",
            )
            _require(isinstance(row["reason"], str) and row["reason"], "skip reason")
    _require(report["summary"] == _summarize_checks(checks), "worker summary")


def _worker_command(mode: str, threads: int) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        mode,
        "--threads",
        str(threads),
    ]


def _worker_environment(threads: int) -> dict[str, str]:
    environment = os.environ.copy()
    source = str(ROOT / "src")
    if environment.get("PYTHONPATH"):
        environment["PYTHONPATH"] = source + os.pathsep + environment["PYTHONPATH"]
    else:
        environment["PYTHONPATH"] = source
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = str(threads)
    return environment


def _run_worker_subprocess(mode: str, threads: int) -> dict[str, Any]:
    completed = subprocess.run(
        _worker_command(mode, threads),
        cwd=ROOT,
        env=_worker_environment(threads),
        capture_output=True,
        timeout=WORKER_TIMEOUT_S,
        check=False,
    )
    try:
        report = json.loads(completed.stdout.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"{mode} worker did not emit JSON (rc={completed.returncode}): "
            f"{completed.stderr.decode('utf-8', errors='replace')[:500]}"
        ) from exc
    validate_worker_report(report, mode)
    return report


def _check_metrics(report: dict[str, Any], name: str) -> dict[str, Any] | None:
    for row in report["checks"]:
        if row["name"] == name and row["status"] == "PASS":
            return row["metrics"]
    return None


def _build_comparison(
    control: dict[str, Any], no_lapack: dict[str, Any]
) -> dict[str, Any]:
    control_linalg = _check_metrics(control, "linalg")
    no_lapack_linalg = _check_metrics(no_lapack, "linalg")
    control_mrt = _check_metrics(control, "d3q19_mrt")
    no_lapack_mrt = _check_metrics(no_lapack, "d3q19_mrt")
    control_gemm = _check_metrics(control, "gemm")
    no_lapack_gemm = _check_metrics(no_lapack, "gemm")
    control_step = _check_metrics(control, "d2q9_step")
    no_lapack_step = _check_metrics(no_lapack, "d2q9_step")

    linalg_difference = (
        _matrix_relative_difference(
            control_linalg["inverse_values"], no_lapack_linalg["inverse_values"]
        )
        if control_linalg is not None and no_lapack_linalg is not None
        else None
    )
    mrt_difference = (
        _matrix_relative_difference(
            control_mrt["inverse_values"], no_lapack_mrt["inverse_values"]
        )
        if control_mrt is not None and no_lapack_mrt is not None
        else None
    )
    gemm_equal = (
        control_gemm["output_sha256"] == no_lapack_gemm["output_sha256"]
        if control_gemm is not None and no_lapack_gemm is not None
        else False
    )
    step_equal = (
        control_step["output_sha256"] == no_lapack_step["output_sha256"]
        if control_step is not None and no_lapack_step is not None
        else False
    )
    passed = (
        linalg_difference is not None
        and linalg_difference <= COMPARISON_TOLERANCE
        and mrt_difference is not None
        and mrt_difference <= COMPARISON_TOLERANCE
        and gemm_equal
        and step_equal
    )
    return {
        "linalg_inverse_relative_difference": linalg_difference,
        "d3q19_inverse_relative_difference": mrt_difference,
        "gemm_bitwise_equal": gemm_equal,
        "d2q9_step_bitwise_equal": step_equal,
        "relative_tolerance": COMPARISON_TOLERANCE,
        "passed": passed,
    }


def run_suite(threads: int = 1) -> dict[str, Any]:
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    started = time.perf_counter()
    started_at = _utc_now()
    control = _run_worker_subprocess("control", threads)
    no_lapack = _run_worker_subprocess("no_lapack", threads)
    comparison = _build_comparison(control, no_lapack)
    checks = control["checks"] + no_lapack["checks"]
    summary = {
        "overall": (
            "PASS"
            if control["summary"]["overall"] == "PASS"
            and no_lapack["summary"]["overall"] == "PASS"
            and comparison["passed"]
            else "FAIL"
        ),
        "control_overall": control["summary"]["overall"],
        "no_lapack_overall": no_lapack["summary"]["overall"],
        "comparison_passed": comparison["passed"],
        "checks_passed": sum(row["status"] == "PASS" for row in checks),
        "checks_failed": sum(row["status"] == "FAIL" for row in checks),
        "checks_skipped": sum(row["status"] == "SKIP" for row in checks),
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "duration_s": time.perf_counter() - started,
        "config": {
            "threads": threads,
            "numerical_tolerance": NUMERICAL_TOLERANCE,
            "comparison_tolerance": COMPARISON_TOLERANCE,
            "worker_timeout_s": WORKER_TIMEOUT_S,
        },
        "control": control,
        "no_lapack": no_lapack,
        "comparison": comparison,
        "summary": summary,
    }
    validate_report(report)
    return report


def validate_report(report: dict[str, Any]) -> None:
    _require(isinstance(report, dict), "report must be an object")
    _require(
        set(report)
        == {
            "schema_version",
            "suite",
            "started_at",
            "finished_at",
            "duration_s",
            "config",
            "control",
            "no_lapack",
            "comparison",
            "summary",
        },
        "top-level fields",
    )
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
    _ensure_finite(report, "report")
    config = report["config"]
    _require(
        set(config)
        == {
            "threads",
            "numerical_tolerance",
            "comparison_tolerance",
            "worker_timeout_s",
        },
        "config fields",
    )
    _require(type(config["threads"]) is int and config["threads"] >= 1, "config.threads")
    _require(
        config["numerical_tolerance"] == NUMERICAL_TOLERANCE,
        "config.numerical_tolerance",
    )
    _require(
        config["comparison_tolerance"] == COMPARISON_TOLERANCE,
        "config.comparison_tolerance",
    )
    _require(config["worker_timeout_s"] == WORKER_TIMEOUT_S, "config.worker_timeout_s")
    _require(
        report["control"]["environment"]["torch_num_threads"] == config["threads"],
        "control thread count",
    )
    _require(
        report["no_lapack"]["environment"]["torch_num_threads"] == config["threads"],
        "no_lapack thread count",
    )
    validate_worker_report(report["control"], "control")
    validate_worker_report(report["no_lapack"], "no_lapack")
    expected_comparison = _build_comparison(report["control"], report["no_lapack"])
    _require(report["comparison"] == expected_comparison, "comparison mismatch")
    checks = report["control"]["checks"] + report["no_lapack"]["checks"]
    expected_summary = {
        "overall": (
            "PASS"
            if report["control"]["summary"]["overall"] == "PASS"
            and report["no_lapack"]["summary"]["overall"] == "PASS"
            and expected_comparison["passed"]
            else "FAIL"
        ),
        "control_overall": report["control"]["summary"]["overall"],
        "no_lapack_overall": report["no_lapack"]["summary"]["overall"],
        "comparison_passed": expected_comparison["passed"],
        "checks_passed": sum(row["status"] == "PASS" for row in checks),
        "checks_failed": sum(row["status"] == "FAIL" for row in checks),
        "checks_skipped": sum(row["status"] == "SKIP" for row in checks),
    }
    _require(report["summary"] == expected_summary, "summary mismatch")


def _serialize(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="also write the JSON report here")
    parser.add_argument("--threads", type=int, default=1, help="positive thread count")
    parser.add_argument(
        "--worker",
        choices=("control", "no_lapack"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.worker is not None:
        report = run_worker(args.worker, args.threads)
        validate_worker_report(report, args.worker)
    else:
        report = run_suite(args.threads)
    serialized = _serialize(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    sys.stdout.write(serialized)
    summary = report["summary"]
    return 0 if summary["overall"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
