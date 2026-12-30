#!/usr/bin/env python3
"""Adversarially audit the two no-LAPACK smoke evidence validators.

The subject suites are executed for real.  Twelve predeclared mutations then
preserve each subject validator's local consistency while breaking the binding
between reported arrays, hashes, residuals, or comparison derivatives.  The
strict validator in this file recomputes those quantities from deterministic
inputs and rejects every mutation while accepting both canonical reports.

This is an evidence-integrity audit, not a substitute for testing a real wheel
without LAPACK or for independent engineering acceptance.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "tools" / "theme_siteadapt_1229_2214_54_no_lapack_smoke.py"
CUMULANT_PATH = ROOT / "tools" / "theme_siteadapt_1229_2256_86_cumulant_no_lapack.py"
TASK_KEY = "theme-siteadapt-1230-1110-34"
SCHEMA_VERSION = "1.0"
AUDIT_SCHEMA = "no-lapack-smoke-evidence-adversarial-audit-v1"
VERDICT_SCHEMA = "no-lapack-smoke-evidence-adversarial-verdict-v1"
TOLERANCE = 1e-12
MUTATION_NAMES = (
    "base_linalg_inverse_value",
    "base_d3q19_inverse_value",
    "base_gemm_output_hash",
    "base_d2q9_output_hash",
    "base_linalg_residual_metric",
    "base_d3q19_residual_metric",
    "base_gemm_error_metric",
    "base_d2q9_min_population",
    "cumulant_inverse_value",
    "cumulant_collision_value",
    "cumulant_comparison_metric",
    "cumulant_matrix_hash",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    _require(spec is not None and spec.loader is not None, f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_volatile(item)
            for key, item in value.items()
            if key not in {"started_at", "finished_at", "duration_s"}
        }
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    return value


def _stable_fingerprint(report: dict[str, Any]) -> str:
    return _sha256_json(_strip_volatile(report))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _error(exc: BaseException) -> dict[str, str]:
    text = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return {"type": type(exc).__name__, "message": text[:500]}


def _metrics(report: dict[str, Any], name: str, *, offset: int = 0) -> dict[str, Any]:
    for row in report["checks"][offset:]:
        if row["name"] == name:
            _require(row["status"] == "PASS", f"{name}: strict gate requires PASS")
            return row["metrics"]
    raise ValueError(f"{name}: missing check")


def _base_metrics(report: dict[str, Any], mode: str, name: str) -> dict[str, Any]:
    return _metrics(report[mode], name)


def _array(value: Any, shape: tuple[int, ...], name: str) -> Any:
    import numpy as np

    array = np.asarray(value, dtype=np.float64)
    _require(array.shape == shape, f"{name}: shape")
    _require(bool(np.isfinite(array).all()), f"{name}: finite values")
    return array


def _relative_difference(left: Any, right: Any) -> float:
    import numpy as np

    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    _require(a.shape == b.shape, "comparison shape mismatch")
    numerator = math.sqrt(float(np.sum((a - b) ** 2)))
    denominator = max(math.sqrt(float(np.sum(a**2))), math.sqrt(float(np.sum(b**2))), 1e-300)
    return numerator / denominator


def _two_sided_residual(matrix: Any, inverse: Any) -> float:
    import numpy as np

    identity = np.eye(matrix.shape[0], dtype=np.float64)
    return max(
        float(np.max(np.abs(matrix @ inverse - identity))),
        float(np.max(np.abs(inverse @ matrix - identity))),
    )


def _same_float(observed: Any, expected: float, name: str, *, tolerance: float = 1e-15) -> None:
    _require(
        type(observed) in (int, float) and math.isfinite(float(observed)),
        f"{name}: finite number",
    )
    _require(
        math.isclose(float(observed), float(expected), rel_tol=0.0, abs_tol=tolerance),
        f"{name}: reported {observed!r}, recomputed {expected!r}",
    )


def _base_linalg_matrix() -> Any:
    import numpy as np

    size = 8
    matrix = np.empty((size, size), dtype=np.float64)
    for row in range(size):
        for column in range(size):
            diagonal = float(row + 2) if row == column else 0.0
            matrix[row, column] = diagonal + 0.01 * (row + 1) * (column + 1)
    return matrix


def _expected_base_gemm() -> dict[str, Any]:
    import torch

    left = _deterministic_matrix(16, 19, 0.3)
    right = _deterministic_matrix(19, 13, 1.1)
    reference = _python_gemm_reference(left, right)
    got = torch.mm(
        torch.tensor(left, dtype=torch.float64),
        torch.tensor(right, dtype=torch.float64),
    )
    values = got.tolist()
    absolute_error = max(
        abs(values[row][column] - reference[row][column])
        for row in range(len(reference))
        for column in range(len(reference[row]))
    )
    scale = max(abs(value) for row in reference for value in row)
    return {
        "shape": [16, 19, 13],
        "dtype": "float64",
        "absolute_max_error": float(absolute_error),
        "relative_max_error": float(absolute_error / max(scale, 1e-300)),
        "output_sha256": _sha256_array(values),
        "finite": True,
        "tolerance": TOLERANCE,
    }


def _expected_base_d2q9() -> dict[str, Any]:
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
    got = tensorlbm.stream(tensorlbm.collide_bgk(populations, 0.8)).numpy()
    reference = _d2q9_reference_step(initial, 0.8)
    mass_before = float(initial.sum())
    mass_after = float(got.sum())
    return {
        "grid": [ny, nx],
        "tau": 0.8,
        "mass_before": mass_before,
        "mass_after": mass_after,
        "mass_relative_drift": abs(mass_after - mass_before) / abs(mass_before),
        "reference_max_abs_error": float(np.max(np.abs(got - reference))),
        "min_population": float(got.min()),
        "output_sha256": _sha256_array(got),
        "finite": True,
        "tolerance": TOLERANCE,
    }


def _cumulant_initial() -> tuple[Any, Any]:
    import torch
    from tensorlbm.d3q27 import equilibrium27, macroscopic27

    torch.set_num_threads(1)
    nz, ny, nx = 2, 3, 4
    z = torch.linspace(-0.5, 0.5, nz, dtype=torch.float64).reshape(nz, 1, 1)
    y = torch.linspace(-0.5, 0.5, ny, dtype=torch.float64).reshape(1, ny, 1)
    x = torch.linspace(-0.5, 0.5, nx, dtype=torch.float64).reshape(1, 1, nx)
    rho = 1.0 + 0.01 * (x + 2.0 * y - z)
    ux = 0.02 * torch.cos(2.0 * math.pi * y) * torch.ones_like(rho)
    uy = 0.01 * torch.sin(2.0 * math.pi * z) * torch.ones_like(rho)
    uz = -0.005 * torch.cos(2.0 * math.pi * x) * torch.ones_like(rho)
    populations = equilibrium27(rho, ux, uy, uz)
    index = torch.arange(populations.numel(), dtype=torch.float64).reshape_as(populations)
    populations = populations + 1e-4 * torch.sin(0.17 * (index + 1.0))
    return populations, macroscopic27(populations)


def _expected_cumulant_collision() -> dict[str, Any]:
    import numpy as np
    import torch
    from tensorlbm.cumulant import collide_cumulant_geier_d3q27
    from tensorlbm.d3q27 import equilibrium27, macroscopic27

    populations, before = _cumulant_initial()
    output = collide_cumulant_geier_d3q27(populations, tau=0.8)
    after = macroscopic27(output)
    mass_before = before[0]
    mass_after = after[0]
    momentum_before = torch.stack([before[0] * before[i] for i in range(1, 4)])
    momentum_after = torch.stack([after[0] * after[i] for i in range(1, 4)])
    mass_drift = float(
        ((mass_after - mass_before).abs().max() / mass_before.abs().max().clamp_min(1e-300)).item()
    )
    momentum_drift = float(
        (
            (momentum_after - momentum_before).abs().max()
            / momentum_before.abs().max().clamp_min(1e-300)
        ).item()
    )
    array = output.detach().cpu().numpy().astype(np.float64, copy=False)
    return {
        "grid": [2, 3, 4],
        "tau": 0.8,
        "finite": bool(torch.isfinite(output).all().item()),
        "mass_relative_drift": mass_drift,
        "momentum_relative_drift": momentum_drift,
        "tolerance": TOLERANCE,
        "output_sha256": _sha256_array(array),
        "output_values": array.reshape(-1).tolist(),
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
    left: list[list[float]], right: list[list[float]]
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

def _sha256_array(array: Any) -> str:
    import numpy as np

    contiguous = np.ascontiguousarray(array, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _validate_base_matrix_metrics(
    metrics: dict[str, Any], matrix: Any, name: str, *, size: int
) -> None:
    import numpy as np

    inverse = _array(metrics.get("inverse_values"), (size, size), f"{name}.inverse_values")
    residual = _two_sided_residual(matrix, inverse)
    _same_float(
        metrics.get("inverse_residual_max", metrics.get("two_sided_residual_max")),
        residual,
        f"{name}.residual",
    )
    _require(residual <= TOLERANCE, f"{name}: recomputed residual")
    reference = np.linalg.inv(matrix)
    _require(
        _relative_difference(inverse, reference) <= TOLERANCE,
        f"{name}: inverse differs from independent reference",
    )
    _require(int(np.linalg.matrix_rank(matrix)) == size, f"{name}: reference rank")


def strict_validate_base(base: Any, report: dict[str, Any]) -> None:
    """Validate a PASS base-smoke report by recomputing all numerical evidence."""
    import numpy as np
    import torch
    from tensorlbm.solver3d import _M_D3Q19_DATA

    torch.set_num_threads(1)
    base.validate_report(report)
    _require(report["summary"]["overall"] == "PASS", "strict base requires overall PASS")
    linalg_matrix = _base_linalg_matrix()
    d3q19_matrix = _array(_M_D3Q19_DATA, (19, 19), "D3Q19 matrix")
    expected_gemm = _expected_base_gemm()
    expected_d2q9 = _expected_base_d2q9()
    for mode in ("control", "no_lapack"):
        _validate_base_matrix_metrics(
            _base_metrics(report, mode, "linalg"), linalg_matrix, f"{mode}.linalg", size=8
        )
        _validate_base_matrix_metrics(
            _base_metrics(report, mode, "d3q19_mrt"),
            d3q19_matrix,
            f"{mode}.d3q19_mrt",
            size=19,
        )
        gemm = _base_metrics(report, mode, "gemm")
        _require(set(gemm) == set(expected_gemm), f"{mode}.gemm fields")
        _require(gemm["output_sha256"] == expected_gemm["output_sha256"], f"{mode}.gemm.output_sha256")
        _same_float(gemm["absolute_max_error"], expected_gemm["absolute_max_error"], f"{mode}.gemm.absolute_max_error")
        _same_float(gemm["relative_max_error"], expected_gemm["relative_max_error"], f"{mode}.gemm.relative_max_error")
        step = _base_metrics(report, mode, "d2q9_step")
        _require(set(step) == set(expected_d2q9), f"{mode}.d2q9_step fields")
        _require(step["output_sha256"] == expected_d2q9["output_sha256"], f"{mode}.d2q9_step.output_sha256")
        for key in (
            "mass_before",
            "mass_after",
            "mass_relative_drift",
            "reference_max_abs_error",
            "min_population",
        ):
            _same_float(step[key], expected_d2q9[key], f"{mode}.d2q9_step.{key}")
    expected_comparison = base._build_comparison(report["control"], report["no_lapack"])
    _require(report["comparison"] == expected_comparison, "strict base comparison mismatch")
    _require(expected_comparison["gemm_bitwise_equal"] is True, "strict base GEMM bitwise equality")
    _require(expected_comparison["d2q9_step_bitwise_equal"] is True, "strict base D2Q9 bitwise equality")


def _validate_cumulant_matrix_metrics(
    metrics: dict[str, Any], matrix: Any, name: str
) -> None:
    import numpy as np

    _require(metrics.get("shape") == [27, 27], f"{name}.shape")
    _require(metrics.get("rank") == 27, f"{name}.rank")
    _require(metrics.get("tolerance") == TOLERANCE, f"{name}.tolerance")
    _require(metrics.get("matrix_sha256") == _sha256_array(matrix), f"{name}.matrix_sha256")
    inverse = _array(metrics.get("inverse_values"), (27, 27), f"{name}.inverse_values")
    _require(metrics.get("inverse_sha256") == _sha256_array(inverse), f"{name}.inverse_sha256")
    residual = _two_sided_residual(matrix, inverse)
    _same_float(metrics.get("two_sided_residual_max"), residual, f"{name}.residual")
    _require(residual <= TOLERANCE, f"{name}: recomputed residual")
    _require(
        _relative_difference(inverse, np.linalg.inv(matrix)) <= TOLERANCE,
        f"{name}: inverse differs from independent reference",
    )
    _require(int(np.linalg.matrix_rank(matrix)) == 27, f"{name}: reference rank")


def _cumulant_drift_from_values(values: Any) -> tuple[float, float]:
    import torch
    from tensorlbm.d3q27 import macroscopic27

    _populations, before = _cumulant_initial()
    output = torch.tensor(values, dtype=torch.float64).reshape(27, 2, 3, 4)
    after = macroscopic27(output)
    mass_before = before[0]
    mass_after = after[0]
    momentum_before = torch.stack([before[0] * before[i] for i in range(1, 4)])
    momentum_after = torch.stack([after[0] * after[i] for i in range(1, 4)])
    mass_drift = float(
        ((mass_after - mass_before).abs().max() / mass_before.abs().max().clamp_min(1e-300)).item()
    )
    momentum_drift = float(
        (
            (momentum_after - momentum_before).abs().max()
            / momentum_before.abs().max().clamp_min(1e-300)
        ).item()
    )
    return mass_drift, momentum_drift


def strict_validate_cumulant(base: Any, report: dict[str, Any]) -> None:
    """Validate a PASS cumulant report by recomputing hashes and derivatives."""
    import numpy as np
    from tensorlbm.cumulant import _M_DATA
    from tensorlbm.d3q27 import _M_D3Q27_DATA

    base.validate_report(report)
    _require(
        set(report)
        == {
            "schema_version",
            "suite",
            "started_at",
            "finished_at",
            "duration_s",
            "checks",
            "comparison",
            "runtime_lapack_calls",
            "summary",
        },
        "strict cumulant top-level fields",
    )
    _require(report["summary"]["overall"] == "PASS", "strict cumulant requires overall PASS")
    d3q27_matrix = _array(_M_D3Q27_DATA, (27, 27), "D3Q27 matrix")
    moment_matrix = _array(_M_DATA, (27, 27), "cumulant matrix")
    expected_collision = _expected_cumulant_collision()
    for offset, mode in ((0, "control"), (4, "no_lapack")):
        for row in report["checks"][offset : offset + 4]:
            _require(set(row) == {"name", "status", "metrics"}, f"{mode} check fields")
        _validate_cumulant_matrix_metrics(
            _metrics(report, "d3q27_mrt", offset=offset), d3q27_matrix, f"{mode}.d3q27_mrt"
        )
        _validate_cumulant_matrix_metrics(
            _metrics(report, "cumulant_moment", offset=offset),
            moment_matrix,
            f"{mode}.cumulant_moment",
        )
        collision = _metrics(report, "collision", offset=offset)
        _require(set(collision) == set(expected_collision), f"{mode}.collision fields")
        values = _array(
            collision.get("output_values"), (27 * 2 * 3 * 4,), f"{mode}.collision.output_values"
        )
        _require(collision["output_sha256"] == _sha256_array(values), f"{mode}.collision.output_sha256")
        if mode == "control":
            _require(
                collision["output_sha256"] == expected_collision["output_sha256"],
                f"{mode}.collision recomputed output_sha256",
            )
            _require(
                np.array_equal(values, np.asarray(expected_collision["output_values"])),
                f"{mode}.collision output values",
            )
        else:
            _require(
                _relative_difference(values, expected_collision["output_values"]) <= TOLERANCE,
                f"{mode}.collision output differs from replayed reference",
            )
        mass_drift, momentum_drift = _cumulant_drift_from_values(values)
        _same_float(collision["mass_relative_drift"], mass_drift, f"{mode}.collision.mass_relative_drift")
        _same_float(collision["momentum_relative_drift"], momentum_drift, f"{mode}.collision.momentum_relative_drift")
    calls = report["runtime_lapack_calls"]
    _require(calls["control"] == {}, "strict cumulant control runtime calls")
    _require(set(calls["no_lapack"]) == set(base._load_base_smoke().LAPACK_LABELS), "strict cumulant runtime call labels")
    control_mrt = _metrics(report, "d3q27_mrt", offset=0)
    no_lapack_mrt = _metrics(report, "d3q27_mrt", offset=4)
    control_moment = _metrics(report, "cumulant_moment", offset=0)
    no_lapack_moment = _metrics(report, "cumulant_moment", offset=4)
    control_collision = _metrics(report, "collision", offset=0)
    no_lapack_collision = _metrics(report, "collision", offset=4)
    expected_comparison = {
        "d3q27_inverse_relative_difference": _relative_difference(
            control_mrt["inverse_values"], no_lapack_mrt["inverse_values"]
        ),
        "cumulant_inverse_relative_difference": _relative_difference(
            control_moment["inverse_values"], no_lapack_moment["inverse_values"]
        ),
        "collision_output_relative_difference": _relative_difference(
            control_collision["output_values"], no_lapack_collision["output_values"]
        ),
        "relative_tolerance": TOLERANCE,
        "passed": True,
    }
    expected_comparison["passed"] = max(
        expected_comparison["d3q27_inverse_relative_difference"],
        expected_comparison["cumulant_inverse_relative_difference"],
        expected_comparison["collision_output_relative_difference"],
    ) <= TOLERANCE
    _require(report["comparison"] == expected_comparison, "strict cumulant comparison mismatch")


def _mutate_base_linalg_inverse_value(base: Any, report: dict[str, Any]) -> None:
    for mode in ("control", "no_lapack"):
        _base_metrics(report, mode, "linalg")["inverse_values"][0][0] += 0.25
    report["comparison"] = base._build_comparison(report["control"], report["no_lapack"])


def _mutate_base_d3q19_inverse_value(base: Any, report: dict[str, Any]) -> None:
    for mode in ("control", "no_lapack"):
        _base_metrics(report, mode, "d3q19_mrt")["inverse_values"][0][0] += 0.25
    report["comparison"] = base._build_comparison(report["control"], report["no_lapack"])


def _mutate_base_gemm_output_hash(base: Any, report: dict[str, Any]) -> None:
    for mode in ("control", "no_lapack"):
        _base_metrics(report, mode, "gemm")["output_sha256"] = "0" * 64


def _mutate_base_d2q9_output_hash(base: Any, report: dict[str, Any]) -> None:
    for mode in ("control", "no_lapack"):
        _base_metrics(report, mode, "d2q9_step")["output_sha256"] = "0" * 64


def _mutate_base_linalg_residual_metric(base: Any, report: dict[str, Any]) -> None:
    for mode in ("control", "no_lapack"):
        _base_metrics(report, mode, "linalg")["inverse_residual_max"] = 5e-13


def _mutate_base_d3q19_residual_metric(base: Any, report: dict[str, Any]) -> None:
    for mode in ("control", "no_lapack"):
        _base_metrics(report, mode, "d3q19_mrt")["two_sided_residual_max"] = 0.0


def _mutate_base_gemm_error_metric(base: Any, report: dict[str, Any]) -> None:
    for mode in ("control", "no_lapack"):
        metrics = _base_metrics(report, mode, "gemm")
        metrics["absolute_max_error"] = 0.0
        metrics["relative_max_error"] = 0.0


def _mutate_base_d2q9_min_population(base: Any, report: dict[str, Any]) -> None:
    for mode in ("control", "no_lapack"):
        _base_metrics(report, mode, "d2q9_step")["min_population"] += 0.25


def _mutate_cumulant_inverse_value(base: Any, report: dict[str, Any]) -> None:
    for offset in (0, 4):
        _metrics(report, "d3q27_mrt", offset=offset)["inverse_values"][0][0] += 0.25


def _mutate_cumulant_collision_value(base: Any, report: dict[str, Any]) -> None:
    for offset in (0, 4):
        _metrics(report, "collision", offset=offset)["output_values"][0] += 0.25


def _mutate_cumulant_comparison_metric(base: Any, report: dict[str, Any]) -> None:
    _metrics(report, "collision", offset=4)["output_values"][0] += 0.25
    report["comparison"]["collision_output_relative_difference"] = 0.0
    report["comparison"]["passed"] = True


def _mutate_cumulant_matrix_hash(base: Any, report: dict[str, Any]) -> None:
    for offset in (0, 4):
        _metrics(report, "d3q27_mrt", offset=offset)["matrix_sha256"] = "0" * 64


MUTATIONS: dict[str, tuple[str, Callable[[Any, dict[str, Any]], None]]] = {
    "base_linalg_inverse_value": ("base", _mutate_base_linalg_inverse_value),
    "base_d3q19_inverse_value": ("base", _mutate_base_d3q19_inverse_value),
    "base_gemm_output_hash": ("base", _mutate_base_gemm_output_hash),
    "base_d2q9_output_hash": ("base", _mutate_base_d2q9_output_hash),
    "base_linalg_residual_metric": ("base", _mutate_base_linalg_residual_metric),
    "base_d3q19_residual_metric": ("base", _mutate_base_d3q19_residual_metric),
    "base_gemm_error_metric": ("base", _mutate_base_gemm_error_metric),
    "base_d2q9_min_population": ("base", _mutate_base_d2q9_min_population),
    "cumulant_inverse_value": ("cumulant", _mutate_cumulant_inverse_value),
    "cumulant_collision_value": ("cumulant", _mutate_cumulant_collision_value),
    "cumulant_comparison_metric": ("cumulant", _mutate_cumulant_comparison_metric),
    "cumulant_matrix_hash": ("cumulant", _mutate_cumulant_matrix_hash),
}


def _run_old_validator(subject: str, module: Any, report: dict[str, Any]) -> None:
    module.validate_report(report)


def _run_strict_validator(subject: str, base: Any, cumulant: Any, report: dict[str, Any]) -> None:
    if subject == "base":
        strict_validate_base(base, report)
    else:
        strict_validate_cumulant(cumulant, report)


def run_audit(canonical_reports: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Execute both suites, replay all mutations, and return raw audit evidence."""
    import torch

    torch.set_num_threads(1)
    base = _load_module(BASE_PATH, "_audit_base_no_lapack_smoke")
    cumulant = _load_module(CUMULANT_PATH, "_audit_cumulant_no_lapack_smoke")
    canonical = (
        canonical_reports
        if canonical_reports is not None
        else {"base": base.run_suite(threads=1), "cumulant": cumulant.run_suite()}
    )
    modules = {"base": base, "cumulant": cumulant}
    for subject, report in canonical.items():
        _run_old_validator(subject, modules[subject], report)
        _run_strict_validator(subject, base, cumulant, report)

    rows: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        subject, mutate = MUTATIONS[name]
        changed = copy.deepcopy(canonical[subject])
        mutate(modules[subject], changed)
        old_error: dict[str, str] | None = None
        strict_error: dict[str, str] | None = None
        try:
            _run_old_validator(subject, modules[subject], changed)
        except Exception as exc:  # noqa: BLE001 - audit records validator disposition
            old_error = _error(exc)
        try:
            _run_strict_validator(subject, base, cumulant, changed)
        except Exception as exc:  # noqa: BLE001 - audit records validator disposition
            strict_error = _error(exc)
        rows.append(
            {
                "name": name,
                "subject": subject,
                "old_validator_accepted": old_error is None,
                "old_validator_error": old_error,
                "strict_validator_accepted": strict_error is None,
                "strict_validator_error": strict_error,
            }
        )

    old_false_accepts = sum(row["old_validator_accepted"] for row in rows)
    strict_rejections = sum(not row["strict_validator_accepted"] for row in rows)
    metrics = {
        "canonical_reports_accepted": 2,
        "mutations": len(rows),
        "old_false_accepts": old_false_accepts,
        "strict_rejections": strict_rejections,
        "strict_false_accepts": len(rows) - strict_rejections,
    }
    return {
        "schema": AUDIT_SCHEMA,
        "task_key": TASK_KEY,
        "generated_at": _utc_now(),
        "disposition": "request_changes" if old_false_accepts >= 10 and strict_rejections == 12 else "fail",
        "subjects": {
            "base": {
                "path": str(BASE_PATH.relative_to(ROOT)),
                "sha256": _sha256_file(BASE_PATH),
                "suite": base.SUITE_NAME,
                "stable_fingerprint": _stable_fingerprint(canonical["base"]),
                "summary": canonical["base"]["summary"],
            },
            "cumulant": {
                "path": str(CUMULANT_PATH.relative_to(ROOT)),
                "sha256": _sha256_file(CUMULANT_PATH),
                "suite": cumulant.SUITE_NAME,
                "stable_fingerprint": _stable_fingerprint(canonical["cumulant"]),
                "summary": canonical["cumulant"]["summary"],
            },
        },
        "audit_tool": {
            "path": str(Path(__file__).relative_to(ROOT)),
            "sha256": _sha256_file(Path(__file__)),
        },
        "reference_qualification": (
            "Independent NumPy LAPACK inverses and ranks of the deterministic stored "
            "float64 matrices; array hashes and comparison derivatives recomputed in "
            "the audit process.  These are numerical software references, not experimental data."
        ),
        "mutation_rows": rows,
        "metrics": metrics,
        "independence_limitations": [
            "The subject validators and strict gate run in the same audit process.",
            "The strict gate reuses production collision functions for output replay while independently checking hashes, residuals, and derivatives.",
            "No real wheel without LAPACK, remote job, production SUBOFF run, or engineering acceptance was performed.",
        ],
        "checks_not_run": [
            "real no-LAPACK wheel installation",
            "remote CPU job",
            "production SUBOFF C_T run",
            "full repository test suite",
            "independent engineering acceptance",
        ],
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _verdict(results: dict[str, Any], results_path: Path) -> dict[str, Any]:
    return {
        "schema": VERDICT_SCHEMA,
        "task_key": TASK_KEY,
        "status": results["disposition"],
        "metrics": results["metrics"],
        "results_path": str(results_path),
        "results_sha256": _sha256_file(results_path),
        "audit_tool_sha256": results["audit_tool"]["sha256"],
        "engineering_acceptance": "not_claimed",
        "checks_not_run": results["checks_not_run"],
    }


def check_saved(results_path: Path, verdict_path: Path | None = None) -> dict[str, Any]:
    """Recompute the audit and verify the saved evidence and optional verdict."""
    saved = json.loads(results_path.read_text(encoding="utf-8"))
    current = run_audit()
    _require(saved.get("schema") == AUDIT_SCHEMA, "saved schema")
    _require(saved.get("task_key") == TASK_KEY, "saved task_key")
    _require(saved.get("subjects") == current["subjects"], "saved subject identity or fingerprint drift")
    _require(saved.get("audit_tool") == current["audit_tool"], "saved audit tool identity drift")
    _require(saved.get("metrics") == current["metrics"], "saved metrics drift")
    _require(saved.get("mutation_rows") == current["mutation_rows"], "saved mutation rows drift")
    _require(saved.get("disposition") == current["disposition"], "saved disposition drift")
    _require(current["metrics"]["old_false_accepts"] >= 10, "old false-accept threshold not met")
    _require(current["metrics"]["strict_rejections"] == 12, "strict rejection threshold not met")
    if verdict_path is not None:
        verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        expected = _verdict(current, results_path)
        _require(verdict == expected, "saved verdict drift")
    return current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write audit results JSON")
    parser.add_argument("--base-output", type=Path, help="write canonical base-smoke JSON")
    parser.add_argument("--cumulant-output", type=Path, help="write canonical cumulant-smoke JSON")
    parser.add_argument("--verdict", type=Path, help="write verdict JSON")
    parser.add_argument("--check", action="store_true", help="recompute and verify saved evidence")
    args = parser.parse_args(argv)
    if args.check:
        if args.output is None:
            parser.error("--check requires --output")
        current = check_saved(args.output, args.verdict)
        print(json.dumps({"status": "PASS", "metrics": current["metrics"]}, sort_keys=True))
        return 0

    base = _load_module(BASE_PATH, "_audit_base_no_lapack_smoke")
    cumulant = _load_module(CUMULANT_PATH, "_audit_cumulant_no_lapack_smoke")
    base_report = base.run_suite(threads=1)
    cumulant_report = cumulant.run_suite()
    results = run_audit({"base": base_report, "cumulant": cumulant_report})
    if args.base_output is not None:
        _write_json(args.base_output, base_report)
    if args.cumulant_output is not None:
        _write_json(args.cumulant_output, cumulant_report)
    if args.output is not None:
        _write_json(args.output, results)
        if args.verdict is not None:
            _write_json(args.verdict, _verdict(results, args.output))
    print(json.dumps({"status": results["disposition"], "metrics": results["metrics"]}, sort_keys=True))
    return 0 if results["disposition"] == "request_changes" else 2


if __name__ == "__main__":
    raise SystemExit(main())
