#!/usr/bin/env python3
"""CI-friendly forward/backward microbenchmark for differentiable MRT/cumulant steps.

Eight FP64 arms cross eager/GEMM, MRT/cumulant and periodic/soft-solid geometry.
The report binds raw timing samples to medians and MLUPS, checks GEMM forward
parity against the matching eager arm, checks tau/rate/(weight) directional
derivatives against centred finite differences, and applies an optional
same-configuration baseline regression gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.solver3d import collide_mrt3d_fused
from tensorlbm.suboff_ad import WeightField

SCHEMA_VERSION = "tensorlbm.adapp.t13.mrt_cumulant_micro.v1"
KIND = "differentiable_d3q19_collision_micro"
DEFAULT_GRID = 8
DEFAULT_REPEATS = 5
DEFAULT_WARMUP = 1
DEFAULT_SEED = 20261229
DEFAULT_MAX_DURATION_S = 10.0
DEFAULT_MAX_REGRESSION_RATIO = 1.35
FORWARD_TOLERANCE = 1e-12
FD_TOLERANCE = 1e-6
FD_STEP = 1e-6
NEGATIVE_CONTROL_TOLERANCE = 1e-10
TAU = 0.9
RATE_VALUES = {"mrt": 1.19, "cumulant": 1.1}
RATE_KEYS = {"mrt": "s_e", "cumulant": "omega_even"}
PHASES = ("forward", "backward", "total")

WORKLOAD_IDS = tuple(
    f"{implementation}_{collision}_{geometry}"
    for implementation in ("eager", "gemm")
    for collision in ("mrt", "cumulant")
    for geometry in ("periodic", "soft")
)
GEMM_WORKLOAD_IDS = tuple(item for item in WORKLOAD_IDS if item.startswith("gemm_"))
CONTROL_FOR = {
    workload_id: workload_id.replace("gemm_", "eager_", 1)
    for workload_id in GEMM_WORKLOAD_IDS
}


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _positive_number(value: object) -> bool:
    return _is_number(value) and float(value) > 0.0


def _nonnegative_number(value: object) -> bool:
    return _is_number(value) and float(value) >= 0.0


def _exact_keys(value: object, expected: set[str], path: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != expected:
        raise ValueError(f"{path} must have exactly keys {sorted(expected)}")
    return value


def _git_sha() -> str | None:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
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


def _set_threads(threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)


def _make_inputs(grid: int, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (19, grid, grid, grid)
    f = torch.randn(shape, dtype=torch.float64, generator=generator) * 0.01 + 0.1
    weight = torch.sigmoid(
        torch.randn((grid, grid, grid), dtype=torch.float64, generator=generator) * 0.35
    )
    cotangent = torch.randn(shape, dtype=torch.float64, generator=generator)
    weight_direction = torch.randn(
        (grid, grid, grid), dtype=torch.float64, generator=generator
    ) * 0.01
    return {
        "f": f,
        "tau": torch.tensor(TAU, dtype=torch.float64),
        "rates": {
            collision: torch.tensor(value, dtype=torch.float64)
            for collision, value in RATE_VALUES.items()
        },
        "weight": weight,
        "cotangent": cotangent,
        "weight_direction": weight_direction,
    }


def _workload_parts(workload_id: str) -> tuple[str, str, str]:
    try:
        implementation, collision, geometry = workload_id.split("_")
    except ValueError as exc:
        raise ValueError(f"unknown workload: {workload_id!r}") from exc
    if (
        implementation not in {"eager", "gemm"}
        or collision not in {"mrt", "cumulant"}
        or geometry not in {"periodic", "soft"}
    ):
        raise ValueError(f"unknown workload: {workload_id!r}")
    return implementation, collision, geometry


def _forward_output(
    workload_id: str,
    f: torch.Tensor,
    tau: torch.Tensor,
    rate: torch.Tensor,
    weight: torch.Tensor | None,
) -> torch.Tensor:
    implementation, collision, geometry = _workload_parts(workload_id)
    rates = {RATE_KEYS[collision]: rate}
    if implementation == "eager":
        if collision == "mrt":
            collide = lambda g, t: collide_mrt3d_fused(g, t, **rates)
        else:
            collide = lambda g, t: collide_cumulant_d3q19(g, t, **rates)
        if geometry == "soft":
            assert weight is not None
            return differentiable_step(f, tau, soft=WeightField(weight), collide=collide)
        return differentiable_step(f, tau, collide=collide)
    if geometry == "soft":
        assert weight is not None
        return differentiable_step_gemm(
            f, tau, weight=weight, collision=collision, collision_rates=rates
        )
    return differentiable_step_gemm(f, tau, collision=collision, collision_rates=rates)


def _loss(
    workload_id: str,
    f: torch.Tensor,
    tau: torch.Tensor,
    rate: torch.Tensor,
    weight: torch.Tensor | None,
    cotangent: torch.Tensor,
) -> torch.Tensor:
    return (_forward_output(workload_id, f, tau, rate, weight) * cotangent).sum()


def _leaves(
    inputs: dict[str, torch.Tensor], workload_id: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    _, collision, geometry = _workload_parts(workload_id)
    f = inputs["f"].clone().requires_grad_(True)
    tau = inputs["tau"].clone().requires_grad_(True)
    rate = inputs["rates"][collision].clone().requires_grad_(True)
    weight = inputs["weight"].clone().requires_grad_(True) if geometry == "soft" else None
    return f, tau, rate, weight


def _grad_inputs(
    f: torch.Tensor, tau: torch.Tensor, rate: torch.Tensor, weight: torch.Tensor | None
) -> tuple[torch.Tensor, ...]:
    return (f, tau, rate) if weight is None else (f, tau, rate, weight)


def _relative_max_error(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    denominator = reference.detach().abs().max().clamp_min(1e-30)
    return float((candidate.detach() - reference.detach()).abs().max() / denominator)


def _direction_rows(
    workload_id: str, inputs: dict[str, torch.Tensor], step: float, tolerance: float
) -> list[dict[str, object]]:
    _, _, geometry = _workload_parts(workload_id)
    f, tau, rate, weight = _leaves(inputs, workload_id)
    loss = _loss(workload_id, f, tau, rate, weight, inputs["cotangent"])
    grads = torch.autograd.grad(loss, _grad_inputs(f, tau, rate, weight))
    rows: list[dict[str, object]] = []
    for direction, ad in (("tau", float(grads[1].detach())), ("rate", float(grads[2].detach()))):
        with torch.no_grad():
            plus_tau = inputs["tau"] + (step if direction == "tau" else 0.0)
            minus_tau = inputs["tau"] - (step if direction == "tau" else 0.0)
            collision = _workload_parts(workload_id)[1]
            plus_rate = inputs["rates"][collision] + (step if direction == "rate" else 0.0)
            minus_rate = inputs["rates"][collision] - (step if direction == "rate" else 0.0)
            plus = _loss(
                workload_id, inputs["f"], plus_tau, plus_rate, inputs["weight"], inputs["cotangent"]
            )
            minus = _loss(
                workload_id, inputs["f"], minus_tau, minus_rate, inputs["weight"], inputs["cotangent"]
            )
            fd = float((plus - minus) / (2.0 * step))
        error = abs(ad - fd) / max(abs(ad), abs(fd), 1e-30)
        rows.append(
            {
                "direction": direction,
                "ad": ad,
                "fd": fd,
                "relative_error": error,
                "step": step,
                "tolerance": tolerance,
                "pass": error <= tolerance,
            }
        )
    if geometry == "soft":
        assert weight is not None
        ad = float((grads[3].detach() * inputs["weight_direction"]).sum())
        with torch.no_grad():
            collision = _workload_parts(workload_id)[1]
            plus = _loss(
                workload_id,
                inputs["f"],
                inputs["tau"],
                inputs["rates"][collision],
                inputs["weight"] + step * inputs["weight_direction"],
                inputs["cotangent"],
            )
            minus = _loss(
                workload_id,
                inputs["f"],
                inputs["tau"],
                inputs["rates"][collision],
                inputs["weight"] - step * inputs["weight_direction"],
                inputs["cotangent"],
            )
            fd = float((plus - minus) / (2.0 * step))
        error = abs(ad - fd) / max(abs(ad), abs(fd), 1e-30)
        rows.append(
            {
                "direction": "weight",
                "ad": ad,
                "fd": fd,
                "relative_error": error,
                "step": step,
                "tolerance": tolerance,
                "pass": error <= tolerance,
            }
        )
    return rows


def _correctness_row(
    workload_id: str, inputs: dict[str, torch.Tensor]
) -> dict[str, object]:
    implementation, collision, geometry = _workload_parts(workload_id)
    rate = inputs["rates"][collision]
    weight = inputs["weight"] if geometry == "soft" else None
    with torch.no_grad():
        output = _forward_output(workload_id, inputs["f"], inputs["tau"], rate, weight)
        perturbed = _forward_output(
            workload_id, inputs["f"], inputs["tau"], rate * 1.01, weight
        )
    negative_control = _relative_max_error(perturbed, output)
    row: dict[str, object] = {
        "workload_id": workload_id,
        "rate_key": RATE_KEYS[collision],
        "negative_control_relative_difference": negative_control,
        "negative_control_tolerance": NEGATIVE_CONTROL_TOLERANCE,
        "negative_control_pass": negative_control > NEGATIVE_CONTROL_TOLERANCE,
        "directions": _direction_rows(workload_id, inputs, FD_STEP, FD_TOLERANCE),
    }
    if implementation == "gemm":
        reference_id = CONTROL_FOR[workload_id]
        with torch.no_grad():
            reference = _forward_output(
                reference_id, inputs["f"], inputs["tau"], rate, weight
            )
        forward_error = _relative_max_error(output, reference)
        row.update(
            {
                "reference_id": reference_id,
                "forward_relative_max_error": forward_error,
                "forward_tolerance": FORWARD_TOLERANCE,
                "forward_pass": forward_error <= FORWARD_TOLERANCE,
            }
        )
    else:
        row.update({"reference_id": None, "forward_relative_max_error": None,
                    "forward_tolerance": None, "forward_pass": None})
    return row


def _timing_summary(samples: list[float]) -> dict[str, float]:
    return {
        "median_ms": float(statistics.median(samples)),
        "min_ms": float(min(samples)),
        "max_ms": float(max(samples)),
    }


def _measure_workload(
    workload_id: str, inputs: dict[str, torch.Tensor], repeats: int, warmup: int
) -> dict[str, object]:
    for _ in range(warmup):
        f, tau, rate, weight = _leaves(inputs, workload_id)
        loss = _loss(workload_id, f, tau, rate, weight, inputs["cotangent"])
        torch.autograd.grad(loss, _grad_inputs(f, tau, rate, weight))

    samples: dict[str, list[float]] = {phase: [] for phase in PHASES}
    for _ in range(repeats):
        f, tau, rate, weight = _leaves(inputs, workload_id)
        start = time.perf_counter_ns()
        loss = _loss(workload_id, f, tau, rate, weight, inputs["cotangent"])
        after_forward = time.perf_counter_ns()
        torch.autograd.grad(loss, _grad_inputs(f, tau, rate, weight))
        after_backward = time.perf_counter_ns()
        samples["forward"].append((after_forward - start) / 1e6)
        samples["backward"].append((after_backward - after_forward) / 1e6)
        samples["total"].append((after_backward - start) / 1e6)

    implementation, collision, geometry = _workload_parts(workload_id)
    cells = int(inputs["f"].numel() // 19)
    row: dict[str, object] = {
        "workload_id": workload_id,
        "implementation": implementation,
        "collision": collision,
        "geometry": geometry,
        "rate_key": RATE_KEYS[collision],
        "cells": cells,
        "samples_ms": samples,
        "control": None,
    }
    for phase in PHASES:
        summary = _timing_summary(samples[phase])
        row[f"{phase}_ms"] = summary
        row[f"{phase}_mlups"] = cells / (summary["median_ms"] / 1000.0) / 1e6
    row["backward_forward_ratio"] = float(
        row["backward_ms"]["median_ms"] / row["forward_ms"]["median_ms"]
    )
    return row


def _attach_controls(workloads: list[dict[str, Any]]) -> None:
    by_id = {str(row["workload_id"]): row for row in workloads}
    for workload_id in GEMM_WORKLOAD_IDS:
        row = by_id[workload_id]
        control_id = CONTROL_FOR[workload_id]
        control = by_id[control_id]
        item: dict[str, object] = {"control_workload_id": control_id}
        for phase in PHASES:
            candidate_ms = float(row[f"{phase}_ms"]["median_ms"])
            control_ms = float(control[f"{phase}_ms"]["median_ms"])
            item[f"{phase}_latency_ratio"] = candidate_ms / control_ms
            item[f"{phase}_speedup"] = control_ms / candidate_ms
        row["control"] = item


def _canonical_sha256(report: object) -> str:
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compare_to_baseline(
    candidate: dict[str, object], baseline: dict[str, object], max_ratio: float = 1.35
) -> dict[str, object]:
    """Compare medians only when configuration and environment are identical."""
    validate_report(candidate)
    validate_report(baseline)
    if not _positive_number(max_ratio) or float(max_ratio) <= 1.0:
        raise ValueError("max_ratio must be finite and greater than one")
    compatible = (
        candidate["config"] == baseline["config"]
        and candidate["environment"] == baseline["environment"]
    )
    result: dict[str, object] = {
        "baseline_sha256": _canonical_sha256(baseline),
        "max_allowed_ratio": float(max_ratio),
        "compatible": compatible,
        "reason": None if compatible else "baseline configuration or environment mismatch",
        "passed": False,
        "rows": [],
    }
    if not compatible:
        return result
    candidate_rows = {str(row["workload_id"]): row for row in candidate["workloads"]}
    baseline_rows = {str(row["workload_id"]): row for row in baseline["workloads"]}
    comparisons: list[dict[str, object]] = []
    for workload_id in WORKLOAD_IDS:
        for phase in PHASES:
            baseline_ms = float(baseline_rows[workload_id][f"{phase}_ms"]["median_ms"])
            candidate_ms = float(candidate_rows[workload_id][f"{phase}_ms"]["median_ms"])
            ratio = candidate_ms / baseline_ms
            comparisons.append(
                {
                    "workload_id": workload_id,
                    "phase": phase,
                    "baseline_median_ms": baseline_ms,
                    "candidate_median_ms": candidate_ms,
                    "ratio": ratio,
                    "passed": ratio <= float(max_ratio),
                }
            )
    result["rows"] = comparisons
    result["passed"] = all(bool(row["passed"]) for row in comparisons)
    return result


def _validate_timing(value: object, samples: list[float], path: str) -> None:
    timing = _exact_keys(value, {"median_ms", "min_ms", "max_ms"}, path)
    for key in ("median_ms", "min_ms", "max_ms"):
        if not _positive_number(timing[key]):
            raise ValueError(f"{path}.{key} must be finite and positive")
    if not (float(timing["min_ms"]) <= float(timing["median_ms"]) <= float(timing["max_ms"])):
        raise ValueError(f"{path} min/median/max ordering is invalid")
    expected_median = float(statistics.median(samples))
    if not math.isclose(float(timing["median_ms"]), expected_median, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(f"{path}.median_ms is inconsistent with samples")
    if float(timing["min_ms"]) != float(min(samples)) or float(timing["max_ms"]) != float(
        max(samples)
    ):
        raise ValueError(f"{path} min/max are inconsistent with samples")


def _validate_direction_rows(value: object, geometry: str, config: dict[str, Any], path: str) -> None:
    if type(value) is not list:
        raise ValueError(f"{path} must be a list")
    expected = ["tau", "rate"] if geometry == "periodic" else ["tau", "rate", "weight"]
    if [row.get("direction") for row in value if type(row) is dict] != expected:
        raise ValueError(f"{path} directions are invalid or duplicated")
    for index, row in enumerate(value):
        item = _exact_keys(
            row,
            {"direction", "ad", "fd", "relative_error", "step", "tolerance", "pass"},
            f"{path}[{index}]",
        )
        for key in ("ad", "fd"):
            if not _is_number(item[key]):
                raise ValueError(f"{path}[{index}].{key} must be finite")
        if not _nonnegative_number(item["relative_error"]):
            raise ValueError(f"{path}[{index}].relative_error must be finite and non-negative")
        if item["step"] != config["fd_step"] or item["tolerance"] != config["fd_tolerance"]:
            raise ValueError(f"{path}[{index}] FD settings do not match config")
        expected_pass = float(item["relative_error"]) <= float(config["fd_tolerance"])
        if item["pass"] is not expected_pass:
            raise ValueError(f"{path}[{index}].pass is inconsistent")


def _validate_regression(value: object, config: dict[str, Any]) -> None:
    if value is None:
        return
    regression = _exact_keys(
        value,
        {"baseline_sha256", "max_allowed_ratio", "compatible", "reason", "passed", "rows"},
        "regression",
    )
    digest = regression["baseline_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("regression.baseline_sha256 must be a SHA256 hex digest")
    if regression["max_allowed_ratio"] != config["max_regression_ratio"]:
        raise ValueError("regression max_allowed_ratio does not match config")
    if type(regression["compatible"]) is not bool or type(regression["passed"]) is not bool:
        raise ValueError("regression compatible/passed must be boolean")
    if type(regression["rows"]) is not list:
        raise ValueError("regression.rows must be a list")
    if regression["compatible"]:
        if regression["reason"] is not None:
            raise ValueError("compatible regression must have null reason")
        expected = {(workload, phase) for workload in WORKLOAD_IDS for phase in PHASES}
        seen: set[tuple[str, str]] = set()
        for index, row in enumerate(regression["rows"]):
            item = _exact_keys(
                row,
                {"workload_id", "phase", "baseline_median_ms", "candidate_median_ms", "ratio", "passed"},
                f"regression.rows[{index}]",
            )
            key = (item["workload_id"], item["phase"])
            if key not in expected or key in seen:
                raise ValueError("regression row workload/phase is invalid or duplicated")
            seen.add(key)
            for field in ("baseline_median_ms", "candidate_median_ms", "ratio"):
                if not _positive_number(item[field]):
                    raise ValueError(f"regression row {field} must be finite and positive")
            expected_ratio = float(item["candidate_median_ms"]) / float(item["baseline_median_ms"])
            if not math.isclose(float(item["ratio"]), expected_ratio, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError("regression row ratio is inconsistent")
            expected_pass = expected_ratio <= float(config["max_regression_ratio"])
            if item["passed"] is not expected_pass:
                raise ValueError("regression row passed flag is inconsistent")
        if seen != expected:
            raise ValueError("regression rows must cover every workload and phase")
        if regression["passed"] is not all(bool(row["passed"]) for row in regression["rows"]):
            raise ValueError("regression passed flag is inconsistent")
    else:
        if not isinstance(regression["reason"], str) or not regression["reason"]:
            raise ValueError("incompatible regression must have a reason")
        if regression["rows"] != [] or regression["passed"] is not False:
            raise ValueError("incompatible regression must be failed and empty")


def validate_report(report: object) -> None:
    """Validate structure, numeric finiteness, coverage and derived-field consistency."""
    top = _exact_keys(
        report,
        {
            "schema_version", "kind", "created_utc", "git_sha", "config", "environment",
            "summary", "workloads", "correctness", "regression",
        },
        "report",
    )
    if top["schema_version"] != SCHEMA_VERSION or top["kind"] != KIND:
        raise ValueError("schema_version or kind is invalid")
    if not isinstance(top["created_utc"], str) or not top["created_utc"]:
        raise ValueError("created_utc must be a non-empty string")
    if top["git_sha"] is not None and (
        not isinstance(top["git_sha"], str)
        or len(top["git_sha"]) != 40
        or any(c not in "0123456789abcdef" for c in top["git_sha"])
    ):
        raise ValueError("git_sha must be null or a 40-character lowercase hex digest")

    config = _exact_keys(
        top["config"],
        {
            "grid", "repeats", "warmup", "seed", "threads", "dtype", "tau", "rate_values",
            "fd_step", "fd_tolerance", "forward_tolerance", "negative_control_tolerance",
            "max_duration_s", "max_regression_ratio",
        },
        "config",
    )
    for key, minimum in (("grid", 4), ("repeats", 3), ("warmup", 0), ("seed", 0), ("threads", 1)):
        if not _is_int(config[key]) or int(config[key]) < minimum:
            raise ValueError(f"config.{key} is invalid")
    if config["dtype"] != "float64" or config["tau"] != TAU or config["rate_values"] != RATE_VALUES:
        raise ValueError("config numerical contract is invalid")
    for key in ("fd_step", "fd_tolerance", "forward_tolerance", "negative_control_tolerance"):
        if not _positive_number(config[key]):
            raise ValueError(f"config.{key} must be finite and positive")
    if config["fd_step"] != FD_STEP or config["fd_tolerance"] != FD_TOLERANCE:
        raise ValueError("config FD tolerances are invalid")
    if config["forward_tolerance"] != FORWARD_TOLERANCE:
        raise ValueError("config forward tolerance is invalid")
    if config["negative_control_tolerance"] != NEGATIVE_CONTROL_TOLERANCE:
        raise ValueError("config negative-control tolerance is invalid")
    if not _positive_number(config["max_duration_s"]):
        raise ValueError("config.max_duration_s must be finite and positive")
    if not _positive_number(config["max_regression_ratio"]) or float(config["max_regression_ratio"]) <= 1.0:
        raise ValueError("config.max_regression_ratio must be greater than one")

    environment = _exact_keys(
        top["environment"], {"machine_class", "device", "dtype", "torch", "python"}, "environment"
    )
    if environment["machine_class"] not in {"arm64", "x86-64", "other"}:
        raise ValueError("environment.machine_class is invalid")
    if environment["device"] != "cpu" or environment["dtype"] != "float64":
        raise ValueError("environment device/dtype is invalid")
    for key in ("torch", "python"):
        if not isinstance(environment[key], str) or not environment[key]:
            raise ValueError(f"environment.{key} must be a non-empty string")

    workloads = top["workloads"]
    if type(workloads) is not list or len(workloads) != len(WORKLOAD_IDS):
        raise ValueError("workloads must contain exactly eight rows")
    by_id: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(workloads):
        item = _exact_keys(
            row,
            {
                "workload_id", "implementation", "collision", "geometry", "rate_key", "cells",
                "forward_ms", "backward_ms", "total_ms", "forward_mlups", "backward_mlups",
                "total_mlups", "backward_forward_ratio", "samples_ms", "control",
            },
            f"workloads[{index}]",
        )
        workload_id = item["workload_id"]
        if workload_id not in WORKLOAD_IDS or workload_id in by_id:
            raise ValueError("workload id is invalid or duplicated")
        implementation, collision, geometry = _workload_parts(workload_id)
        if (item["implementation"], item["collision"], item["geometry"]) != (
            implementation, collision, geometry
        ):
            raise ValueError("workload parts are inconsistent with workload_id")
        if item["rate_key"] != RATE_KEYS[collision]:
            raise ValueError("workload rate_key is invalid")
        expected_cells = int(config["grid"]) ** 3
        if item["cells"] != expected_cells:
            raise ValueError("workload cells are inconsistent with grid")
        samples = _exact_keys(item["samples_ms"], set(PHASES), f"{workload_id}.samples_ms")
        for phase in PHASES:
            values = samples[phase]
            if type(values) is not list or len(values) != int(config["repeats"]):
                raise ValueError(f"{workload_id}.{phase} sample count is invalid")
            if any(not _positive_number(value) for value in values):
                raise ValueError(f"{workload_id}.{phase} samples must be finite and positive")
            _validate_timing(item[f"{phase}_ms"], values, f"{workload_id}.{phase}_ms")
            expected_mlups = expected_cells / (float(item[f"{phase}_ms"]["median_ms"]) / 1000.0) / 1e6
            if not _positive_number(item[f"{phase}_mlups"]) or not math.isclose(
                float(item[f"{phase}_mlups"]), expected_mlups, rel_tol=1e-12, abs_tol=0.0
            ):
                raise ValueError(f"{workload_id}.{phase}_mlups is inconsistent")
        expected_ratio = float(item["backward_ms"]["median_ms"]) / float(item["forward_ms"]["median_ms"])
        if not _positive_number(item["backward_forward_ratio"]) or not math.isclose(
            float(item["backward_forward_ratio"]), expected_ratio, rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError(f"{workload_id}.backward_forward_ratio is inconsistent")
        by_id[workload_id] = item
    if set(by_id) != set(WORKLOAD_IDS):
        raise ValueError("workload coverage is incomplete")

    for workload_id in GEMM_WORKLOAD_IDS:
        item = by_id[workload_id]
        control = _exact_keys(
            item["control"],
            {"control_workload_id", "forward_latency_ratio", "backward_latency_ratio",
             "total_latency_ratio", "forward_speedup", "backward_speedup", "total_speedup"},
            f"{workload_id}.control",
        )
        control_id = CONTROL_FOR[workload_id]
        if control["control_workload_id"] != control_id:
            raise ValueError("control workload id is invalid")
        for phase in PHASES:
            candidate_ms = float(item[f"{phase}_ms"]["median_ms"])
            control_ms = float(by_id[control_id][f"{phase}_ms"]["median_ms"])
            ratio = candidate_ms / control_ms
            speedup = control_ms / candidate_ms
            if not _positive_number(control[f"{phase}_latency_ratio"]) or not math.isclose(
                float(control[f"{phase}_latency_ratio"]), ratio, rel_tol=1e-12, abs_tol=0.0
            ):
                raise ValueError(f"{workload_id}.control {phase} ratio is inconsistent")
            if not _positive_number(control[f"{phase}_speedup"]) or not math.isclose(
                float(control[f"{phase}_speedup"]), speedup, rel_tol=1e-12, abs_tol=0.0
            ):
                raise ValueError(f"{workload_id}.control {phase} speedup is inconsistent")
    for workload_id in set(WORKLOAD_IDS) - set(GEMM_WORKLOAD_IDS):
        if by_id[workload_id]["control"] is not None:
            raise ValueError("eager workload control must be null")

    correctness = top["correctness"]
    if type(correctness) is not list or len(correctness) != len(WORKLOAD_IDS):
        raise ValueError("correctness must contain one row per workload")
    correctness_ids: set[str] = set()
    forward_errors: list[float] = []
    fd_errors: list[float] = []
    negative_controls: list[float] = []
    for index, row in enumerate(correctness):
        item = _exact_keys(
            row,
            {
                "workload_id", "reference_id", "rate_key", "forward_relative_max_error",
                "forward_tolerance", "forward_pass", "negative_control_relative_difference",
                "negative_control_tolerance", "negative_control_pass", "directions",
            },
            f"correctness[{index}]",
        )
        workload_id = item["workload_id"]
        if workload_id not in WORKLOAD_IDS or workload_id in correctness_ids:
            raise ValueError("correctness workload id is invalid or duplicated")
        correctness_ids.add(workload_id)
        implementation, collision, geometry = _workload_parts(workload_id)
        if item["rate_key"] != RATE_KEYS[collision]:
            raise ValueError("correctness rate_key is invalid")
        _validate_direction_rows(item["directions"], geometry, config, f"{workload_id}.directions")
        fd_errors.extend(float(direction["relative_error"]) for direction in item["directions"])
        negative = item["negative_control_relative_difference"]
        if not _nonnegative_number(negative):
            raise ValueError("negative control difference must be finite and non-negative")
        if item["negative_control_tolerance"] != config["negative_control_tolerance"]:
            raise ValueError("negative control tolerance does not match config")
        expected_negative = float(negative) > float(config["negative_control_tolerance"])
        if item["negative_control_pass"] is not expected_negative:
            raise ValueError("negative_control_pass is inconsistent")
        negative_controls.append(float(negative))
        if implementation == "gemm":
            if item["reference_id"] != CONTROL_FOR[workload_id]:
                raise ValueError("correctness reference id is invalid")
            error = item["forward_relative_max_error"]
            if not _nonnegative_number(error):
                raise ValueError("forward error must be finite and non-negative")
            if item["forward_tolerance"] != config["forward_tolerance"]:
                raise ValueError("forward tolerance does not match config")
            expected_pass = float(error) <= float(config["forward_tolerance"])
            if item["forward_pass"] is not expected_pass:
                raise ValueError("forward_pass is inconsistent")
            forward_errors.append(float(error))
        else:
            if any(item[key] is not None for key in (
                "reference_id", "forward_relative_max_error", "forward_tolerance", "forward_pass"
            )):
                raise ValueError("eager correctness forward-parity fields must be null")
    if correctness_ids != set(WORKLOAD_IDS):
        raise ValueError("correctness coverage is incomplete")

    summary = _exact_keys(
        top["summary"],
        {
            "workload_count", "gemm_workload_count", "duration_s", "duration_within_budget",
            "all_correctness_passed", "max_forward_relative_error",
            "max_directional_fd_relative_error", "min_negative_control_relative_difference",
            "all_gates_passed",
        },
        "summary",
    )
    if summary["workload_count"] != len(WORKLOAD_IDS) or summary["gemm_workload_count"] != len(GEMM_WORKLOAD_IDS):
        raise ValueError("summary workload counts are invalid")
    if not _positive_number(summary["duration_s"]):
        raise ValueError("summary.duration_s must be finite and positive")
    expected_budget = float(summary["duration_s"]) <= float(config["max_duration_s"])
    if summary["duration_within_budget"] is not expected_budget:
        raise ValueError("summary.duration_within_budget is inconsistent")
    expected_correctness = all(
        bool(row["negative_control_pass"])
        and all(bool(direction["pass"]) for direction in row["directions"])
        and (row["forward_pass"] is not False)
        for row in correctness
    )
    if summary["all_correctness_passed"] is not expected_correctness:
        raise ValueError("summary.all_correctness_passed is inconsistent")
    expected_values = {
        "max_forward_relative_error": max(forward_errors),
        "max_directional_fd_relative_error": max(fd_errors),
        "min_negative_control_relative_difference": min(negative_controls),
    }
    for key, expected in expected_values.items():
        if not _nonnegative_number(summary[key]) or not math.isclose(
            float(summary[key]), expected, rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError(f"summary.{key} is inconsistent")
    regression = top["regression"]
    _validate_regression(regression, config)
    regression_pass = True if regression is None else bool(regression["passed"])
    expected_gates = bool(expected_budget and expected_correctness and regression_pass)
    if summary["all_gates_passed"] is not expected_gates:
        raise ValueError("summary.all_gates_passed is inconsistent")


def run_benchmark(
    *,
    grid: int = DEFAULT_GRID,
    repeats: int = DEFAULT_REPEATS,
    warmup: int = DEFAULT_WARMUP,
    seed: int = DEFAULT_SEED,
    threads: int = 1,
    git_sha: str | None = None,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
    max_regression_ratio: float = DEFAULT_MAX_REGRESSION_RATIO,
    baseline: dict[str, object] | None = None,
) -> dict[str, object]:
    for key, value, minimum in (
        ("grid", grid, 4), ("repeats", repeats, 3), ("warmup", warmup, 0),
        ("seed", seed, 0), ("threads", threads, 1),
    ):
        if not _is_int(value) or int(value) < minimum:
            raise ValueError(f"{key} is invalid")
    if not _positive_number(max_duration_s):
        raise ValueError("max_duration_s must be finite and positive")
    if not _positive_number(max_regression_ratio) or float(max_regression_ratio) <= 1.0:
        raise ValueError("max_regression_ratio must be greater than one")
    if git_sha is not None and (
        not isinstance(git_sha, str) or len(git_sha) != 40
        or any(c not in "0123456789abcdef" for c in git_sha)
    ):
        raise ValueError("git_sha must be null or a 40-character lowercase hex digest")
    if baseline is not None:
        validate_report(baseline)
    _set_threads(threads)
    inputs = _make_inputs(grid, seed)
    start = time.perf_counter()
    workloads = [_measure_workload(item, inputs, repeats, warmup) for item in WORKLOAD_IDS]
    _attach_controls(workloads)
    correctness = [_correctness_row(item, inputs) for item in WORKLOAD_IDS]
    duration_s = time.perf_counter() - start
    all_correctness = all(
        bool(row["negative_control_pass"])
        and all(bool(direction["pass"]) for direction in row["directions"])
        and (row["forward_pass"] is not False)
        for row in correctness
    )
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "config": {
            "grid": grid,
            "repeats": repeats,
            "warmup": warmup,
            "seed": seed,
            "threads": threads,
            "dtype": "float64",
            "tau": TAU,
            "rate_values": RATE_VALUES,
            "fd_step": FD_STEP,
            "fd_tolerance": FD_TOLERANCE,
            "forward_tolerance": FORWARD_TOLERANCE,
            "negative_control_tolerance": NEGATIVE_CONTROL_TOLERANCE,
            "max_duration_s": float(max_duration_s),
            "max_regression_ratio": float(max_regression_ratio),
        },
        "environment": {
            "machine_class": _machine_class(),
            "device": "cpu",
            "dtype": "float64",
            "torch": str(torch.__version__),
            "python": platform.python_version(),
        },
        "summary": {
            "workload_count": len(WORKLOAD_IDS),
            "gemm_workload_count": len(GEMM_WORKLOAD_IDS),
            "duration_s": duration_s,
            "duration_within_budget": duration_s <= float(max_duration_s),
            "all_correctness_passed": all_correctness,
            "max_forward_relative_error": max(
                float(row["forward_relative_max_error"])
                for row in correctness if row["forward_relative_max_error"] is not None
            ),
            "max_directional_fd_relative_error": max(
                float(direction["relative_error"])
                for row in correctness for direction in row["directions"]
            ),
            "min_negative_control_relative_difference": min(
                float(row["negative_control_relative_difference"]) for row in correctness
            ),
            "all_gates_passed": bool(duration_s <= float(max_duration_s) and all_correctness),
        },
        "workloads": workloads,
        "correctness": correctness,
        "regression": None,
    }
    if baseline is not None:
        report["regression"] = compare_to_baseline(
            report, baseline, max_ratio=max_regression_ratio
        )
        report["summary"]["all_gates_passed"] = bool(
            report["summary"]["all_gates_passed"] and report["regression"]["passed"]
        )
    validate_report(report)
    return report


def render_markdown(report: dict[str, object]) -> str:
    validate_report(report)
    summary = report["summary"]
    lines = [
        f"# {SCHEMA_VERSION}",
        "",
        f"- duration_s: {float(summary['duration_s']):.6f}",
        f"- duration_within_budget: {summary['duration_within_budget']}",
        f"- all_correctness_passed: {summary['all_correctness_passed']}",
        f"- max_forward_relative_error: {float(summary['max_forward_relative_error']):.3e}",
        f"- max_directional_fd_relative_error: {float(summary['max_directional_fd_relative_error']):.3e}",
        f"- min_negative_control_relative_difference: {float(summary['min_negative_control_relative_difference']):.3e}",
        "",
        "| workload | forward ms | backward ms | total ms | total MLUPS | backward/forward | total latency vs eager |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["workloads"]:
        control = row["control"]
        ratio = "1.000" if control is None else f"{float(control['total_latency_ratio']):.3f}"
        lines.append(
            "| {workload_id} | {forward:.3f} | {backward:.3f} | {total:.3f} | {mlups:.3f} | {bf:.3f} | {ratio} |".format(
                workload_id=row["workload_id"],
                forward=float(row["forward_ms"]["median_ms"]),
                backward=float(row["backward_ms"]["median_ms"]),
                total=float(row["total_ms"]["median_ms"]),
                mlups=float(row["total_mlups"]),
                bf=float(row["backward_forward_ratio"]),
                ratio=ratio,
            )
        )
    lines.extend(["", "## Directional derivative gates", "", "| workload | direction | AD | FD | relative error | pass |", "|---|---|---:|---:|---:|---|"])
    for row in report["correctness"]:
        for direction in row["directions"]:
            lines.append(
                f"| {row['workload_id']} | {direction['direction']} | {float(direction['ad']):.9e} | {float(direction['fd']):.9e} | {float(direction['relative_error']):.3e} | {direction['pass']} |"
            )
    regression = report["regression"]
    if regression is not None:
        lines.extend([
            "", "## Baseline regression", "",
            f"- compatible: {regression['compatible']}",
            f"- max_allowed_ratio: {regression['max_allowed_ratio']}",
            f"- passed: {regression['passed']}",
        ])
        if regression["rows"]:
            worst = max(regression["rows"], key=lambda row: float(row["ratio"]))
            lines.append(f"- worst row: {worst['workload_id']}/{worst['phase']} = {float(worst['ratio']):.6f}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--grid", type=int, default=DEFAULT_GRID)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--git-sha", default=None)
    parser.add_argument("--max-duration", type=float, default=DEFAULT_MAX_DURATION_S)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--max-regression-ratio", type=float, default=DEFAULT_MAX_REGRESSION_RATIO)
    args = parser.parse_args(argv)
    baseline = None
    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        validate_report(baseline)
    report = run_benchmark(
        grid=args.grid, repeats=args.repeats, warmup=args.warmup, seed=args.seed,
        threads=args.threads, git_sha=args.git_sha or _git_sha(),
        max_duration_s=args.max_duration, max_regression_ratio=args.max_regression_ratio,
        baseline=baseline,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({
        "out": str(args.out), "workloads": report["summary"]["workload_count"],
        "duration_s": report["summary"]["duration_s"],
        "all_gates_passed": report["summary"]["all_gates_passed"],
        "regression_passed": None if report["regression"] is None else report["regression"]["passed"],
    }, allow_nan=False))
    return 0 if report["summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
