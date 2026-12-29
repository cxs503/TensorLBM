#!/usr/bin/env python3
"""CI-friendly forward/backward micro benchmark for the differentiable D3Q19 step.

The benchmark compares the eager autograd step with the GEMM split and packed
forms on identical FP64 periodic and soft-solid inputs. Forward timing includes
autograd graph construction and the scalar objective; backward timing starts
only after that graph exists. Every GEMM arm is gated against the eager forward
and a central finite-difference directional derivative. An optional baseline
adds a same-configuration regression gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.suboff_ad import WeightField

SCHEMA_VERSION = "tensorlbm.adapp.t13.ad_step_micro.v1"
KIND = "differentiable_d3q19_step_micro"
DEFAULT_GRID = 12
DEFAULT_REPEATS = 5
DEFAULT_WARMUP = 1
DEFAULT_SEED = 20261229
DEFAULT_MAX_DURATION_S = 10.0
DEFAULT_MAX_REGRESSION_RATIO = 1.35
FORWARD_TOLERANCE = 1e-12
FD_TOLERANCE = 1e-6
FD_STEP = 1e-6

WORKLOAD_IDS = (
    "eager_periodic",
    "eager_soft",
    "gemm_split_periodic",
    "gemm_split_soft",
    "gemm_packed_periodic",
    "gemm_packed_soft",
)
GEMM_WORKLOAD_IDS = tuple(item for item in WORKLOAD_IDS if item.startswith("gemm_"))
CONTROL_FOR = {
    "gemm_split_periodic": "eager_periodic",
    "gemm_split_soft": "eager_soft",
    "gemm_packed_periodic": "eager_periodic",
    "gemm_packed_soft": "eager_soft",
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
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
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


def _peak_rss_mb() -> float | None:
    try:
        peak_kib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (AttributeError, OSError, ValueError):
        return None
    return peak_kib / 1024.0 if peak_kib > 0.0 else None


def _set_threads(threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)


def _make_inputs(grid: int, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (19, grid, grid, grid)
    f = torch.randn(shape, dtype=torch.float64, generator=generator) * 0.01 + 0.1
    tau = torch.tensor(0.9, dtype=torch.float64)
    weight = torch.sigmoid(
        torch.randn((grid, grid, grid), dtype=torch.float64, generator=generator) * 0.35
    )
    cotangent = torch.randn(shape, dtype=torch.float64, generator=generator)
    weight_direction = torch.randn(
        (grid, grid, grid), dtype=torch.float64, generator=generator
    )
    return {
        "f": f,
        "tau": tau,
        "weight": weight,
        "cotangent": cotangent,
        "weight_direction": weight_direction,
    }


def _workload_parts(workload_id: str) -> tuple[str, str, str | None]:
    if workload_id == "eager_periodic":
        return "eager", "periodic", None
    if workload_id == "eager_soft":
        return "eager", "soft", None
    if workload_id == "gemm_split_periodic":
        return "gemm", "periodic", "split"
    if workload_id == "gemm_split_soft":
        return "gemm", "soft", "split"
    if workload_id == "gemm_packed_periodic":
        return "gemm", "periodic", "packed"
    if workload_id == "gemm_packed_soft":
        return "gemm", "soft", "packed"
    raise ValueError(f"unknown workload: {workload_id!r}")


def _forward_loss(
    workload_id: str,
    f: torch.Tensor,
    tau: torch.Tensor,
    weight: torch.Tensor | None,
    cotangent: torch.Tensor,
) -> torch.Tensor:
    implementation, geometry, form = _workload_parts(workload_id)
    if implementation == "eager":
        if geometry == "soft":
            assert weight is not None
            out = differentiable_step(f, tau, soft=WeightField(weight))
        else:
            out = differentiable_step(f, tau)
    else:
        if geometry == "soft":
            assert weight is not None
            out = differentiable_step_gemm(f, tau, weight=weight, form=form)
        else:
            out = differentiable_step_gemm(f, tau, form=form)
    return (out * cotangent).sum()


def _leaves(
    inputs: dict[str, torch.Tensor], geometry: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    f = inputs["f"].clone().requires_grad_(True)
    tau = inputs["tau"].clone().requires_grad_(True)
    weight = inputs["weight"].clone().requires_grad_(True) if geometry == "soft" else None
    return f, tau, weight


def _grad_inputs(
    f: torch.Tensor, tau: torch.Tensor, weight: torch.Tensor | None
) -> tuple[torch.Tensor, ...]:
    return (f, tau) if weight is None else (f, tau, weight)


def _relative_max_error(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    denominator = reference.detach().abs().max().clamp_min(1e-30)
    return float((candidate.detach() - reference.detach()).abs().max() / denominator)


def _forward_output(
    workload_id: str,
    f: torch.Tensor,
    tau: torch.Tensor,
    weight: torch.Tensor | None,
) -> torch.Tensor:
    implementation, geometry, form = _workload_parts(workload_id)
    if implementation == "eager":
        if geometry == "soft":
            assert weight is not None
            return differentiable_step(f, tau, soft=WeightField(weight))
        return differentiable_step(f, tau)
    if geometry == "soft":
        assert weight is not None
        return differentiable_step_gemm(f, tau, weight=weight, form=form)
    return differentiable_step_gemm(f, tau, form=form)


def _directional_fd(
    workload_id: str,
    inputs: dict[str, torch.Tensor],
    *,
    step: float,
) -> tuple[float, float, float]:
    """Return AD directional derivative, central FD, and relative error."""
    _, geometry, _ = _workload_parts(workload_id)
    f, tau, weight = _leaves(inputs, geometry)
    loss = _forward_loss(workload_id, f, tau, weight, inputs["cotangent"])
    grads = torch.autograd.grad(loss, _grad_inputs(f, tau, weight))
    ad = float(grads[1].detach())
    if geometry == "soft":
        assert weight is not None
        ad += float((grads[2].detach() * inputs["weight_direction"]).sum())

    with torch.no_grad():
        plus_tau = inputs["tau"] + step
        minus_tau = inputs["tau"] - step
        if geometry == "soft":
            plus_weight = inputs["weight"] + step * inputs["weight_direction"]
            minus_weight = inputs["weight"] - step * inputs["weight_direction"]
            plus = _forward_loss(
                workload_id,
                inputs["f"],
                plus_tau,
                plus_weight,
                inputs["cotangent"],
            )
            minus = _forward_loss(
                workload_id,
                inputs["f"],
                minus_tau,
                minus_weight,
                inputs["cotangent"],
            )
        else:
            plus = _forward_loss(
                workload_id, inputs["f"], plus_tau, None, inputs["cotangent"]
            )
            minus = _forward_loss(
                workload_id, inputs["f"], minus_tau, None, inputs["cotangent"]
            )
        fd = float((plus - minus) / (2.0 * step))
    denominator = max(abs(ad), abs(fd), 1e-30)
    return ad, fd, abs(ad - fd) / denominator


def _correctness_row(
    workload_id: str, inputs: dict[str, torch.Tensor]
) -> dict[str, object]:
    implementation, geometry, _ = _workload_parts(workload_id)
    if implementation != "gemm":
        raise ValueError("correctness rows are only defined for GEMM workloads")
    reference_id = CONTROL_FOR[workload_id]
    weight = inputs["weight"] if geometry == "soft" else None
    with torch.no_grad():
        reference = _forward_output(reference_id, inputs["f"], inputs["tau"], weight)
        candidate = _forward_output(workload_id, inputs["f"], inputs["tau"], weight)
        perturbed = _forward_output(
            workload_id, inputs["f"], inputs["tau"] * 1.01, weight
        )
    forward_error = _relative_max_error(candidate, reference)
    negative_control = _relative_max_error(perturbed, reference)
    ad, fd, fd_error = _directional_fd(workload_id, inputs, step=FD_STEP)
    return {
        "workload_id": workload_id,
        "reference_id": reference_id,
        "forward_relative_max_error": forward_error,
        "forward_tolerance": FORWARD_TOLERANCE,
        "forward_pass": forward_error <= FORWARD_TOLERANCE,
        "directional_ad": ad,
        "directional_fd": fd,
        "directional_relative_error": fd_error,
        "fd_step": FD_STEP,
        "fd_tolerance": FD_TOLERANCE,
        "fd_pass": fd_error <= FD_TOLERANCE,
        "negative_control_relative_difference": negative_control,
        "negative_control_pass": negative_control > FORWARD_TOLERANCE,
    }


def _timing_summary(samples: list[float]) -> dict[str, float]:
    return {
        "median_ms": float(statistics.median(samples)),
        "min_ms": float(min(samples)),
        "max_ms": float(max(samples)),
    }


def _measure_workload(
    workload_id: str,
    inputs: dict[str, torch.Tensor],
    *,
    repeats: int,
    warmup: int,
) -> dict[str, object]:
    _, geometry, _ = _workload_parts(workload_id)
    for _ in range(warmup):
        f, tau, weight = _leaves(inputs, geometry)
        loss = _forward_loss(workload_id, f, tau, weight, inputs["cotangent"])
        torch.autograd.grad(loss, _grad_inputs(f, tau, weight))

    forward_samples: list[float] = []
    backward_samples: list[float] = []
    total_samples: list[float] = []
    for _ in range(repeats):
        f, tau, weight = _leaves(inputs, geometry)
        start = time.perf_counter_ns()
        loss = _forward_loss(workload_id, f, tau, weight, inputs["cotangent"])
        after_forward = time.perf_counter_ns()
        torch.autograd.grad(loss, _grad_inputs(f, tau, weight))
        after_backward = time.perf_counter_ns()
        forward_samples.append((after_forward - start) / 1e6)
        backward_samples.append((after_backward - after_forward) / 1e6)
        total_samples.append((after_backward - start) / 1e6)

    forward = _timing_summary(forward_samples)
    backward = _timing_summary(backward_samples)
    total = _timing_summary(total_samples)
    cells = int(inputs["f"].numel() // 19)
    return {
        "workload_id": workload_id,
        "implementation": _workload_parts(workload_id)[0],
        "geometry": geometry,
        "form": _workload_parts(workload_id)[2],
        "cells": cells,
        "forward_ms": forward,
        "backward_ms": backward,
        "total_ms": total,
        "forward_mlups": cells / (forward["median_ms"] / 1000.0) / 1e6,
        "backward_mlups": cells / (backward["median_ms"] / 1000.0) / 1e6,
        "total_mlups": cells / (total["median_ms"] / 1000.0) / 1e6,
        "backward_forward_ratio": backward["median_ms"] / forward["median_ms"],
        "samples_ms": {
            "forward": forward_samples,
            "backward": backward_samples,
            "total": total_samples,
        },
        "control": None,
    }


def _attach_controls(workloads: list[dict[str, object]]) -> None:
    by_id = {str(row["workload_id"]): row for row in workloads}
    for row in workloads:
        workload_id = str(row["workload_id"])
        if workload_id not in CONTROL_FOR:
            continue
        control = by_id[CONTROL_FOR[workload_id]]
        ratios: dict[str, float] = {}
        speedups: dict[str, float] = {}
        for phase in ("forward", "backward", "total"):
            candidate_ms = float(row[f"{phase}_ms"]["median_ms"])
            control_ms = float(control[f"{phase}_ms"]["median_ms"])
            ratios[f"{phase}_latency_ratio"] = candidate_ms / control_ms
            speedups[f"{phase}_speedup"] = control_ms / candidate_ms
        row["control"] = {
            "control_workload_id": CONTROL_FOR[workload_id],
            **ratios,
            **speedups,
        }


def _canonical_sha256(report: dict[str, object]) -> str:
    payload = json.dumps(
        report, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compare_to_baseline(
    candidate: dict[str, object],
    baseline: dict[str, object],
    *,
    max_ratio: float,
) -> dict[str, object]:
    """Compare same-configuration median latencies and return a strict gate."""
    validate_report(candidate)
    validate_report(baseline)
    if not _positive_number(max_ratio) or float(max_ratio) <= 1.0:
        raise ValueError("max_ratio must be finite and greater than one")
    candidate_config = candidate["config"]
    baseline_config = baseline["config"]
    candidate_env = candidate["environment"]
    baseline_env = baseline["environment"]
    compatible = (
        candidate_config == baseline_config
        and candidate_env["machine_class"] == baseline_env["machine_class"]
        and candidate_env["device"] == baseline_env["device"]
        and candidate_env["dtype"] == baseline_env["dtype"]
        and candidate_env["torch"] == baseline_env["torch"]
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
        for phase in ("forward", "backward", "total"):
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
    if not (
        float(timing["min_ms"])
        <= float(timing["median_ms"])
        <= float(timing["max_ms"])
    ):
        raise ValueError(f"{path} min/median/max ordering is invalid")
    expected_median = float(statistics.median(samples))
    if not math.isclose(
        float(timing["median_ms"]), expected_median, rel_tol=1e-12, abs_tol=0.0
    ):
        raise ValueError(f"{path}.median_ms is inconsistent with samples")
    if float(timing["min_ms"]) != float(min(samples)) or float(timing["max_ms"]) != float(
        max(samples)
    ):
        raise ValueError(f"{path} min/max are inconsistent with samples")


def _validate_regression(value: object) -> None:
    if value is None:
        return
    regression = _exact_keys(
        value,
        {
            "baseline_sha256",
            "max_allowed_ratio",
            "compatible",
            "reason",
            "passed",
            "rows",
        },
        "regression",
    )
    if not isinstance(regression["baseline_sha256"], str) or len(
        regression["baseline_sha256"]
    ) != 64 or any(c not in "0123456789abcdef" for c in regression["baseline_sha256"]):
        raise ValueError("regression.baseline_sha256 must be a SHA256 hex digest")
    if not _positive_number(regression["max_allowed_ratio"]) or float(
        regression["max_allowed_ratio"]
    ) <= 1.0:
        raise ValueError("regression.max_allowed_ratio must be greater than one")
    if type(regression["compatible"]) is not bool or type(regression["passed"]) is not bool:
        raise ValueError("regression compatible/passed must be boolean")
    if type(regression["rows"]) is not list:
        raise ValueError("regression.rows must be a list")
    if regression["compatible"]:
        if regression["reason"] is not None:
            raise ValueError("compatible regression must have null reason")
        expected = {(workload, phase) for workload in WORKLOAD_IDS for phase in ("forward", "backward", "total")}
        seen: set[tuple[str, str]] = set()
        for index, row in enumerate(regression["rows"]):
            item = _exact_keys(
                row,
                {
                    "workload_id",
                    "phase",
                    "baseline_median_ms",
                    "candidate_median_ms",
                    "ratio",
                    "passed",
                },
                f"regression.rows[{index}]",
            )
            key = (item["workload_id"], item["phase"])
            if key not in expected or key in seen:
                raise ValueError("regression row workload/phase is invalid or duplicated")
            seen.add(key)
            for field in ("baseline_median_ms", "candidate_median_ms", "ratio"):
                if not _positive_number(item[field]):
                    raise ValueError(f"regression row {field} must be finite and positive")
            expected_ratio = float(item["candidate_median_ms"]) / float(
                item["baseline_median_ms"]
            )
            if not math.isclose(
                float(item["ratio"]), expected_ratio, rel_tol=1e-12, abs_tol=0.0
            ):
                raise ValueError("regression row ratio is inconsistent")
            expected_pass = expected_ratio <= float(regression["max_allowed_ratio"])
            if item["passed"] is not expected_pass:
                raise ValueError("regression row passed flag is inconsistent")
        if seen != expected:
            raise ValueError("regression rows must cover every workload and phase")
        if regression["passed"] is not all(bool(row["passed"]) for row in regression["rows"]):
            raise ValueError("regression.passed is inconsistent")
    else:
        if not isinstance(regression["reason"], str) or not regression["reason"]:
            raise ValueError("incompatible regression requires a reason")
        if regression["rows"] or regression["passed"]:
            raise ValueError("incompatible regression must have no rows and passed=false")


def validate_report(report: object) -> None:
    """Validate structure, raw-sample consistency, and all derived evidence."""
    top = _exact_keys(
        report,
        {
            "schema_version",
            "kind",
            "git_sha",
            "created_utc",
            "config",
            "environment",
            "summary",
            "workloads",
            "correctness",
            "regression",
        },
        "report",
    )
    if top["schema_version"] != SCHEMA_VERSION or top["kind"] != KIND:
        raise ValueError("unexpected schema_version or kind")
    if top["git_sha"] is not None and (
        not isinstance(top["git_sha"], str)
        or len(top["git_sha"]) != 40
        or any(c not in "0123456789abcdef" for c in top["git_sha"])
    ):
        raise ValueError("git_sha must be null or a 40-character lowercase hex digest")
    if not isinstance(top["created_utc"], str) or not top["created_utc"]:
        raise ValueError("created_utc must be a non-empty string")

    config = _exact_keys(
        top["config"],
        {
            "grid",
            "cells",
            "repeats",
            "warmup",
            "seed",
            "threads",
            "max_duration_s",
            "max_regression_ratio",
            "forward_tolerance",
            "fd_step",
            "fd_tolerance",
        },
        "config",
    )
    if not _is_int(config["grid"]) or int(config["grid"]) < 2:
        raise ValueError("config.grid must be an integer >= 2")
    if not _is_int(config["cells"]) or int(config["cells"]) != int(config["grid"]) ** 3:
        raise ValueError("config.cells must equal grid**3")
    if not _is_int(config["repeats"]) or int(config["repeats"]) < 3:
        raise ValueError("config.repeats must be an integer >= 3")
    if not _is_int(config["warmup"]) or int(config["warmup"]) < 0:
        raise ValueError("config.warmup must be a non-negative integer")
    if not _is_int(config["seed"]):
        raise ValueError("config.seed must be an integer")
    if not _is_int(config["threads"]) or int(config["threads"]) < 1:
        raise ValueError("config.threads must be a positive integer")
    for key in ("max_duration_s", "max_regression_ratio", "forward_tolerance", "fd_step", "fd_tolerance"):
        if not _positive_number(config[key]):
            raise ValueError(f"config.{key} must be finite and positive")
    if float(config["max_regression_ratio"]) <= 1.0:
        raise ValueError("config.max_regression_ratio must be greater than one")

    environment = _exact_keys(
        top["environment"],
        {"python", "torch", "machine_class", "device", "dtype"},
        "environment",
    )
    for key in ("python", "torch"):
        if not isinstance(environment[key], str) or not environment[key]:
            raise ValueError(f"environment.{key} must be a non-empty string")
    if environment["machine_class"] not in {"arm64", "x86-64", "other"}:
        raise ValueError("environment.machine_class is invalid")
    if environment["device"] != "cpu" or environment["dtype"] != "float64":
        raise ValueError("this benchmark contract requires CPU float64")

    workloads = top["workloads"]
    if type(workloads) is not list or len(workloads) != len(WORKLOAD_IDS):
        raise ValueError("workloads must contain the six fixed arms")
    by_id: dict[str, dict[str, object]] = {}
    for index, row in enumerate(workloads):
        item = _exact_keys(
            row,
            {
                "workload_id",
                "implementation",
                "geometry",
                "form",
                "cells",
                "forward_ms",
                "backward_ms",
                "total_ms",
                "forward_mlups",
                "backward_mlups",
                "total_mlups",
                "backward_forward_ratio",
                "samples_ms",
                "control",
            },
            f"workloads[{index}]",
        )
        workload_id = item["workload_id"]
        if workload_id not in WORKLOAD_IDS or workload_id in by_id:
            raise ValueError("workload id is invalid or duplicated")
        implementation, geometry, form = _workload_parts(str(workload_id))
        if (
            item["implementation"] != implementation
            or item["geometry"] != geometry
            or item["form"] != form
        ):
            raise ValueError("workload metadata is inconsistent with its id")
        if item["cells"] != config["cells"]:
            raise ValueError("workload cells do not match config.cells")
        samples = _exact_keys(
            item["samples_ms"], {"forward", "backward", "total"}, f"{workload_id}.samples_ms"
        )
        for phase in ("forward", "backward", "total"):
            values = samples[phase]
            if type(values) is not list or len(values) != config["repeats"]:
                raise ValueError(f"{workload_id}.{phase} sample count mismatch")
            if not all(_positive_number(value) for value in values):
                raise ValueError(f"{workload_id}.{phase} samples must be finite and positive")
            _validate_timing(item[f"{phase}_ms"], values, f"{workload_id}.{phase}_ms")
        for forward, backward, total in zip(
            samples["forward"], samples["backward"], samples["total"], strict=True
        ):
            if not math.isclose(
                float(total), float(forward) + float(backward), rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError(f"{workload_id} total sample must equal forward + backward")
        for phase in ("forward", "backward", "total"):
            expected_mlups = float(config["cells"]) / (
                float(item[f"{phase}_ms"]["median_ms"]) / 1000.0
            ) / 1e6
            if not _positive_number(item[f"{phase}_mlups"]) or not math.isclose(
                float(item[f"{phase}_mlups"]), expected_mlups, rel_tol=1e-12, abs_tol=0.0
            ):
                raise ValueError(f"{workload_id}.{phase}_mlups is inconsistent")
        expected_ratio = float(item["backward_ms"]["median_ms"]) / float(
            item["forward_ms"]["median_ms"]
        )
        if not _positive_number(item["backward_forward_ratio"]) or not math.isclose(
            float(item["backward_forward_ratio"]), expected_ratio, rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError(f"{workload_id}.backward_forward_ratio is inconsistent")
        by_id[str(workload_id)] = item

    for workload_id, row in by_id.items():
        control = row["control"]
        if workload_id not in CONTROL_FOR:
            if control is not None:
                raise ValueError("eager workloads must have null control")
            continue
        control_id = CONTROL_FOR[workload_id]
        item = _exact_keys(
            control,
            {
                "control_workload_id",
                "forward_latency_ratio",
                "backward_latency_ratio",
                "total_latency_ratio",
                "forward_speedup",
                "backward_speedup",
                "total_speedup",
            },
            f"{workload_id}.control",
        )
        if item["control_workload_id"] != control_id:
            raise ValueError("control workload id is invalid")
        for phase in ("forward", "backward", "total"):
            candidate_ms = float(row[f"{phase}_ms"]["median_ms"])
            control_ms = float(by_id[control_id][f"{phase}_ms"]["median_ms"])
            ratio = candidate_ms / control_ms
            speedup = control_ms / candidate_ms
            if not _positive_number(item[f"{phase}_latency_ratio"]) or not math.isclose(
                float(item[f"{phase}_latency_ratio"]), ratio, rel_tol=1e-12, abs_tol=0.0
            ):
                raise ValueError(f"{workload_id}.control {phase} ratio is inconsistent")
            if not _positive_number(item[f"{phase}_speedup"]) or not math.isclose(
                float(item[f"{phase}_speedup"]), speedup, rel_tol=1e-12, abs_tol=0.0
            ):
                raise ValueError(f"{workload_id}.control {phase} speedup is inconsistent")

    correctness = top["correctness"]
    if type(correctness) is not list or len(correctness) != len(GEMM_WORKLOAD_IDS):
        raise ValueError("correctness must contain one row per GEMM arm")
    correctness_ids: list[str] = []
    for index, row in enumerate(correctness):
        item = _exact_keys(
            row,
            {
                "workload_id",
                "reference_id",
                "forward_relative_max_error",
                "forward_tolerance",
                "forward_pass",
                "directional_ad",
                "directional_fd",
                "directional_relative_error",
                "fd_step",
                "fd_tolerance",
                "fd_pass",
                "negative_control_relative_difference",
                "negative_control_pass",
            },
            f"correctness[{index}]",
        )
        workload_id = item["workload_id"]
        if workload_id not in GEMM_WORKLOAD_IDS or workload_id in correctness_ids:
            raise ValueError("correctness workload id is invalid or duplicated")
        correctness_ids.append(str(workload_id))
        if item["reference_id"] != CONTROL_FOR[str(workload_id)]:
            raise ValueError("correctness reference id is invalid")
        if item["forward_tolerance"] != config["forward_tolerance"]:
            raise ValueError("correctness forward tolerance does not match config")
        if item["fd_step"] != config["fd_step"] or item["fd_tolerance"] != config["fd_tolerance"]:
            raise ValueError("correctness FD settings do not match config")
        for key in ("forward_relative_max_error", "directional_relative_error", "negative_control_relative_difference"):
            if not _nonnegative_number(item[key]):
                raise ValueError(f"correctness.{key} must be finite and non-negative")
        for key in ("directional_ad", "directional_fd"):
            if not _is_number(item[key]):
                raise ValueError(f"correctness.{key} must be finite")
        if item["forward_pass"] is not (
            float(item["forward_relative_max_error"]) <= float(item["forward_tolerance"])
        ):
            raise ValueError("correctness forward_pass is inconsistent")
        if item["fd_pass"] is not (
            float(item["directional_relative_error"]) <= float(item["fd_tolerance"])
        ):
            raise ValueError("correctness fd_pass is inconsistent")
        if item["negative_control_pass"] is not (
            float(item["negative_control_relative_difference"])
            > float(item["forward_tolerance"])
        ):
            raise ValueError("correctness negative_control_pass is inconsistent")
    if set(correctness_ids) != set(GEMM_WORKLOAD_IDS):
        raise ValueError("correctness workload coverage is incomplete")

    summary = _exact_keys(
        top["summary"],
        {
            "workload_count",
            "gemm_workload_count",
            "duration_s",
            "duration_within_budget",
            "all_correctness_passed",
            "max_forward_relative_error",
            "max_directional_fd_relative_error",
            "min_negative_control_relative_difference",
            "peak_rss_mb",
            "all_gates_passed",
        },
        "summary",
    )
    if summary["workload_count"] != len(WORKLOAD_IDS) or summary[
        "gemm_workload_count"
    ] != len(GEMM_WORKLOAD_IDS):
        raise ValueError("summary workload counts are invalid")
    if not _positive_number(summary["duration_s"]):
        raise ValueError("summary.duration_s must be finite and positive")
    expected_budget = float(summary["duration_s"]) <= float(config["max_duration_s"])
    if summary["duration_within_budget"] is not expected_budget:
        raise ValueError("summary.duration_within_budget is inconsistent")
    expected_correctness = all(
        bool(row["forward_pass"] and row["fd_pass"] and row["negative_control_pass"])
        for row in correctness
    )
    if summary["all_correctness_passed"] is not expected_correctness:
        raise ValueError("summary.all_correctness_passed is inconsistent")
    expected_forward = max(float(row["forward_relative_max_error"]) for row in correctness)
    expected_fd = max(float(row["directional_relative_error"]) for row in correctness)
    expected_negative = min(
        float(row["negative_control_relative_difference"]) for row in correctness
    )
    for key, expected in (
        ("max_forward_relative_error", expected_forward),
        ("max_directional_fd_relative_error", expected_fd),
        ("min_negative_control_relative_difference", expected_negative),
    ):
        if not _nonnegative_number(summary[key]) or not math.isclose(
            float(summary[key]), expected, rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError(f"summary.{key} is inconsistent")
    if summary["peak_rss_mb"] is not None and not _positive_number(summary["peak_rss_mb"]):
        raise ValueError("summary.peak_rss_mb must be null or finite and positive")
    regression = top["regression"]
    expected_gates = bool(
        expected_budget
        and expected_correctness
        and (regression is None or bool(regression["passed"]))
    )
    if summary["all_gates_passed"] is not expected_gates:
        raise ValueError("summary.all_gates_passed is inconsistent")
    _validate_regression(regression)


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
    """Run the fixed workload and return a validated, serializable report."""
    if not _is_int(grid) or grid < 2:
        raise ValueError("grid must be an integer >= 2")
    if not _is_int(repeats) or repeats < 3:
        raise ValueError("repeats must be an integer >= 3")
    if not _is_int(warmup) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if not _is_int(seed):
        raise ValueError("seed must be an integer")
    if not _is_int(threads) or threads < 1:
        raise ValueError("threads must be a positive integer")
    if not _positive_number(max_duration_s):
        raise ValueError("max_duration_s must be finite and positive")
    if not _positive_number(max_regression_ratio) or float(max_regression_ratio) <= 1.0:
        raise ValueError("max_regression_ratio must be finite and greater than one")

    _set_threads(threads)
    start = time.perf_counter()
    inputs = _make_inputs(grid, seed)
    workloads = [
        _measure_workload(workload_id, inputs, repeats=repeats, warmup=warmup)
        for workload_id in WORKLOAD_IDS
    ]
    _attach_controls(workloads)
    correctness = [_correctness_row(workload_id, inputs) for workload_id in GEMM_WORKLOAD_IDS]
    duration_s = time.perf_counter() - start
    all_correctness = all(
        bool(row["forward_pass"] and row["fd_pass"] and row["negative_control_pass"])
        for row in correctness
    )
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "git_sha": git_sha,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "grid": grid,
            "cells": grid**3,
            "repeats": repeats,
            "warmup": warmup,
            "seed": seed,
            "threads": threads,
            "max_duration_s": float(max_duration_s),
            "max_regression_ratio": float(max_regression_ratio),
            "forward_tolerance": FORWARD_TOLERANCE,
            "fd_step": FD_STEP,
            "fd_tolerance": FD_TOLERANCE,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "machine_class": _machine_class(),
            "device": "cpu",
            "dtype": "float64",
        },
        "summary": {
            "workload_count": len(WORKLOAD_IDS),
            "gemm_workload_count": len(GEMM_WORKLOAD_IDS),
            "duration_s": duration_s,
            "duration_within_budget": duration_s <= float(max_duration_s),
            "all_correctness_passed": all_correctness,
            "max_forward_relative_error": max(
                float(row["forward_relative_max_error"]) for row in correctness
            ),
            "max_directional_fd_relative_error": max(
                float(row["directional_relative_error"]) for row in correctness
            ),
            "min_negative_control_relative_difference": min(
                float(row["negative_control_relative_difference"]) for row in correctness
            ),
            "peak_rss_mb": _peak_rss_mb(),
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
    """Render the numeric result table directly from a validated report."""
    validate_report(report)
    summary = report["summary"]
    lines = [
        f"# {report['schema_version']}",
        "",
        f"- duration_s: {float(summary['duration_s']):.6f}",
        f"- duration_within_budget: {summary['duration_within_budget']}",
        f"- all_correctness_passed: {summary['all_correctness_passed']}",
        f"- max_forward_relative_error: {float(summary['max_forward_relative_error']):.3e}",
        f"- max_directional_fd_relative_error: {float(summary['max_directional_fd_relative_error']):.3e}",
        f"- min_negative_control_relative_difference: {float(summary['min_negative_control_relative_difference']):.3e}",
        f"- peak_rss_mb: {summary['peak_rss_mb']}",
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
    regression = report["regression"]
    if regression is not None:
        lines.extend(
            [
                "",
                "## Baseline regression",
                "",
                f"- compatible: {regression['compatible']}",
                f"- max_allowed_ratio: {regression['max_allowed_ratio']}",
                f"- passed: {regression['passed']}",
            ]
        )
        if regression["rows"]:
            worst = max(regression["rows"], key=lambda row: float(row["ratio"]))
            lines.append(
                f"- worst row: {worst['workload_id']}/{worst['phase']} = {float(worst['ratio']):.6f}"
            )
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
    parser.add_argument(
        "--max-regression-ratio", type=float, default=DEFAULT_MAX_REGRESSION_RATIO
    )
    args = parser.parse_args(argv)

    baseline = None
    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        validate_report(baseline)
    report = run_benchmark(
        grid=args.grid,
        repeats=args.repeats,
        warmup=args.warmup,
        seed=args.seed,
        threads=args.threads,
        git_sha=args.git_sha or _git_sha(),
        max_duration_s=args.max_duration,
        max_regression_ratio=args.max_regression_ratio,
        baseline=baseline,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "workloads": report["summary"]["workload_count"],
                "duration_s": report["summary"]["duration_s"],
                "all_gates_passed": report["summary"]["all_gates_passed"],
                "regression_passed": (
                    None if report["regression"] is None else report["regression"]["passed"]
                ),
            },
            allow_nan=False,
        )
    )
    return 0 if report["summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
