"""Full-VJP finite-difference audit for multi-step differentiable D3Q19 chains.

The audit checks the initial-population, relaxation-time, and soft-weight
directions that are easy to omit from a parameter-only gradient benchmark.
It uses only public solver entry points and writes machine-readable evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.suboff_ad import WeightField

SCHEMA_VERSION = "tensorlbm.adapp.full_vjp_fd.v1"
KIND = "tensorlbm.adapp.full_vjp_fd"
DEFAULT_SHAPE = (4, 5, 6)
DEFAULT_STEPS = 4
DEFAULT_SEED = 220451
DEFAULT_FD_STEP = 1.0e-6
FORWARD_TOLERANCE = 1.0e-12
FD_TOLERANCE = 1.0e-6
NONZERO_TOLERANCE = 1.0e-12
NEGATIVE_CONTROL_TOLERANCE = 1.0e-12
DEFAULT_MAX_DURATION_S = 10.0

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
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SHA1_RE = re.compile(r"^[0-9a-f]{40}$")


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


def _git_sha() -> str:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    value = proc.stdout.strip()
    if proc.returncode != 0 or not _SHA1_RE.fullmatch(value):
        raise ValueError("git HEAD is unavailable or invalid")
    return value


def _tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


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


def _parse_shape(text: str) -> tuple[int, int, int]:
    try:
        values = tuple(int(part) for part in text.split(","))
    except ValueError as exc:
        raise ValueError("shape must be three comma-separated integers") from exc
    if len(values) != 3 or any(value < 2 for value in values):
        raise ValueError("shape must contain three integers >= 2")
    return values  # type: ignore[return-value]


def _make_inputs(shape: tuple[int, int, int], seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    population_shape = (19, *shape)
    f = torch.randn(population_shape, generator=generator, dtype=torch.float64) * 0.01 + 0.1
    tau = torch.tensor(0.9, dtype=torch.float64)
    weight = torch.sigmoid(torch.randn(shape, generator=generator, dtype=torch.float64) * 0.35)
    cotangent = torch.randn(population_shape, generator=generator, dtype=torch.float64)
    state_direction = torch.randn(population_shape, generator=generator, dtype=torch.float64)
    weight_direction = torch.randn(shape, generator=generator, dtype=torch.float64)
    state_direction /= state_direction.abs().max().clamp_min(1.0e-30)
    weight_direction /= weight_direction.abs().max().clamp_min(1.0e-30)
    return {
        "f": f,
        "tau": tau,
        "weight": weight,
        "cotangent": cotangent,
        "state_direction": state_direction,
        "weight_direction": weight_direction,
    }


def _forward_output(
    workload_id: str,
    f: torch.Tensor,
    tau: torch.Tensor,
    weight: torch.Tensor | None,
    steps: int,
) -> torch.Tensor:
    implementation, geometry, form = _workload_parts(workload_id)
    for _ in range(steps):
        if implementation == "eager":
            if geometry == "soft":
                assert weight is not None
                f = differentiable_step(f, tau, soft=WeightField(weight))
            else:
                f = differentiable_step(f, tau)
        elif geometry == "soft":
            assert weight is not None
            f = differentiable_step_gemm(f, tau, weight=weight, form=form)
        else:
            f = differentiable_step_gemm(f, tau, form=form)
    return f


def _loss(
    workload_id: str,
    f: torch.Tensor,
    tau: torch.Tensor,
    weight: torch.Tensor | None,
    cotangent: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    final = _forward_output(workload_id, f, tau, weight, steps)
    return (final * cotangent).sum()


def _relative_max_error(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    denominator = reference.detach().abs().max().clamp_min(1.0e-30)
    return float((candidate.detach() - reference.detach()).abs().max() / denominator)


def _target_names(geometry: str) -> tuple[str, ...]:
    return ("state", "tau") if geometry == "periodic" else ("state", "tau", "weight")


def _ad_values(
    workload_id: str,
    inputs: dict[str, torch.Tensor],
    steps: int,
) -> tuple[dict[str, float], dict[str, float], float, str]:
    _, geometry, _ = _workload_parts(workload_id)
    f = inputs["f"].clone().requires_grad_(True)
    tau = inputs["tau"].clone().requires_grad_(True)
    weight = inputs["weight"].clone().requires_grad_(True) if geometry == "soft" else None
    final = _forward_output(workload_id, f, tau, weight, steps)
    loss = (final * inputs["cotangent"]).sum()
    grad_inputs = (f, tau) if weight is None else (f, tau, weight)
    grads = torch.autograd.grad(loss, grad_inputs)
    values = {
        "state": float((grads[0] * inputs["state_direction"]).sum().detach()),
        "tau": float(grads[1].detach()),
    }
    norms = {
        "state": float(grads[0].detach().abs().max()),
        "tau": float(grads[1].detach().abs()),
    }
    if weight is not None:
        values["weight"] = float((grads[2] * inputs["weight_direction"]).sum().detach())
        norms["weight"] = float(grads[2].detach().abs().max())
    return values, norms, float(loss.detach()), _tensor_sha256(final)


def _perturb_loss(
    workload_id: str,
    inputs: dict[str, torch.Tensor],
    steps: int,
    target: str,
    delta: float,
) -> float:
    f = inputs["f"]
    tau = inputs["tau"]
    _, geometry, _ = _workload_parts(workload_id)
    weight = inputs["weight"] if geometry == "soft" else None
    if target == "state":
        f = f + delta * inputs["state_direction"]
    elif target == "tau":
        tau = tau + delta
    elif target == "weight":
        assert weight is not None
        weight = weight + delta * inputs["weight_direction"]
    else:
        raise ValueError(target)
    with torch.no_grad():
        return float(_loss(workload_id, f, tau, weight, inputs["cotangent"], steps))


def _direction_row(
    workload_id: str,
    inputs: dict[str, torch.Tensor],
    steps: int,
    target: str,
    ad: float,
    fd_step: float,
    fd_tolerance: float,
) -> dict[str, object]:
    plus = _perturb_loss(workload_id, inputs, steps, target, fd_step)
    minus = _perturb_loss(workload_id, inputs, steps, target, -fd_step)
    fd = (plus - minus) / (2.0 * fd_step)
    relative_error = abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-30)
    base = _perturb_loss(workload_id, inputs, steps, target, 0.0)
    negative = _perturb_loss(workload_id, inputs, steps, target, 0.01)
    negative_delta = abs(negative - base)
    nonzero = abs(ad) > NONZERO_TOLERANCE and abs(fd) > NONZERO_TOLERANCE
    negative_pass = negative_delta > NEGATIVE_CONTROL_TOLERANCE
    return {
        "target": target,
        "ad": ad,
        "fd": fd,
        "relative_error": relative_error,
        "nonzero": nonzero,
        "negative_control_delta": negative_delta,
        "negative_control_pass": negative_pass,
        "pass": bool(relative_error <= fd_tolerance and nonzero and negative_pass),
    }


def _input_hashes(inputs: dict[str, torch.Tensor]) -> dict[str, str]:
    return {
        "f": _tensor_sha256(inputs["f"]),
        "tau": _tensor_sha256(inputs["tau"]),
        "weight": _tensor_sha256(inputs["weight"]),
        "cotangent": _tensor_sha256(inputs["cotangent"]),
        "state_direction": _tensor_sha256(inputs["state_direction"]),
        "weight_direction": _tensor_sha256(inputs["weight_direction"]),
    }


def run_benchmark(
    *,
    shape: tuple[int, int, int] = DEFAULT_SHAPE,
    steps: int = DEFAULT_STEPS,
    seed: int = DEFAULT_SEED,
    fd_step: float = DEFAULT_FD_STEP,
    max_duration_s: float = DEFAULT_MAX_DURATION_S,
    git_sha: str | None = None,
) -> dict[str, object]:
    if len(shape) != 3 or any(type(value) is not int or value < 2 for value in shape):
        raise ValueError("shape must contain three integers >= 2")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not _positive_number(fd_step):
        raise ValueError("fd_step must be finite and positive")
    if not _positive_number(max_duration_s):
        raise ValueError("max_duration_s must be finite and positive")
    if git_sha is not None and not _SHA1_RE.fullmatch(git_sha):
        raise ValueError("git_sha must be a 40-character lowercase commit id")

    torch.set_num_threads(1)
    started = time.perf_counter()
    inputs = _make_inputs(shape, seed)
    if float(inputs["weight"].min()) <= fd_step or float(inputs["weight"].max()) >= 1.0 - fd_step:
        raise ValueError("soft weights leave no room for the finite-difference perturbation")

    eager_values: dict[str, dict[str, float]] = {}
    eager_outputs: dict[str, torch.Tensor] = {}
    for workload_id in ("eager_periodic", "eager_soft"):
        values, _, _, _ = _ad_values(workload_id, inputs, steps)
        eager_values[workload_id] = values
        with torch.no_grad():
            geometry = _workload_parts(workload_id)[1]
            weight = inputs["weight"] if geometry == "soft" else None
            eager_outputs[workload_id] = _forward_output(
                workload_id, inputs["f"], inputs["tau"], weight, steps
            )

    workloads: list[dict[str, object]] = []
    for workload_id in WORKLOAD_IDS:
        implementation, geometry, form = _workload_parts(workload_id)
        values, norms, loss, final_hash = _ad_values(workload_id, inputs, steps)
        reference_id = CONTROL_FOR.get(workload_id)
        if reference_id is None:
            forward_error = 0.0
            forward_pass = True
        else:
            with torch.no_grad():
                weight = inputs["weight"] if geometry == "soft" else None
                candidate = _forward_output(workload_id, inputs["f"], inputs["tau"], weight, steps)
            forward_error = _relative_max_error(candidate, eager_outputs[reference_id])
            forward_pass = forward_error <= FORWARD_TOLERANCE
        directions = []
        for target in _target_names(geometry):
            row = _direction_row(
                workload_id,
                inputs,
                steps,
                target,
                values[target],
                fd_step,
                FD_TOLERANCE,
            )
            if reference_id is not None:
                eager_ad = eager_values[reference_id][target]
                row["eager_ad"] = eager_ad
                row["gemm_eager_relative_error"] = abs(values[target] - eager_ad) / max(
                    abs(values[target]), abs(eager_ad), 1.0e-30
                )
            else:
                row["eager_ad"] = None
                row["gemm_eager_relative_error"] = None
            directions.append(row)
        workloads.append(
            {
                "workload_id": workload_id,
                "implementation": implementation,
                "geometry": geometry,
                "form": form,
                "cells": math.prod(shape),
                "steps": steps,
                "loss": loss,
                "final_field_sha256": final_hash,
                "forward_reference_id": reference_id,
                "forward_relative_max_error": forward_error,
                "forward_pass": forward_pass,
                "gradient_norms": norms,
                "directions": directions,
            }
        )

    duration_s = time.perf_counter() - started
    direction_rows = [row for item in workloads for row in item["directions"]]
    max_forward_error = max(float(item["forward_relative_max_error"]) for item in workloads)
    max_fd_error = max(float(row["relative_error"]) for row in direction_rows)
    min_abs_ad = min(abs(float(row["ad"])) for row in direction_rows)
    min_negative_delta = min(float(row["negative_control_delta"]) for row in direction_rows)
    forward_pass = all(bool(item["forward_pass"]) for item in workloads)
    directions_pass = all(bool(row["pass"]) for row in direction_rows)
    duration_pass = duration_s <= max_duration_s
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "git_sha": git_sha or _git_sha(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "shape": list(shape),
            "cells": math.prod(shape),
            "steps": steps,
            "seed": seed,
            "fd_step": float(fd_step),
            "forward_tolerance": FORWARD_TOLERANCE,
            "fd_tolerance": FD_TOLERANCE,
            "nonzero_tolerance": NONZERO_TOLERANCE,
            "negative_control_tolerance": NEGATIVE_CONTROL_TOLERANCE,
            "max_duration_s": float(max_duration_s),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "device": "cpu",
            "dtype": "float64",
        },
        "input_hashes": _input_hashes(inputs),
        "summary": {
            "workload_count": len(WORKLOAD_IDS),
            "direction_count": len(direction_rows),
            "duration_s": duration_s,
            "duration_within_budget": duration_pass,
            "max_forward_relative_error": max_forward_error,
            "max_fd_relative_error": max_fd_error,
            "min_abs_ad": min_abs_ad,
            "min_negative_control_delta": min_negative_delta,
            "all_forward_passed": forward_pass,
            "all_directions_passed": directions_pass,
            "all_gates_passed": bool(duration_pass and forward_pass and directions_pass),
        },
        "workloads": workloads,
    }
    validate_report(report)
    return report


def _validate_hash(value: object, path: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"{path} has an invalid hash format")
    return value


def validate_report(report: dict[str, object]) -> None:
    top = _exact_keys(
        report,
        {
            "schema_version",
            "kind",
            "git_sha",
            "created_utc",
            "config",
            "environment",
            "input_hashes",
            "summary",
            "workloads",
        },
        "report",
    )
    if top["schema_version"] != SCHEMA_VERSION or top["kind"] != KIND:
        raise ValueError("report schema or kind is invalid")
    _validate_hash(top["git_sha"], "git_sha", _SHA1_RE)
    if not isinstance(top["created_utc"], str) or not top["created_utc"]:
        raise ValueError("created_utc must be a non-empty string")

    config = _exact_keys(
        top["config"],
        {
            "shape",
            "cells",
            "steps",
            "seed",
            "fd_step",
            "forward_tolerance",
            "fd_tolerance",
            "nonzero_tolerance",
            "negative_control_tolerance",
            "max_duration_s",
        },
        "config",
    )
    shape = config["shape"]
    if (
        type(shape) is not list
        or len(shape) != 3
        or any(not _is_int(value) or int(value) < 2 for value in shape)
    ):
        raise ValueError("config.shape must contain three integers >= 2")
    if not _is_int(config["cells"]) or int(config["cells"]) != math.prod(shape):
        raise ValueError("config.cells must equal the product of config.shape")
    if not _is_int(config["steps"]) or int(config["steps"]) < 1:
        raise ValueError("config.steps must be a positive integer")
    if not _is_int(config["seed"]):
        raise ValueError("config.seed must be an integer")
    for key in (
        "fd_step",
        "forward_tolerance",
        "fd_tolerance",
        "nonzero_tolerance",
        "negative_control_tolerance",
        "max_duration_s",
    ):
        if not _positive_number(config[key]):
            raise ValueError(f"config.{key} must be finite and positive")
    if config["forward_tolerance"] != FORWARD_TOLERANCE:
        raise ValueError("forward tolerance does not match the declared contract")
    if config["fd_tolerance"] != FD_TOLERANCE:
        raise ValueError("FD tolerance does not match the declared contract")
    if config["nonzero_tolerance"] != NONZERO_TOLERANCE:
        raise ValueError("nonzero tolerance does not match the declared contract")
    if config["negative_control_tolerance"] != NEGATIVE_CONTROL_TOLERANCE:
        raise ValueError("negative-control tolerance does not match the declared contract")

    environment = _exact_keys(
        top["environment"], {"python", "torch", "device", "dtype"}, "environment"
    )
    for key in ("python", "torch"):
        if not isinstance(environment[key], str) or not environment[key]:
            raise ValueError(f"environment.{key} must be a non-empty string")
    if environment["device"] != "cpu" or environment["dtype"] != "float64":
        raise ValueError("this audit requires CPU float64 evidence")

    hashes = _exact_keys(
        top["input_hashes"],
        {"f", "tau", "weight", "cotangent", "state_direction", "weight_direction"},
        "input_hashes",
    )
    for key, value in hashes.items():
        _validate_hash(value, f"input_hashes.{key}", _SHA256_RE)

    workloads = top["workloads"]
    if type(workloads) is not list or len(workloads) != len(WORKLOAD_IDS):
        raise ValueError("workloads must contain the six fixed arms")
    by_id: dict[str, dict[str, object]] = {}
    all_direction_rows: list[dict[str, object]] = []
    for index, raw in enumerate(workloads):
        item = _exact_keys(
            raw,
            {
                "workload_id",
                "implementation",
                "geometry",
                "form",
                "cells",
                "steps",
                "loss",
                "final_field_sha256",
                "forward_reference_id",
                "forward_relative_max_error",
                "forward_pass",
                "gradient_norms",
                "directions",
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
        if item["cells"] != config["cells"] or item["steps"] != config["steps"]:
            raise ValueError("workload shape metadata does not match config")
        if not _is_number(item["loss"]):
            raise ValueError("workload loss must be finite")
        _validate_hash(item["final_field_sha256"], "final_field_sha256", _SHA256_RE)
        reference_id = CONTROL_FOR.get(str(workload_id))
        if item["forward_reference_id"] != reference_id:
            raise ValueError("forward reference id is invalid")
        if not _nonnegative_number(item["forward_relative_max_error"]):
            raise ValueError("forward error must be finite and non-negative")
        if type(item["forward_pass"]) is not bool:
            raise ValueError("forward_pass must be Boolean")
        if reference_id is None:
            if item["forward_relative_max_error"] != 0.0 or item["forward_pass"] is not True:
                raise ValueError("eager forward self-reference must be exact")
        elif item["forward_pass"] != (
            float(item["forward_relative_max_error"]) <= FORWARD_TOLERANCE
        ):
            raise ValueError("forward_pass is inconsistent with its error")

        norms = _exact_keys(
            item["gradient_norms"],
            {"state", "tau"} if geometry == "periodic" else {"state", "tau", "weight"},
            "gradient_norms",
        )
        for key, value in norms.items():
            if not _nonnegative_number(value):
                raise ValueError(f"gradient norm {key} must be finite and non-negative")

        directions = item["directions"]
        expected_targets = _target_names(geometry)
        if type(directions) is not list or len(directions) != len(expected_targets):
            raise ValueError("direction count does not match geometry")
        if tuple(row.get("target") for row in directions) != expected_targets:
            raise ValueError("direction targets are invalid, duplicated, or out of order")
        for row in directions:
            _exact_keys(
                row,
                {
                    "target",
                    "ad",
                    "fd",
                    "relative_error",
                    "nonzero",
                    "negative_control_delta",
                    "negative_control_pass",
                    "pass",
                    "eager_ad",
                    "gemm_eager_relative_error",
                },
                "direction",
            )
            for key in ("ad", "fd", "relative_error", "negative_control_delta"):
                if not _is_number(row[key]):
                    raise ValueError(f"direction {key} must be finite")
            if float(row["relative_error"]) < 0.0 or float(row["negative_control_delta"]) < 0.0:
                raise ValueError("direction errors and control deltas must be non-negative")
            expected_relative = abs(float(row["ad"]) - float(row["fd"])) / max(
                abs(float(row["ad"])), abs(float(row["fd"])), 1.0e-30
            )
            if not math.isclose(
                float(row["relative_error"]), expected_relative, rel_tol=1.0e-12, abs_tol=1.0e-15
            ):
                raise ValueError("direction relative_error is inconsistent")
            expected_nonzero = (
                abs(float(row["ad"])) > NONZERO_TOLERANCE
                and abs(float(row["fd"])) > NONZERO_TOLERANCE
            )
            if type(row["nonzero"]) is not bool or row["nonzero"] != expected_nonzero:
                raise ValueError("direction nonzero flag is inconsistent")
            expected_negative = float(row["negative_control_delta"]) > NEGATIVE_CONTROL_TOLERANCE
            if (
                type(row["negative_control_pass"]) is not bool
                or row["negative_control_pass"] != expected_negative
            ):
                raise ValueError("negative-control flag is inconsistent")
            expected_pass = bool(
                float(row["relative_error"]) <= FD_TOLERANCE
                and expected_nonzero
                and expected_negative
            )
            if type(row["pass"]) is not bool or row["pass"] != expected_pass:
                raise ValueError("direction pass flag is inconsistent")
            if reference_id is None:
                if row["eager_ad"] is not None or row["gemm_eager_relative_error"] is not None:
                    raise ValueError("eager rows must not carry a GEMM control")
            else:
                if not _is_number(row["eager_ad"]) or not _nonnegative_number(
                    row["gemm_eager_relative_error"]
                ):
                    raise ValueError("GEMM control values must be finite")
                expected_control = abs(float(row["ad"]) - float(row["eager_ad"])) / max(
                    abs(float(row["ad"])), abs(float(row["eager_ad"])), 1.0e-30
                )
                if not math.isclose(
                    float(row["gemm_eager_relative_error"]),
                    expected_control,
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-15,
                ):
                    raise ValueError("GEMM/eager directional error is inconsistent")
            all_direction_rows.append(row)
        by_id[str(workload_id)] = item

    summary = _exact_keys(
        top["summary"],
        {
            "workload_count",
            "direction_count",
            "duration_s",
            "duration_within_budget",
            "max_forward_relative_error",
            "max_fd_relative_error",
            "min_abs_ad",
            "min_negative_control_delta",
            "all_forward_passed",
            "all_directions_passed",
            "all_gates_passed",
        },
        "summary",
    )
    if summary["workload_count"] != len(WORKLOAD_IDS) or summary["direction_count"] != len(
        all_direction_rows
    ):
        raise ValueError("summary counts are inconsistent")
    if not _nonnegative_number(summary["duration_s"]):
        raise ValueError("duration_s must be finite and non-negative")
    if type(summary["duration_within_budget"]) is not bool or summary["duration_within_budget"] != (
        float(summary["duration_s"]) <= float(config["max_duration_s"])
    ):
        raise ValueError("duration flag is inconsistent")
    expected_forward = max(float(item["forward_relative_max_error"]) for item in workloads)
    expected_fd = max(float(row["relative_error"]) for row in all_direction_rows)
    expected_min_ad = min(abs(float(row["ad"])) for row in all_direction_rows)
    expected_negative = min(float(row["negative_control_delta"]) for row in all_direction_rows)
    for key, expected in (
        ("max_forward_relative_error", expected_forward),
        ("max_fd_relative_error", expected_fd),
        ("min_abs_ad", expected_min_ad),
        ("min_negative_control_delta", expected_negative),
    ):
        if not _is_number(summary[key]) or not math.isclose(
            float(summary[key]), expected, rel_tol=1.0e-12, abs_tol=1.0e-15
        ):
            raise ValueError(f"summary {key} is inconsistent")
    expected_forward_pass = all(bool(item["forward_pass"]) for item in workloads)
    expected_directions_pass = all(bool(row["pass"]) for row in all_direction_rows)
    if (
        type(summary["all_forward_passed"]) is not bool
        or summary["all_forward_passed"] != expected_forward_pass
    ):
        raise ValueError("all_forward_passed is inconsistent")
    if (
        type(summary["all_directions_passed"]) is not bool
        or summary["all_directions_passed"] != expected_directions_pass
    ):
        raise ValueError("all_directions_passed is inconsistent")
    expected_all = bool(
        summary["duration_within_budget"] and expected_forward_pass and expected_directions_pass
    )
    if type(summary["all_gates_passed"]) is not bool or summary["all_gates_passed"] != expected_all:
        raise ValueError("all_gates_passed is inconsistent")


def render_markdown(report: dict[str, object]) -> str:
    validate_report(report)
    summary = report["summary"]
    lines = [
        f"# {SCHEMA_VERSION}",
        "",
        f"- workload_count: {summary['workload_count']}",
        f"- direction_count: {summary['direction_count']}",
        f"- duration_s: {float(summary['duration_s']):.6f}",
        f"- max_forward_relative_error: {float(summary['max_forward_relative_error']):.3e}",
        f"- max_fd_relative_error: {float(summary['max_fd_relative_error']):.3e}",
        f"- min_abs_ad: {float(summary['min_abs_ad']):.3e}",
        f"- min_negative_control_delta: {float(summary['min_negative_control_delta']):.3e}",
        f"- all_gates_passed: {summary['all_gates_passed']}",
        "",
        "| workload | target | AD | central FD | relative error | nonzero | negative control | pass |",
        "|---|---|---:|---:|---:|---|---:|---|",
    ]
    for item in report["workloads"]:
        for row in item["directions"]:
            lines.append(
                "| {workload} | {target} | {ad:.12e} | {fd:.12e} | {rel:.3e} | {nonzero} | {neg:.3e} | {passed} |".format(
                    workload=item["workload_id"],
                    target=row["target"],
                    ad=float(row["ad"]),
                    fd=float(row["fd"]),
                    rel=float(row["relative_error"]),
                    nonzero=row["nonzero"],
                    neg=float(row["negative_control_delta"]),
                    passed=row["pass"],
                )
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=Path("docs/theme_adapp_1229_2204_51/results.json")
    )
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--shape", default="4,5,6")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--fd-step", type=float, default=DEFAULT_FD_STEP)
    parser.add_argument("--max-duration", type=float, default=DEFAULT_MAX_DURATION_S)
    parser.add_argument("--git-sha")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    if args.check:
        report = json.loads(args.out.read_text(encoding="utf-8"))
        validate_report(report)
        inputs = _make_inputs(tuple(report["config"]["shape"]), int(report["config"]["seed"]))
        if report["input_hashes"] != _input_hashes(inputs):
            raise ValueError("input hashes do not match the declared shape and seed")
        print(json.dumps(report["summary"], sort_keys=True))
        return 0 if report["summary"]["all_gates_passed"] else 2

    report = run_benchmark(
        shape=_parse_shape(args.shape),
        steps=args.steps,
        seed=args.seed,
        fd_step=args.fd_step,
        max_duration_s=args.max_duration,
        git_sha=args.git_sha,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"]["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
