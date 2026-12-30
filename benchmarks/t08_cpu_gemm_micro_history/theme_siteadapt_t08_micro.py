#!/usr/bin/env python3
"""CI-friendly FP64 and BF16/FP32 GEMM microbenchmark with a strict result contract."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.kernels import small_k_gemm, sme_bf16_gemm, sme_f64_gemm

SCHEMA_VERSION = "tensorlbm.siteadapt.t08.micro.v1"
DEFAULT_SEED = 20261229
FP64_SHAPES = ((19, 19, 257), (27, 19, 257), (19, 19, 1024))
BF16_SHAPES = ((19, 518, 257), (27, 29, 257), (64, 64, 64))
FP64_ROUTES = ("torch_mm", "small_k", "sme_f64")
BF16_ROUTES = ("torch_fp32_accum", "torch_bf16", "sme_bf16_fp32_accum")
FP64_TOLERANCE = 1e-12
BF16_TOLERANCE = 1e-2
INPUT_WITNESS_MIN_RELATIVE_SEPARATION = 10.0


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_benchmark_config(
    *,
    threads: object,
    repeats: object,
    warmup: object,
    seed: object,
    max_duration_s: object,
    git_sha: object,
) -> None:
    """Validate public inputs before any process-wide benchmark side effect."""

    for name, value in (
        ("threads", threads),
        ("repeats", repeats),
        ("warmup", warmup),
        ("seed", seed),
    ):
        if not _is_int(value):
            raise ValueError(f"config.{name} must be an integer")
    if threads < 1 or repeats < 3 or warmup < 0:
        raise ValueError("invalid thread or repetition counts")
    if not _is_finite_number(max_duration_s) or max_duration_s <= 0:
        raise ValueError("max_duration_s must be finite and positive")
    if git_sha is not None and (
        not isinstance(git_sha, str)
        or len(git_sha) != 40
        or any(c not in "0123456789abcdef" for c in git_sha)
    ):
        raise ValueError("git_sha must be null or a 40-character lowercase hexadecimal SHA")


def _validate_shape(shape: object) -> None:
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(not _is_int(size) or size < 1 for size in shape)
    ):
        raise ValueError("shape must contain three positive integers")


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


def _kernel_status() -> dict[str, object]:
    small_k = small_k_gemm.build_info()
    sme_f64 = sme_f64_gemm.build_info()
    sme_bf16 = sme_bf16_gemm.build_info()
    return {
        "small_k": {
            key: bool(small_k.get(key, False))
            for key in (
                "available",
                "sve",
                "nt_store",
                "prefetch",
                "sme",
                "axpy",
                "grouped_axpy",
            )
        },
        "sme_f64": {
            "enabled": bool(sme_f64.get("enabled", False)),
            "available": bool(sme_f64.get("available", False)),
        },
        "sme_bf16": {
            "enabled": bool(sme_bf16.get("enabled", False)),
            "available": bool(sme_bf16.get("available", False)),
        },
    }


def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    denominator = ref.abs().max().clamp_min(1e-300)
    return float((got - ref).abs().max() / denominator)


def _torch_mm_out(a: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> bool:
    torch.mm(a, x, out=out)
    return True


def _prepare_input_witness(
    inputs: tuple[torch.Tensor, ...],
    x: torch.Tensor,
    reference: torch.Tensor,
    tolerance: float,
    reference_fn: Callable[[], torch.Tensor],
    call_count: int,
) -> tuple[tuple[torch.Tensor, ...], Callable[[int], None], Callable[[], None]]:
    """Precompute distinct input states and return an activation callback.

    Every warmup and timed call receives a distinct logical input state.  The
    perturbation is applied to every representation of the left-hand operand
    (for example BF16 and FP32 views), so a route cannot obtain a false timing
    result by replaying either the availability-probe result or the previous
    call's result.  References are computed before timing starts, avoiding an
    interleaved reference-kernel cache effect.  The selected output row has
    the smallest reference magnitude and the selected reduction index has the
    largest right-hand operand magnitude, making each witness distinguishable
    without changing the workload shape.
    """
    if not _is_int(call_count) or call_count < 1:
        raise ValueError("input witness call_count must be a positive integer")
    if not inputs or any(tensor.shape != inputs[0].shape for tensor in inputs):
        raise ValueError("input witness tensors must have one common non-empty shape")
    row = int(reference.abs().amax(dim=1).argmin())
    reduction = int(x.float().abs().amax(dim=1).argmax())
    originals = [float(tensor[row, reduction].item()) for tensor in inputs]
    bf16_inputs = [tensor for tensor in inputs if tensor.dtype == torch.bfloat16]
    fp32_inputs = [tensor for tensor in inputs if tensor.dtype == torch.float32]

    def synchronize_representations() -> None:
        if len(bf16_inputs) == 1 and len(fp32_inputs) == 1:
            fp32_inputs[0][row, reduction] = bf16_inputs[0][row, reduction].to(torch.float32)

    def activate_delta(delta: float) -> None:
        for tensor, original in zip(inputs, originals, strict=True):
            tensor[row, reduction] = original + delta
        synchronize_representations()

    def restore() -> None:
        activate_delta(0.0)

    deltas: list[float] = []
    references: list[torch.Tensor] = []
    try:
        for call_index in range(call_count):
            delta = float(call_index + 1)
            for _ in range(8):
                activate_delta(delta)
                witness_reference = reference_fn()
                separation = _relative_max_error(reference, witness_reference)
                if separation > INPUT_WITNESS_MIN_RELATIVE_SEPARATION * tolerance:
                    break
                delta *= 2.0
            else:  # pragma: no cover - deterministic random workloads never take this path
                raise AssertionError("input witness is not distinguishable at the row tolerance")
            deltas.append(delta)
            references.append(witness_reference)
    finally:
        restore()

    def activate_call(call_index: int) -> None:
        if not _is_int(call_index) or call_index < 0 or call_index >= len(deltas):
            raise ValueError("input witness call_index is out of range")
        activate_delta(deltas[call_index])

    return tuple(references), activate_call, restore


def _measure_ns(
    fn: Callable[[], bool],
    repeats: int,
    warmup: int,
    *,
    output: torch.Tensor,
    reference: torch.Tensor,
    tolerance: float,
    input_references: tuple[torch.Tensor, ...] | None = None,
    activate_input: Callable[[int], None] | None = None,
    restore_input: Callable[[], None] | None = None,
) -> list[int]:
    """Time calls after per-call write and input-state witnesses.

    Poisoning the output before each call rejects routes that stop writing.
    When supplied, ``input_references`` and ``activate_input`` provide a
    distinct precomputed input state for every warmup and timed call.  A route
    that replays a cached result from the availability probe or an earlier
    call therefore fails before it can contribute a timing sample.  Input
    activation stays outside the timed region, reference kernels never run
    between timed calls, and the original input is restored on every exit
    path.
    """
    if (input_references is None) != (activate_input is None):
        raise ValueError("input references and activation callback must be supplied together")
    if input_references is not None and len(input_references) != warmup + repeats:
        raise ValueError("input references must cover every warmup and timed call")
    call_index = 0
    try:
        for _ in range(warmup):
            output.fill_(float("nan"))
            if input_references is not None and activate_input is not None:
                activate_input(call_index)
                active_reference = input_references[call_index]
            else:
                active_reference = reference
            call_index += 1
            if not fn():
                raise AssertionError("route became unavailable after the availability probe")
            if not _relative_max_error(output, active_reference) <= tolerance:
                raise AssertionError(
                    "route did not reproduce the verified output within tolerance during warmup"
                )
        samples: list[int] = []
        for _ in range(repeats):
            output.fill_(float("nan"))
            if input_references is not None and activate_input is not None:
                activate_input(call_index)
                active_reference = input_references[call_index]
            else:
                active_reference = reference
            call_index += 1
            start = time.perf_counter_ns()
            ok = fn()
            samples.append(time.perf_counter_ns() - start)
            if not ok:
                raise AssertionError("route became unavailable during timing")
            if not _relative_max_error(output, active_reference) <= tolerance:
                raise AssertionError(
                    "route did not reproduce the verified output within tolerance during timing"
                )
        return samples
    finally:
        if restore_input is not None:
            restore_input()


def _timing_fields(samples: list[int], shape: tuple[int, int, int]) -> dict[str, object]:
    median_ns = int(round(statistics.median(samples)))
    m, k, n = shape
    return {
        "median_ns": median_ns,
        "min_ns": min(samples),
        "max_ns": max(samples),
        "samples_ns": samples,
        "gflops": 2.0 * m * k * n / median_ns,
    }


def _rotate(routes: tuple[str, ...], shift: int) -> list[str]:
    offset = shift % len(routes)
    return list(routes[offset:] + routes[:offset])


def _run_fp64_shape(
    shape: tuple[int, int, int], threads: int, repeats: int, warmup: int, seed: int, shift: int
) -> list[dict[str, object]]:
    m, k, n = shape
    torch.manual_seed(seed + 1000 * m + 31 * k + n)
    a = torch.randn(m, k, dtype=torch.float64)
    x = torch.randn(k, n, dtype=torch.float64)
    out = torch.empty(m, n, dtype=torch.float64)
    ref = torch.mm(a, x)
    routes: dict[str, Callable[[], bool]] = {
        "torch_mm": lambda: _torch_mm_out(a, x, out),
        "small_k": lambda: small_k_gemm.small_k_mm_out(a, x, out),
        "sme_f64": lambda: sme_f64_gemm.try_sme_f64_mm_out(a, x, out, threads=threads),
    }
    reasons = {
        "small_k": "small-K kernel unavailable or shape unsupported",
        "sme_f64": "SME FP64 kernel unavailable or shape unsupported",
    }
    order = _rotate(FP64_ROUTES, shift)
    rows: list[dict[str, object]] = []
    for order_index, route in enumerate(order):
        row: dict[str, object] = {
            "precision": "fp64",
            "shape": list(shape),
            "route": route,
            "route_order": order,
            "order_index": order_index,
            "available": False,
        }
        out.fill_(float("nan"))
        if not routes[route]():
            row["reason"] = reasons.get(route, "route unavailable")
            rows.append(row)
            continue
        error = _relative_max_error(out, ref)
        input_refs, activate_input, restore_input = _prepare_input_witness(
            (a,), x, ref, FP64_TOLERANCE, lambda: torch.mm(a, x), warmup + repeats
        )
        try:
            samples = _measure_ns(
                routes[route],
                repeats,
                warmup,
                output=out,
                reference=ref,
                tolerance=FP64_TOLERANCE,
                input_references=input_refs,
                activate_input=activate_input,
                restore_input=restore_input,
            )
        finally:
            restore_input()
        row.update(
            {
                "available": True,
                "output_dtype": str(out.dtype).removeprefix("torch."),
                "relative_max_error": error,
                "tolerance": FP64_TOLERANCE,
                "within_tolerance": error <= FP64_TOLERANCE,
                **_timing_fields(samples, shape),
            }
        )
        rows.append(row)
    return rows


def _run_bf16_shape(
    shape: tuple[int, int, int], threads: int, repeats: int, warmup: int, seed: int, shift: int
) -> list[dict[str, object]]:
    m, k, n = shape
    torch.manual_seed(seed + 1000 * m + 31 * k + n)
    a = torch.randn(m, k, dtype=torch.float32).to(torch.bfloat16)
    x = torch.randn(k, n, dtype=torch.float32).to(torch.bfloat16)
    a32 = a.float()
    x32 = x.float()
    out32 = torch.empty(m, n, dtype=torch.float32)
    out_bf16 = torch.empty(m, n, dtype=torch.bfloat16)
    ref = torch.mm(a32, x32)
    routes: dict[str, Callable[[], bool]] = {
        "torch_fp32_accum": lambda: _torch_mm_out(a32, x32, out32),
        "torch_bf16": lambda: _torch_mm_out(a, x, out_bf16),
        "sme_bf16_fp32_accum": lambda: sme_bf16_gemm.try_sme_bf16_mm_out(
            a, x, out32, threads=threads
        ),
    }
    outputs = {"torch_fp32_accum": out32, "torch_bf16": out_bf16, "sme_bf16_fp32_accum": out32}
    order = _rotate(BF16_ROUTES, shift)
    rows: list[dict[str, object]] = []
    for order_index, route in enumerate(order):
        row: dict[str, object] = {
            "precision": "bf16_fp32_accum",
            "shape": list(shape),
            "route": route,
            "route_order": order,
            "order_index": order_index,
            "available": False,
        }
        output = outputs[route]
        output.fill_(float("nan"))
        if not routes[route]():
            row["reason"] = "SME BF16 kernel unavailable or shape unsupported"
            rows.append(row)
            continue
        error = _relative_max_error(output.float(), ref)
        input_refs, activate_input, restore_input = _prepare_input_witness(
            (a, a32), x32, ref, BF16_TOLERANCE, lambda: torch.mm(a32, x32), warmup + repeats
        )
        try:
            samples = _measure_ns(
                routes[route],
                repeats,
                warmup,
                output=output,
                reference=ref,
                tolerance=BF16_TOLERANCE,
                input_references=input_refs,
                activate_input=activate_input,
                restore_input=restore_input,
            )
        finally:
            restore_input()
        row.update(
            {
                "available": True,
                "output_dtype": str(outputs[route].dtype).removeprefix("torch."),
                "relative_max_error": error,
                "tolerance": BF16_TOLERANCE,
                "within_tolerance": error <= BF16_TOLERANCE,
                **_timing_fields(samples, shape),
            }
        )
        rows.append(row)
    return rows


def _control_table(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    table: list[dict[str, object]] = []
    groups: dict[tuple[str, tuple[int, ...]], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["precision"]), tuple(int(v) for v in row["shape"]))
        groups.setdefault(key, []).append(row)
    for (precision, shape), group in groups.items():
        control_route = "torch_mm" if precision == "fp64" else "torch_fp32_accum"
        control = next(row for row in group if row["route"] == control_route)
        if not control["available"]:
            raise AssertionError("control route must be available")
        control_ns = int(control["median_ns"])
        for row in group:
            available = bool(row["available"])
            median_ns = int(row["median_ns"]) if available else None
            table.append(
                {
                    "precision": precision,
                    "shape": list(shape),
                    "route": row["route"],
                    "available": available,
                    "latency_ratio_vs_control": median_ns / control_ns if available else None,
                    "speedup_vs_control": control_ns / median_ns if available else None,
                }
            )
    return table


def validate_report(report: object) -> None:
    """Validate the committed result contract without optional third-party packages."""
    if not isinstance(report, dict):
        raise ValueError("report must be an object")
    required = {
        "schema_version",
        "kind",
        "git_sha",
        "created_utc",
        "config",
        "environment",
        "kernels",
        "summary",
        "rows",
        "control_table",
    }
    if set(report) != required:
        raise ValueError("report top-level keys do not match schema v1")
    if report["schema_version"] != SCHEMA_VERSION or report["kind"] != "cpu_gemm_micro":
        raise ValueError("unsupported schema version or kind")
    git_sha = report["git_sha"]
    if git_sha is not None and (
        not isinstance(git_sha, str)
        or len(git_sha) != 40
        or any(c not in "0123456789abcdef" for c in git_sha)
    ):
        raise ValueError("git_sha must be null or a 40-character lowercase hexadecimal SHA")
    if not isinstance(report["created_utc"], str) or not report["created_utc"]:
        raise ValueError("created_utc must be a non-empty string")

    config = report["config"]
    if not isinstance(config, dict) or set(config) != {
        "threads",
        "repeats",
        "warmup",
        "seed",
        "max_duration_s",
    }:
        raise ValueError("invalid config object")
    _validate_benchmark_config(
        threads=config["threads"],
        repeats=config["repeats"],
        warmup=config["warmup"],
        seed=config["seed"],
        max_duration_s=config["max_duration_s"],
        git_sha=git_sha,
    )

    environment = report["environment"]
    if not isinstance(environment, dict) or set(environment) != {
        "python",
        "torch",
        "machine_class",
    }:
        raise ValueError("invalid environment object")
    if any(not isinstance(environment[key], str) for key in environment):
        raise ValueError("environment values must be strings")

    kernels = report["kernels"]
    if not isinstance(kernels, dict) or set(kernels) != {"small_k", "sme_f64", "sme_bf16"}:
        raise ValueError("invalid kernels object")
    if not isinstance(kernels["small_k"], dict) or set(kernels["small_k"]) != {
        "available",
        "sve",
        "nt_store",
        "prefetch",
        "sme",
        "axpy",
        "grouped_axpy",
    }:
        raise ValueError("invalid small_k status")
    if any(not isinstance(value, bool) for value in kernels["small_k"].values()):
        raise ValueError("small_k status values must be boolean")
    for name in ("sme_f64", "sme_bf16"):
        status = kernels[name]
        if not isinstance(status, dict) or set(status) != {"enabled", "available"}:
            raise ValueError(f"invalid {name} status")
        if any(not isinstance(value, bool) for value in status.values()):
            raise ValueError(f"{name} status values must be boolean")

    rows = report["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty array")
    row_keys = {
        "precision",
        "shape",
        "route",
        "route_order",
        "order_index",
        "available",
    }
    available_extra = {
        "output_dtype",
        "relative_max_error",
        "tolerance",
        "within_tolerance",
        "median_ns",
        "min_ns",
        "max_ns",
        "samples_ns",
        "gflops",
    }
    for row in rows:
        if not isinstance(row, dict) or not row_keys.issubset(row):
            raise ValueError("invalid row object")
        if row["precision"] not in {"fp64", "bf16_fp32_accum"}:
            raise ValueError("invalid precision")
        _validate_shape(row["shape"])
        if not isinstance(row["route"], str) or not row["route"]:
            raise ValueError("route must be a non-empty string")
        if (
            not isinstance(row["route_order"], list)
            or row["route"] not in row["route_order"]
            or any(not isinstance(name, str) for name in row["route_order"])
        ):
            raise ValueError("invalid route_order")
        if not _is_int(row["order_index"]) or row["order_index"] < 0:
            raise ValueError("order_index must be a non-negative integer")
        if not isinstance(row["available"], bool):
            raise ValueError("available must be boolean")
        if row["available"]:
            if set(row) != row_keys | available_extra:
                raise ValueError("available row keys do not match schema v1")
            if row["output_dtype"] not in {"float64", "float32", "bfloat16"}:
                raise ValueError("invalid output_dtype")
            for key in ("relative_max_error", "tolerance", "gflops"):
                if not _is_finite_number(row[key]):
                    raise ValueError(f"{key} must be finite")
            if row["relative_max_error"] < 0 or row["tolerance"] <= 0 or row["gflops"] <= 0:
                raise ValueError("invalid numerical metric")
            expected = row["relative_max_error"] <= row["tolerance"]
            if not isinstance(row["within_tolerance"], bool) or row["within_tolerance"] != expected:
                raise ValueError("within_tolerance does not match the numerical gate")
            for key in ("median_ns", "min_ns", "max_ns"):
                if not _is_int(row[key]) or row[key] < 1:
                    raise ValueError(f"{key} must be a positive integer")
            if not row["min_ns"] <= row["median_ns"] <= row["max_ns"]:
                raise ValueError("timing order is inconsistent")
            samples = row["samples_ns"]
            if (
                not isinstance(samples, list)
                or len(samples) != config["repeats"]
                or any(not _is_int(value) or value < 1 for value in samples)
            ):
                raise ValueError("samples_ns does not match repeats")
        else:
            if set(row) != row_keys | {"reason"}:
                raise ValueError("unavailable row keys do not match schema v1")
            if not isinstance(row["reason"], str) or not row["reason"]:
                raise ValueError("unavailable rows require a reason")

    controls = report["control_table"]
    if not isinstance(controls, list) or len(controls) != len(rows):
        raise ValueError("control_table must have one entry per row")
    control_keys = {
        "precision",
        "shape",
        "route",
        "available",
        "latency_ratio_vs_control",
        "speedup_vs_control",
    }
    for control, row in zip(controls, rows, strict=True):
        if not isinstance(control, dict) or set(control) != control_keys:
            raise ValueError("invalid control row")
        if any(control[key] != row[key] for key in ("precision", "shape", "route", "available")):
            raise ValueError("control row does not match benchmark row")
        for key in ("latency_ratio_vs_control", "speedup_vs_control"):
            value = control[key]
            if row["available"]:
                if not _is_finite_number(value) or value <= 0:
                    raise ValueError(f"{key} must be finite and positive for available rows")
            elif value is not None:
                raise ValueError(f"{key} must be null for unavailable rows")

    summary = report["summary"]
    summary_keys = {
        "row_count",
        "available_count",
        "unavailable_count",
        "duration_s",
        "duration_within_budget",
        "all_numerical_gates_passed",
        "max_relative_error_fp64",
        "max_relative_error_bf16",
    }
    if not isinstance(summary, dict) or set(summary) != summary_keys:
        raise ValueError("invalid summary object")
    available_rows = [row for row in rows if row["available"]]
    if summary["row_count"] != len(rows):
        raise ValueError("row_count mismatch")
    if summary["available_count"] != len(available_rows):
        raise ValueError("available_count mismatch")
    if summary["unavailable_count"] != len(rows) - len(available_rows):
        raise ValueError("unavailable_count mismatch")
    if not _is_finite_number(summary["duration_s"]) or summary["duration_s"] <= 0:
        raise ValueError("duration_s must be finite and positive")
    expected_budget = summary["duration_s"] <= config["max_duration_s"]
    if summary["duration_within_budget"] is not expected_budget:
        raise ValueError("duration_within_budget mismatch")
    expected_gates = all(row["within_tolerance"] for row in available_rows)
    if summary["all_numerical_gates_passed"] is not expected_gates:
        raise ValueError("all_numerical_gates_passed mismatch")
    for precision, key in (
        ("fp64", "max_relative_error_fp64"),
        ("bf16_fp32_accum", "max_relative_error_bf16"),
    ):
        values = [
            float(row["relative_max_error"])
            for row in available_rows
            if row["precision"] == precision
        ]
        if not values or not _is_finite_number(summary[key]) or summary[key] != max(values):
            raise ValueError(f"{key} mismatch")


def run_benchmark(
    *,
    threads: int = 1,
    repeats: int = 7,
    warmup: int = 2,
    seed: int = DEFAULT_SEED,
    git_sha: str | None = None,
    max_duration_s: float = 10.0,
) -> dict[str, object]:
    """Run the fixed CI workload and return a validated, serializable report."""
    _validate_benchmark_config(
        threads=threads,
        repeats=repeats,
        warmup=warmup,
        seed=seed,
        max_duration_s=max_duration_s,
        git_sha=git_sha,
    )
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["TENSORLBM_SMALL_K_THREADS"] = str(threads)
    torch.set_num_threads(threads)

    start = time.perf_counter()
    kernels = _kernel_status()
    rows: list[dict[str, object]] = []
    for index, shape in enumerate(FP64_SHAPES):
        rows.extend(_run_fp64_shape(shape, threads, repeats, warmup, seed, index))
    for index, shape in enumerate(BF16_SHAPES):
        rows.extend(_run_bf16_shape(shape, threads, repeats, warmup, seed, index + 1))
    duration_s = time.perf_counter() - start
    available_rows = [row for row in rows if row["available"]]
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "cpu_gemm_micro",
        "git_sha": git_sha,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "threads": threads,
            "repeats": repeats,
            "warmup": warmup,
            "seed": seed,
            "max_duration_s": max_duration_s,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "machine_class": _machine_class(),
        },
        "kernels": kernels,
        "summary": {
            "row_count": len(rows),
            "available_count": len(available_rows),
            "unavailable_count": len(rows) - len(available_rows),
            "duration_s": duration_s,
            "duration_within_budget": duration_s <= max_duration_s,
            "all_numerical_gates_passed": all(
                bool(row["within_tolerance"]) for row in available_rows
            ),
            "max_relative_error_fp64": max(
                float(row["relative_max_error"])
                for row in available_rows
                if row["precision"] == "fp64"
            ),
            "max_relative_error_bf16": max(
                float(row["relative_max_error"])
                for row in available_rows
                if row["precision"] == "bf16_fp32_accum"
            ),
        },
        "rows": rows,
        "control_table": _control_table(rows),
    }
    validate_report(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--git-sha", default=None)
    parser.add_argument("--max-duration", type=float, default=10.0)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("at least three repeats are required")
    git_sha = args.git_sha if args.git_sha is not None else _git_sha()
    try:
        _validate_benchmark_config(
            threads=args.threads,
            repeats=args.repeats,
            warmup=args.warmup,
            seed=args.seed,
            max_duration_s=args.max_duration,
            git_sha=git_sha,
        )
    except ValueError as exc:
        parser.error(str(exc))
    report = run_benchmark(
        threads=args.threads,
        repeats=args.repeats,
        warmup=args.warmup,
        seed=args.seed,
        git_sha=git_sha,
        max_duration_s=args.max_duration,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = report["summary"]
    print(
        json.dumps(
            {
                "out": str(out),
                "rows": summary["row_count"],
                "available": summary["available_count"],
                "duration_s": summary["duration_s"],
                "numerical_gates_passed": summary["all_numerical_gates_passed"],
                "duration_within_budget": summary["duration_within_budget"],
            },
            allow_nan=False,
        )
    )
    return 0 if summary["all_numerical_gates_passed"] and summary["duration_within_budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
