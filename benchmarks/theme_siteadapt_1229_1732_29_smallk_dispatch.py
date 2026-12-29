"""Same-process A/B audit for the small-K mixed-precision dispatch path.

The legacy arm reproduces the previous support probe literally: it computes
``small_k_mm(a, x)`` once to decide whether the kernel can serve the call, then
computes the same product again in the autograd arm.  Both arms use the real
kernel; the only instrumentation is a counter around the real launch helper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.kernels import small_k_gemm as sk
from tensorlbm.mixed_ad import mixed_mm

SCHEMA = "tensorlbm.smallk_mixed_dispatch_ab.v1"
SHAPES = ((19, 19, 4096), (19, 19, 1024), (4, 19, 65536))
MODES = ("float64", "float32", "bfloat16")
MIN_PRIMARY_SPEEDUP = 1.25


def legacy_small_k_mm_mixed(
    a: torch.Tensor, x: torch.Tensor, mode: str = "float64"
) -> torch.Tensor:
    """Literal pre-fix dispatch, retained as the benchmark control arm."""
    if sk.small_k_mm(a, x) is None:
        return mixed_mm(a, x, mode)
    if mode == "float64":
        return sk._SmallKMM.apply(a, x)
    if (
        mode not in ("float32", "bfloat16")
        or a.requires_grad
        or a.dtype != torch.float64
        or x.dtype != torch.float64
    ):
        return mixed_mm(a, x, mode)
    return sk._SmallKMixedMM.apply(a, x, mode)


def _sha256_tensor(value: torch.Tensor) -> str:
    raw = value.detach().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _counted_call(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, int]:
    original = sk._launch
    calls = 0

    def counted(a: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> bool:
        nonlocal calls
        calls += 1
        return original(a, x, out)

    sk._launch = counted
    try:
        value = fn()
    finally:
        sk._launch = original
    return value, calls


def _timed_call(fn: Callable[[], torch.Tensor], iterations: int) -> float:
    start = time.perf_counter_ns()
    for _ in range(iterations):
        fn()
    return float((time.perf_counter_ns() - start) / iterations / 1_000_000.0)


def _mode_row(mode: str, seed: int) -> dict[str, object]:
    torch.manual_seed(seed)
    a = torch.randn(19, 19, dtype=torch.float64)
    x = torch.randn(19, 4096, dtype=torch.float64)
    with torch.no_grad():
        current, current_calls = _counted_call(lambda: sk.small_k_mm_mixed(a, x, mode))
        legacy, legacy_calls = _counted_call(lambda: legacy_small_k_mm_mixed(a, x, mode))
    if not torch.equal(current, legacy):
        raise AssertionError(f"{mode} forward differs from the legacy arm")

    x_current = x.clone().requires_grad_()
    x_legacy = x.clone().requires_grad_()
    probe = torch.randn_like(x_current)
    current_gradient_error = None
    legacy_gradient_error = None
    gradient_bitwise_equal = None
    gradient_reference_bitwise_equal = None
    grad_current = None
    if mode == "bfloat16":
        reference = torch.mm(a.t().bfloat16().float(), probe.bfloat16().float())
        try:
            (grad_current,) = torch.autograd.grad(
                sk.small_k_mm_mixed(a, x_current, mode), x_current, probe
            )
        except TypeError as exc:
            current_gradient_error = type(exc).__name__
        else:
            gradient_reference_bitwise_equal = torch.equal(grad_current, reference)
            if not gradient_reference_bitwise_equal:
                raise AssertionError("bfloat16 gradient differs from the FP32 reference")
        try:
            torch.mm(a.t().bfloat16(), probe.bfloat16(), out_dtype=torch.float32)
        except TypeError as exc:
            legacy_gradient_error = type(exc).__name__
    else:
        (grad_current,) = torch.autograd.grad(
            sk.small_k_mm_mixed(a, x_current, mode), x_current, probe
        )
        (grad_legacy,) = torch.autograd.grad(
            legacy_small_k_mm_mixed(a, x_legacy, mode), x_legacy, probe
        )
        gradient_bitwise_equal = torch.equal(grad_current, grad_legacy)
        if not gradient_bitwise_equal:
            raise AssertionError(f"{mode} gradient differs from the legacy arm")

    return {
        "mode": mode,
        "current_launch_count": current_calls,
        "legacy_launch_count": legacy_calls,
        "forward_bitwise_equal": True,
        "gradient_bitwise_equal": gradient_bitwise_equal,
        "gradient_reference_bitwise_equal": gradient_reference_bitwise_equal,
        "current_gradient_error": current_gradient_error,
        "legacy_gradient_error": legacy_gradient_error,
        "forward_sha256": _sha256_tensor(current),
        "gradient_sha256": _sha256_tensor(grad_current) if grad_current is not None else None,
    }


def _fallback_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    torch.manual_seed(29)
    a = torch.randn(33, 19, dtype=torch.float64)
    x = torch.randn(19, 64, dtype=torch.float64)
    current, current_calls = _counted_call(lambda: sk.small_k_mm_mixed(a, x, "float64"))
    legacy, legacy_calls = _counted_call(lambda: legacy_small_k_mm_mixed(a, x, "float64"))
    rows.append(
        {
            "case": "unsupported_shape",
            "current_launch_count": current_calls,
            "legacy_launch_count": legacy_calls,
            "bitwise_equal": torch.equal(current, legacy),
        }
    )

    a = torch.randn(19, 19, dtype=torch.float64)
    x = torch.randn(19, 64, dtype=torch.float64)
    errors: list[str] = []
    calls: list[int] = []
    for fn in (sk.small_k_mm_mixed, legacy_small_k_mm_mixed):
        original = sk._launch
        count = 0

        def counted(launch_a: torch.Tensor, launch_x: torch.Tensor, out: torch.Tensor) -> bool:
            nonlocal count
            count += 1
            return original(launch_a, launch_x, out)

        sk._launch = counted
        try:
            try:
                fn(a, x, "invalid")
            except ValueError as exc:
                errors.append(str(exc))
            else:
                raise AssertionError("invalid mode did not fail closed")
        finally:
            sk._launch = original
        calls.append(count)
    rows.append(
        {
            "case": "invalid_mode",
            "current_launch_count": calls[0],
            "legacy_launch_count": calls[1],
            "same_exception": errors[0] == errors[1] == "invalid",
        }
    )
    return rows


def _timing_row(
    shape: tuple[int, int, int], seed: int, repeats: int, iterations: int
) -> dict[str, object]:
    r, k, n = shape
    torch.manual_seed(seed)
    a = torch.randn(r, k, dtype=torch.float64)
    x = torch.randn(k, n, dtype=torch.float64)
    current = lambda: sk.small_k_mm_mixed(a, x, "float64")
    legacy = lambda: legacy_small_k_mm_mixed(a, x, "float64")
    with torch.no_grad():
        for _ in range(3):
            current()
            legacy()
        current_samples: list[float] = []
        legacy_samples: list[float] = []
        for repeat in range(repeats):
            if repeat % 2 == 0:
                current_samples.append(_timed_call(current, iterations))
                legacy_samples.append(_timed_call(legacy, iterations))
            else:
                legacy_samples.append(_timed_call(legacy, iterations))
                current_samples.append(_timed_call(current, iterations))
    current_median = statistics.median(current_samples)
    legacy_median = statistics.median(legacy_samples)
    return {
        "shape": list(shape),
        "seed": seed,
        "current_samples_ms": current_samples,
        "legacy_samples_ms": legacy_samples,
        "current_median_ms": current_median,
        "legacy_median_ms": legacy_median,
        "speedup": legacy_median / current_median,
        "latency_reduction": 1.0 - current_median / legacy_median,
    }


def run_benchmark(
    out_path: Path, *, repeats: int = 9, iterations: int = 20, threads: int = 1
) -> dict[str, object]:
    if repeats < 1 or iterations < 1 or threads < 1:
        raise ValueError("repeats, iterations and threads must be positive")
    os.environ["TENSORLBM_SMALL_K_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    if sk.library() is None:
        raise RuntimeError("small-K kernel unavailable: " + (sk.last_error() or "unknown"))

    mode_rows = [_mode_row(mode, 100 + index) for index, mode in enumerate(MODES)]
    fallback_rows = _fallback_rows()
    timing_rows = [
        _timing_row(shape, 1000 + index, repeats, iterations) for index, shape in enumerate(SHAPES)
    ]
    primary_speedup = float(timing_rows[0]["speedup"])
    launch_gate = all(
        row["current_launch_count"] == 1 and row["legacy_launch_count"] == 2 for row in mode_rows
    )
    equivalence_gate = all(
        row["forward_bitwise_equal"]
        and (
            row["gradient_reference_bitwise_equal"]
            if row["mode"] == "bfloat16"
            else row["gradient_bitwise_equal"]
        )
        for row in mode_rows
    )
    fallback_gate = all(
        row["current_launch_count"] == 0 and row["bitwise_equal"]
        for row in fallback_rows
        if row["case"] == "unsupported_shape"
    ) and all(
        row["current_launch_count"] == 0 and row["same_exception"]
        for row in fallback_rows
        if row["case"] == "invalid_mode"
    )
    performance_gate = primary_speedup >= MIN_PRIMARY_SPEEDUP
    report: dict[str, object] = {
        "schema": SCHEMA,
        "operator": "small_k_mm_mixed",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "kernel_build_info": sk.build_info(),
        "argv": sys.argv,
        "threads": threads,
        "repeats": repeats,
        "iterations": iterations,
        "minimum_primary_speedup": MIN_PRIMARY_SPEEDUP,
        "mode_rows": mode_rows,
        "fallback_rows": fallback_rows,
        "timing_rows": timing_rows,
        "primary_speedup": primary_speedup,
        "launch_gate": launch_gate,
        "equivalence_gate": equivalence_gate,
        "fallback_gate": fallback_gate,
        "performance_gate": performance_gate,
        "passed": launch_gate and equivalence_gate and fallback_gate and performance_gate,
    }
    validate_report(report, expected_repeats=repeats, expected_iterations=iterations)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    return report


def validate_report(
    report: dict[str, object], *, expected_repeats: int, expected_iterations: int
) -> None:
    if report.get("schema") != SCHEMA or report.get("operator") != "small_k_mm_mixed":
        raise ValueError("unexpected report schema or operator")
    if report.get("repeats") != expected_repeats or report.get("iterations") != expected_iterations:
        raise ValueError("report repetition settings do not match the request")
    mode_rows = report.get("mode_rows")
    if not isinstance(mode_rows, list) or [row.get("mode") for row in mode_rows] != list(MODES):
        raise ValueError("mode rows do not match the declared grid")
    for row in mode_rows:
        if row["current_launch_count"] not in (0, 1, 2) or row["legacy_launch_count"] not in (
            0,
            1,
            2,
        ):
            raise ValueError("launch counts are outside the audited range")
        if row["forward_bitwise_equal"] is not True:
            raise ValueError("a mode failed forward bitwise equivalence")
        if row["mode"] == "bfloat16":
            if (
                row["current_gradient_error"] is None
                and row["gradient_reference_bitwise_equal"] is not True
            ):
                raise ValueError("bfloat16 gradient failed its FP32 reference")
        elif row["gradient_bitwise_equal"] is not True:
            raise ValueError("a mode failed gradient bitwise equivalence")
    timing_rows = report.get("timing_rows")
    if not isinstance(timing_rows, list) or len(timing_rows) != len(SHAPES):
        raise ValueError("timing rows do not match the declared grid")
    for expected_shape, row in zip(SHAPES, timing_rows):
        if row["shape"] != list(expected_shape):
            raise ValueError("timing shape order or values changed")
        for key in ("current_samples_ms", "legacy_samples_ms"):
            samples = row[key]
            if not isinstance(samples, list) or len(samples) != expected_repeats:
                raise ValueError("timing sample count does not match repeats")
            if any(not isinstance(value, (int, float)) or value <= 0 for value in samples):
                raise ValueError("timing samples must be positive")
        if row["current_median_ms"] != statistics.median(row["current_samples_ms"]):
            raise ValueError("current median does not match raw samples")
        if row["legacy_median_ms"] != statistics.median(row["legacy_samples_ms"]):
            raise ValueError("legacy median does not match raw samples")
        speedup = row["legacy_median_ms"] / row["current_median_ms"]
        if row["speedup"] != speedup or not math.isclose(
            row["latency_reduction"], 1.0 - 1.0 / speedup, rel_tol=1e-15, abs_tol=0.0
        ):
            raise ValueError("speedup summary does not match raw medians")
    if report["primary_speedup"] != timing_rows[0]["speedup"]:
        raise ValueError("primary speedup does not match the primary row")
    if report["minimum_primary_speedup"] != MIN_PRIMARY_SPEEDUP:
        raise ValueError("predeclared performance threshold changed")
    fallback_rows = report.get("fallback_rows")
    if not isinstance(fallback_rows, list) or [row.get("case") for row in fallback_rows] != [
        "unsupported_shape",
        "invalid_mode",
    ]:
        raise ValueError("fallback rows do not match the declared cases")
    expected_launch = all(
        row["current_launch_count"] == 1 and row["legacy_launch_count"] == 2 for row in mode_rows
    )
    expected_equivalence = all(
        row["forward_bitwise_equal"]
        and (
            row["current_gradient_error"] is None and row["gradient_reference_bitwise_equal"]
            if row["mode"] == "bfloat16"
            else row["gradient_bitwise_equal"]
        )
        for row in mode_rows
    )
    expected_fallback = (
        fallback_rows[0]["current_launch_count"] == 0
        and fallback_rows[0]["legacy_launch_count"] == 0
        and fallback_rows[0]["bitwise_equal"]
        and fallback_rows[1]["current_launch_count"] == 0
        and fallback_rows[1]["same_exception"]
    )
    expected_performance = report["primary_speedup"] >= MIN_PRIMARY_SPEEDUP
    expected_gates = {
        "launch_gate": expected_launch,
        "equivalence_gate": expected_equivalence,
        "fallback_gate": expected_fallback,
        "performance_gate": expected_performance,
    }
    for key, value in expected_gates.items():
        if report[key] is not value:
            raise ValueError(f"{key} is inconsistent with raw rows")
    if report["passed"] is not all(expected_gates.values()):
        raise ValueError("passed flag is inconsistent with component gates")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    report = run_benchmark(
        args.out, repeats=args.repeats, iterations=args.iterations, threads=args.threads
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "primary_speedup": report["primary_speedup"],
                "launch_gate": report["launch_gate"],
                "equivalence_gate": report["equivalence_gate"],
                "fallback_gate": report["fallback_gate"],
                "performance_gate": report["performance_gate"],
                "passed": report["passed"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
