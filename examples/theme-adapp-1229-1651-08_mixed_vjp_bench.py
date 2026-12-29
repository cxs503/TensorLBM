#!/usr/bin/env python3
"""Same-process A/B microbenchmark for the mixed-precision VJP wrapper.

The legacy scope reproduces the pre-optimization unconditional autocast
context.  The optimized scope calls the production ``mixed_mm`` entry point.
All scopes use identical inputs, thread count, iteration count, and rotating
measurement order.  The script writes machine-readable evidence and a table.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.mixed_ad import mixed_mm


class _LegacyMixedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x):
        ctx.save_for_backward(a)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.mm(a, x)

    @staticmethod
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        with torch.autocast(device_type=g.device.type, enabled=False):
            dx = torch.mm(a.T.float(), g.float())
        return None, dx.to(torch.float64), None


def _legacy_mixed_mm(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # Match the pre-optimization public wrapper, including environment and
    # argument validation, so the A/B isolates the implementation change.
    backend = os.environ.get("TENSORLBM_VJP_BACKEND", "local")
    if backend != "local":
        raise ValueError(f"unknown TENSORLBM_VJP_BACKEND {backend!r}")
    if a.requires_grad or a.dtype != torch.float64 or x.dtype != torch.float64:
        raise ValueError("mixed VJP requires constant FP64 matrix and FP64 state")
    return _LegacyMixedMM.apply(a, x)


def _raw_fp64_mm(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.mm(a, x)


def _optimized_mixed_mm(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return mixed_mm(a, x, "float32")


def _measure_one(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    a: torch.Tensor,
    x: torch.Tensor,
    probe: torch.Tensor,
    iterations: int,
) -> dict[str, float]:
    forward_s = 0.0
    backward_s = 0.0
    for _ in range(iterations):
        t0 = time.perf_counter()
        y = fn(a, x)
        t1 = time.perf_counter()
        torch.autograd.grad(y, x, probe)
        t2 = time.perf_counter()
        forward_s += t1 - t0
        backward_s += t2 - t1
    return {
        "forward_us": forward_s / iterations * 1e6,
        "backward_us": backward_s / iterations * 1e6,
        "total_us": (forward_s + backward_s) / iterations * 1e6,
    }


def _summarize(samples: list[dict[str, float]]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for key in ("forward_us", "backward_us", "total_us"):
        values = [sample[key] for sample in samples]
        summary[key] = {
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
            "samples": values,
        }
    return summary


def _markdown_table(result: dict[str, object]) -> str:
    lines = [
        "| scope | forward median (us) | backward median (us) | total median (us) | total min-max (us) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, scope in result["scopes"].items():
        total = scope["total_us"]
        lines.append(
            f"| {name} | {scope['forward_us']['median']:.3f} | "
            f"{scope['backward_us']['median']:.3f} | {total['median']:.3f} | "
            f"{total['min']:.3f}-{total['max']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--min-reduction", type=float, default=0.05)
    args = parser.parse_args()
    if args.iterations < 1 or args.repeats < 1 or args.warmup < 0 or args.threads < 1:
        parser.error("iterations/repeats/threads must be positive and warmup non-negative")
    if not 0.0 < args.min_reduction < 1.0:
        parser.error("min-reduction must be between 0 and 1")

    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(1651)
    a = torch.randn(4, 19, generator=generator, dtype=torch.float64)
    x = torch.randn(19, 4096, generator=generator, dtype=torch.float64).requires_grad_()
    probe = torch.randn(4, 4096, generator=generator, dtype=torch.float64)

    scopes: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "torch_mm_fp64": _raw_fp64_mm,
        "legacy_mixed_fp32": _legacy_mixed_mm,
        "optimized_mixed_fp32": _optimized_mixed_mm,
    }
    for fn in scopes.values():
        for _ in range(args.warmup):
            torch.autograd.grad(fn(a, x), x, probe)

    legacy_y = _legacy_mixed_mm(a, x)
    optimized_y = _optimized_mixed_mm(a, x)
    legacy_dx = torch.autograd.grad(legacy_y, x, probe, retain_graph=True)[0]
    optimized_dx = torch.autograd.grad(optimized_y, x, probe)[0]
    parity = {
        "forward_bitwise": torch.equal(legacy_y, optimized_y),
        "gradient_bitwise": torch.equal(legacy_dx, optimized_dx),
        "forward_max_abs_diff": float((legacy_y - optimized_y).abs().max()),
        "gradient_max_abs_diff": float((legacy_dx - optimized_dx).abs().max()),
    }

    samples: dict[str, list[dict[str, float]]] = {name: [] for name in scopes}
    names = list(scopes)
    for repeat in range(args.repeats):
        shift = repeat % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            samples[name].append(_measure_one(scopes[name], a, x, probe, args.iterations))

    summarized = {name: _summarize(samples[name]) for name in names}
    legacy_total = float(summarized["legacy_mixed_fp32"]["total_us"]["median"])
    optimized_total = float(summarized["optimized_mixed_fp32"]["total_us"]["median"])
    reduction = 1.0 - optimized_total / legacy_total
    gate = {
        "min_reduction": args.min_reduction,
        "observed_reduction": reduction,
        "legacy_over_optimized_total": legacy_total / optimized_total,
        "performance_pass": reduction >= args.min_reduction,
        "parity_pass": parity["forward_bitwise"] and parity["gradient_bitwise"],
    }
    gate["pass"] = gate["performance_pass"] and gate["parity_pass"]

    result: dict[str, object] = {
        "schema_version": 1,
        "device": "cpu",
        "torch_version": torch.__version__,
        "threads": args.threads,
        "shape": {"left": [4, 19], "right": [19, 4096]},
        "input_seed": 1651,
        "iterations_per_repeat": args.iterations,
        "repeats": args.repeats,
        "warmup_per_scope": args.warmup,
        "measurement_order": "rotating deterministic order",
        "autocast_enabled_during_benchmark": False,
        "scopes": summarized,
        "parity": parity,
        "gate": gate,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.out.with_suffix(".table.md").write_text(_markdown_table(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "legacy_total_median_us": legacy_total,
                "optimized_total_median_us": optimized_total,
                "reduction": reduction,
                "forward_bitwise": parity["forward_bitwise"],
                "gradient_bitwise": parity["gradient_bitwise"],
                "pass": gate["pass"],
            },
            sort_keys=True,
        )
    )
    return 0 if gate["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
